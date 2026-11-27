"""Deterministic, replayable FP32 Gaussian parameter perturbations."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import math
import os
import threading
from collections import defaultdict
from typing import Any, Iterator

import torch
from torch import nn

from .state import NoiseEvent


def parameter_seed(event_seed: int, parameter_name: str) -> int:
    payload = f"iid-gaussian-fp32-v1\0{event_seed}\0{parameter_name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def unique_floating_parameters(model: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
    seen: set[int] = set()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        identity = id(parameter)
        if identity in seen or not parameter.is_floating_point():
            continue
        seen.add(identity)
        yield name, parameter


def tied_parameter_groups(model: nn.Module) -> tuple[tuple[str, ...], ...]:
    names_by_id: dict[int, list[str]] = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        names_by_id[id(parameter)].append(name)
    return tuple(tuple(names) for names in names_by_id.values() if len(names) > 1)


def snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy unique floating parameters to CPU in their realized storage dtype."""
    return {name: parameter.detach().cpu().clone() for name, parameter in unique_floating_parameters(model)}


@torch.no_grad()
def parameter_displacement(
    model: nn.Module, reference: dict[str, torch.Tensor]
) -> dict[str, Any]:
    total_sq = 0.0
    reference_sq = 0.0
    modules: dict[str, dict[str, float | int]] = {}
    current_names: set[str] = set()
    for name, parameter in unique_floating_parameters(model):
        current_names.add(name)
        if name not in reference:
            raise RuntimeError(f"reference parameters are missing {name}")
        current = _host_fp32(parameter)
        original = reference[name].float()
        if current.shape != original.shape:
            raise RuntimeError(f"parameter shape changed for {name}: {current.shape} != {original.shape}")
        delta = current.sub(original)
        delta_sq = float(torch.sum(delta * delta, dtype=torch.float64))
        original_sq = float(torch.sum(original * original, dtype=torch.float64))
        total_sq += delta_sq
        reference_sq += original_sq
        modules[name] = {
            "numel": parameter.numel(),
            "displacement_norm": math.sqrt(delta_sq),
            "reference_norm": math.sqrt(original_sq),
            "relative_displacement": math.sqrt(delta_sq / original_sq) if original_sq else 0.0,
        }
    if current_names != set(reference):
        raise RuntimeError(f"reference has unmatched parameters: {sorted(set(reference) - current_names)}")
    return {
        "displacement_norm": math.sqrt(total_sq),
        "reference_norm": math.sqrt(reference_sq),
        "relative_displacement": math.sqrt(total_sq / reference_sq) if reference_sq else 0.0,
        "modules": modules,
    }


NOISE_THREADS = 32
# Host memory the concurrent per-parameter workers may hold at once. Several evaluation ranks
# perturb the same model on one node, and on GH200 host allocations that overflow a Grace CPU's
# LPDDR land in GPU HBM, so the per-process footprint must stay bounded.
NOISE_MEMORY_BYTES = int(float(os.environ.get("NF_NOISE_MEMORY_GB", "32")) * 2**30)


class _ByteBudget:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.free = capacity
        self.condition = threading.Condition()

    @contextlib.contextmanager
    def hold(self, amount: int) -> Iterator[None]:
        amount = min(amount, self.capacity)
        with self.condition:
            self.condition.wait_for(lambda: self.free >= amount)
            self.free -= amount
        try:
            yield
        finally:
            with self.condition:
                self.free += amount
                self.condition.notify_all()


def _host_fp32(parameter: nn.Parameter) -> torch.Tensor:
    return parameter.detach().cpu().float()  # exact upcast, done on host to avoid FP32 copies on GPU


@torch.no_grad()
def _perturb(
    events: tuple[NoiseEvent, ...], name: str, parameter: nn.Parameter, budget: _ByteBudget
) -> tuple[list[dict[str, float | int]], dict[str, float]]:
    """Apply every event to one parameter, in event order; return per-event and cumulative norms.

    Each (event, parameter) pair has its own seeded CPU generator and each parameter is written by
    exactly one task, so this gives the same weights as applying events one after another to the
    whole model, without holding a full-model snapshot for the cumulative displacement.
    """
    with budget.hold(20 * parameter.numel()):
        source = _host_fp32(parameter)
        before = source
        per_event = []
        for event in events:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(parameter_seed(event.seed, name))
            intended = torch.randn(parameter.shape, dtype=torch.float32, generator=generator).mul_(event.sigma)
            intended_sq = float(torch.sum(intended * intended, dtype=torch.float64))
            updated = before.add(intended).to(device=parameter.device, dtype=parameter.dtype)
            del intended
            parameter.copy_(updated)
            del updated
            after = _host_fp32(parameter)
            realized = after.sub(before)
            per_event.append({
                "numel": parameter.numel(),
                "intended_sq": intended_sq,
                "realized_sq": float(torch.sum(realized * realized, dtype=torch.float64)),
                "parameter_sq": float(torch.sum(before * before, dtype=torch.float64)),
            })
            del realized
            before = after
        delta = before.sub(source)
        cumulative = {
            "delta_sq": float(torch.sum(delta * delta, dtype=torch.float64)),
            "source_sq": float(torch.sum(source * source, dtype=torch.float64)),
        }
    return per_event, cumulative


@torch.no_grad()
def _apply(model: nn.Module, events: tuple[NoiseEvent, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for event in events:
        if event.algorithm != "iid-gaussian-fp32-v1":
            raise ValueError(f"unsupported noise algorithm: {event.algorithm}")
    tied_before = tied_parameter_groups(model)
    excluded = sorted({name for name, parameter in model.named_parameters(remove_duplicate=False)
                       if not parameter.is_floating_point()})

    # Seeded CPU randn is single-threaded and dominates at 14B+: run parameters in parallel with
    # one intra-op thread each, then aggregate in parameter order.
    parameters = list(unique_floating_parameters(model))
    budget = _ByteBudget(NOISE_MEMORY_BYTES)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=NOISE_THREADS) as pool:
            results = list(pool.map(lambda item: _perturb(events, *item, budget), parameters))
    finally:
        torch.set_num_threads(threads)
    if tied_parameter_groups(model) != tied_before:
        raise RuntimeError("noise application changed tied-parameter relationships")

    per_event = []
    for index, event in enumerate(events):
        intended_sq = realized_sq = parameter_sq = 0.0
        modules: dict[str, dict[str, float | int]] = {}
        for (name, _), (rows, _) in zip(parameters, results):
            result = rows[index]
            intended_sq += result["intended_sq"]
            realized_sq += result["realized_sq"]
            parameter_sq += result["parameter_sq"]
            modules[name] = {
                "numel": result["numel"],
                "parameter_norm": math.sqrt(result["parameter_sq"]),
                "intended_noise_norm": math.sqrt(result["intended_sq"]),
                "realized_noise_norm": math.sqrt(result["realized_sq"]),
                "relative_realized_norm": (
                    math.sqrt(result["realized_sq"] / result["parameter_sq"]) if result["parameter_sq"] else 0.0
                ),
            }
        per_event.append({
            "event": {"sigma": event.sigma, "seed": event.seed, "algorithm": event.algorithm},
            "num_perturbed_parameters": sum(item["numel"] for item in modules.values()),
            "intended_noise_norm": math.sqrt(intended_sq),
            "realized_noise_norm": math.sqrt(realized_sq),
            "parameter_norm": math.sqrt(parameter_sq),
            "relative_realized_norm": math.sqrt(realized_sq / parameter_sq) if parameter_sq else 0.0,
            "modules": modules,
            "excluded": excluded,
            "tied_groups": tied_before,
        })

    # Same quantities as parameter_displacement(model, snapshot-before-noise).
    total_sq = reference_sq = 0.0
    displacement: dict[str, dict[str, float | int]] = {}
    for (name, parameter), (_, cumulative) in zip(parameters, results):
        delta_sq, source_sq = cumulative["delta_sq"], cumulative["source_sq"]
        total_sq += delta_sq
        reference_sq += source_sq
        displacement[name] = {
            "numel": parameter.numel(),
            "displacement_norm": math.sqrt(delta_sq),
            "reference_norm": math.sqrt(source_sq),
            "relative_displacement": math.sqrt(delta_sq / source_sq) if source_sq else 0.0,
        }
    return per_event, {
        "displacement_norm": math.sqrt(total_sq),
        "reference_norm": math.sqrt(reference_sq),
        "relative_displacement": math.sqrt(total_sq / reference_sq) if reference_sq else 0.0,
        "modules": displacement,
    }


def apply_noise_event(model: nn.Module, event: NoiseEvent) -> dict[str, Any]:
    """Apply one event in-place and return intended and realized norm diagnostics."""
    return _apply(model, (event,))[0][0]


def apply_noise_events(model: nn.Module, events: tuple[NoiseEvent, ...]) -> dict[str, Any]:
    per_event, cumulative = _apply(model, tuple(events))
    return {"events": per_event, "cumulative_from_source": cumulative}
