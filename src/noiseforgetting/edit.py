"""Weight-edit baselines from the literature, written as pipeline start states.

    noiseforgetting edit --spec configs/edits/<name>.yaml

An edit is a deterministic function of the pinned base model (and, for pruning, a frozen
calibration sample). It writes a full BF16 checkpoint plus a ``state.json`` (condition
``edit_<method>``, cycle 0) to ``output_dir``; an experiment with
``pipeline.start: {state_dir: <output_dir>}`` and ``exp run --until-cycle 0`` then evaluates it
with the same code, panel and subsets as every other state.

Methods:

``head_ablation``
    Zero-ablate attention heads, as Bair et al. (ICML 2026, arXiv:2603.03335): their code zeroes
    the head's value states after ``repeat_kv``, so the head's attention output is exactly zero.
    The same model is obtained by zeroing the head's ``head_dim`` slice of ``o_proj``'s input
    columns. Heads are ``L<layer>H<query head>``, both 0-indexed.
``wanda``
    Unstructured Wanda pruning (Sun et al., ICLR 2024): within each output row of every linear
    layer of every decoder block, zero the ``sparsity`` fraction of weights with the smallest
    ``|W_ij| * ||X_j||_2``. Layers are pruned in order and the activation norms of layer ``l`` are
    collected with layers ``< l`` already pruned (as in the reference implementation). The
    calibration sequences are prompt + completion token ids from an SFT pool, e.g. clean-teacher
    GSM8K solutions (task-specific calibration) or No Robots (generic).
``rtn``
    Round-to-nearest weight-only quantisation, stored dequantised in BF16 ("fake quantisation"):
    asymmetric min-max per group of ``group_size`` consecutive input columns of every linear layer
    of every decoder block (embeddings, norms and the LM head stay BF16), with the group range
    widened to include 0 so exact zeros (Wanda) stay zero; the RTN baseline of GPTQ/AWQ.
    Unlike the other methods it can edit any state: ``source_state`` (a pipeline state directory)
    replaces the pinned base model as the input.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import yaml

from .state import ModelState, environment_metadata, file_sha256, write_json_atomic

METHODS = ("head_ablation", "wanda", "rtn")


def decoder_layers(model) -> tuple[Any, str]:
    """The decoder blocks and their state-dict prefix: ``model.layers`` (Qwen2, Llama) or
    ``model.language_model.layers`` (Gemma-4, whose causal-LM class wraps a multimodal model)."""
    inner = model.model
    if hasattr(inner, "layers"):
        return inner.layers, "model.layers"
    if hasattr(getattr(inner, "language_model", None), "layers"):
        return inner.language_model.layers, "model.language_model.layers"
    raise NotImplementedError(f"no decoder layers found in {type(model).__name__}")


def parse_head(label: str) -> tuple[int, int]:
    match = re.fullmatch(r"L(\d+)H(\d+)", label)
    if not match:
        raise ValueError(f"head must look like L12H3, got {label!r}")
    return int(match[1]), int(match[2])


def ablate_heads(model, heads: list[str]) -> list[dict[str, Any]]:
    import torch

    config = model.config
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    applied = []
    with torch.no_grad():
        for label in heads:
            layer, head = parse_head(label)
            if layer >= config.num_hidden_layers or head >= config.num_attention_heads:
                raise ValueError(f"{label} is outside {config.num_hidden_layers} layers x "
                                 f"{config.num_attention_heads} heads")
            weight = decoder_layers(model)[0][layer].self_attn.o_proj.weight
            columns = slice(head * head_dim, (head + 1) * head_dim)
            norm = weight[:, columns].float().norm().item()
            weight[:, columns] = 0
            applied.append({"head": label, "layer": layer, "query_head": head, "o_proj_columns": [
                columns.start, columns.stop], "zeroed_frobenius_norm": norm})
    return applied


def calibration_sequences(pool_dir: Path, examples: int, seed: int, max_tokens: int) -> tuple[list[list[int]], dict]:
    """A seeded sample of pool rows (prompt + completion ids), each truncated to ``max_tokens``."""
    from .sft_data import load_pool

    rows = load_pool(pool_dir)
    chosen = sorted(random.Random(seed).sample(range(len(rows)), examples))
    sequences = [(rows[i]["prompt_ids"] + rows[i]["completion_ids"])[:max_tokens] for i in chosen]
    record = {
        "pool_dir": str(pool_dir),
        "pool_accepted_sha256": json.loads((pool_dir / "complete.json").read_text())["files"]["accepted.json"],
        "rows": chosen,
        "tokens": sum(len(s) for s in sequences),
        "truncated": sum(len(rows[i]["prompt_ids"]) + len(rows[i]["completion_ids"]) > max_tokens for i in chosen),
    }
    return sequences, record


class _Stop(Exception):
    pass


def wanda(model, sequences: list[list[int]], sparsity: float) -> list[dict[str, Any]]:
    import torch
    from torch import nn

    device = next(model.parameters()).device
    stats = []
    for index, layer in enumerate(decoder_layers(model)[0]):
        linears = {name: module for name, module in layer.named_modules() if isinstance(module, nn.Linear)}
        squares = {name: torch.zeros(m.in_features, dtype=torch.float64, device=device) for name, m in linears.items()}

        def record(name):
            def hook(module, inputs, output):
                x = inputs[0].reshape(-1, inputs[0].shape[-1]).double()
                squares[name] += (x * x).sum(0)
            return hook

        def stop(module, inputs, output):
            raise _Stop

        handles = [m.register_forward_hook(record(n)) for n, m in linears.items()]
        handles.append(layer.register_forward_hook(stop))
        with torch.no_grad():
            for ids in sequences:
                try:
                    model(torch.tensor([ids], device=device), use_cache=False)
                except _Stop:
                    pass
        for handle in handles:
            handle.remove()
        with torch.no_grad():
            for name, module in linears.items():
                weight = module.weight
                metric = weight.abs().double() * squares[name].sqrt()[None, :]
                k = int(weight.shape[1] * sparsity)
                pruned = torch.topk(metric, k, dim=1, largest=False).indices
                weight.scatter_(1, pruned, 0)
                stats.append({"layer": index, "module": name, "shape": list(weight.shape),
                              "zero_fraction": (weight == 0).float().mean().item()})
        print(f"wanda layer {index}: pruned {len(linears)} linears to {sparsity:.0%}", flush=True)
    return stats


def rtn_quantize_(model, bits: int, group_size: int) -> dict[str, Any]:
    """Fake-quantise every decoder-block linear weight in place (see ``rtn`` above); return error norms."""
    import torch
    from torch import nn

    qmax = 2 ** bits - 1
    err_sq = ref_sq = 0.0
    zeros_before = zeros_kept = tensors = 0
    with torch.no_grad():
        for layer in decoder_layers(model)[0]:
            for module in layer.modules():
                if not isinstance(module, nn.Linear):
                    continue
                weight = module.weight
                rows, cols = weight.shape
                if cols % group_size:
                    raise ValueError(f"in_features {cols} is not a multiple of group_size {group_size}")
                w = weight.detach().to("cuda" if torch.cuda.is_available() else "cpu", torch.float32)
                groups = w.reshape(rows, cols // group_size, group_size)
                low = groups.amin(-1, keepdim=True).clamp(max=0)
                high = groups.amax(-1, keepdim=True).clamp(min=0)
                scale = ((high - low) / qmax).clamp(min=1e-12)
                zero = torch.round(-low / scale).clamp(0, qmax)
                q = (torch.round(groups / scale) + zero).clamp(0, qmax)
                deq = ((q - zero) * scale).reshape(rows, cols)
                was_zero = w == 0
                new = deq.to(weight.dtype)
                zeros_before += int(was_zero.sum())
                zeros_kept += int((new[was_zero] == 0).sum())
                diff = new.float() - w
                err_sq += float((diff * diff).sum(dtype=torch.float64))
                ref_sq += float((w * w).sum(dtype=torch.float64))
                weight.copy_(new.to(weight.device))
                tensors += 1
    return {"bits": bits, "group_size": group_size, "scheme": "asymmetric min-max per group, range includes 0",
            "tensors": tensors, "relative_error_norm": (err_sq / ref_sq) ** 0.5 if ref_sq else 0.0,
            "exact_zeros_before": zeros_before, "exact_zeros_kept": zeros_kept}


def load_state_model(state: ModelState):
    """BF16 model of any state: its source weights plus its recorded noise events."""
    import torch
    from transformers import AutoModelForCausalLM

    from .noise import apply_noise_events

    model = AutoModelForCausalLM.from_pretrained(state.source, revision=state.revision, dtype=torch.bfloat16)
    if state.noise_events:
        apply_noise_events(model, tuple(state.noise_events))
    return model


def wanda_mask_source(mask_from: str | Path) -> dict[str, Any]:
    """Check that ``mask_from`` is a completed Wanda edit; return its edit record."""
    record = json.loads((Path(mask_from) / "edit.json").read_text())
    if record["spec"]["method"] != "wanda":
        raise ValueError(f"sft.mask_from must be a Wanda edit, got {record['spec']['method']!r}: {mask_from}")
    return record


def reimpose_wanda_mask(state_dict: dict[str, Any], mask_from: str | Path) -> dict[str, Any]:
    """Zero, in place, every weight the Wanda edit at ``mask_from`` pruned (its zero entries).

    The pruned tensors are the block linears listed in the edit's ``edit.json``; the mask is the
    exact-zero pattern of each in the edit checkpoint, read one tensor at a time. That pattern is the
    pruned set plus any weight already exactly zero in the base model (Wanda leaves those at zero).
    """
    import torch
    from safetensors import safe_open

    record = wanda_mask_source(mask_from)
    prefix = record.get("layer_prefix", "model.layers")  # edits before the Gemma port have no prefix (Qwen)
    names = {f"{prefix}.{m['layer']}.{m['module']}.weight" for m in record["modules"]}
    if missing := names - set(state_dict):
        raise RuntimeError(f"pruned tensors absent from the trained state: {sorted(missing)[:3]}")
    masked = moved = total = 0
    for path in sorted(Path(mask_from).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as handle:
            for name in sorted(names & set(handle.keys())):
                zero = handle.get_tensor(name) == 0
                value = state_dict[name]
                if value.shape != zero.shape:
                    raise RuntimeError(f"{name}: mask shape {tuple(zero.shape)} != {tuple(value.shape)}")
                zero = zero.to(value.device)
                moved += int(torch.count_nonzero(value[zero]))
                value[zero] = 0
                masked += int(zero.sum())
                total += zero.numel()
                names.discard(name)
    if names:
        raise RuntimeError(f"pruned tensors missing from {mask_from}: {sorted(names)[:3]}")
    return {"mask_from": str(mask_from), "edit_checkpoint_hash": record["checkpoint_hash"],
            "sparsity": record["spec"]["sparsity"], "tensors": len(record["modules"]),
            "masked_fraction": masked / total, "masked_weights_moved_by_repair": moved,
            "policy": "pruned weights trained densely within the cycle, reset to zero before saving"}


def build_edit(spec_path: Path) -> Path:
    """Apply the edit in ``spec_path`` to the pinned base model (or ``source_state``); idempotent per frozen spec."""
    from .experiment import _expand, read_state
    from .provenance import code_version
    from .run import _checkpoint_hash
    from .vllm_eval import copy_auxiliary_files

    spec = yaml.safe_load(spec_path.read_text())
    if spec["method"] not in METHODS:
        raise ValueError(f"edit method must be one of {METHODS}")
    dest = Path(_expand(spec["output_dir"]))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "spec.yaml").exists() and yaml.safe_load((dest / "spec.yaml").read_text()) != spec:
        raise RuntimeError(f"edit spec differs from the one frozen in {dest}; use a new output_dir")
    (dest / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    if (dest / "state.json").exists():
        return dest
    if spec.get("source_state"):
        if spec["method"] != "rtn":
            raise ValueError("source_state is only supported for method rtn")
        base = read_state(Path(_expand(spec["source_state"])))
    else:
        lock = json.loads((Path(_expand(spec["split_dir"])) / "lock.json").read_text())["models"]["target"]
        base = ModelState(source=lock.get("snapshot", lock["id"]), revision=lock["revision"], condition="clean",
                          cycle=0, phase="baseline")
    started = time.time()
    model = load_state_model(base)
    if spec["method"] == "head_ablation":
        record = {"heads": ablate_heads(model, spec["heads"])}
    elif spec["method"] == "rtn":
        record = {"quantisation": rtn_quantize_(model, int(spec["bits"]), int(spec["group_size"]))}
        print("rtn:", record["quantisation"], flush=True)
    else:
        model.to("cuda")
        calibration = spec["calibration"]
        sequences, sample = calibration_sequences(
            Path(_expand(calibration["pool_dir"])), int(calibration["examples"]), int(calibration["seed"]),
            int(calibration["max_tokens"]))
        record = {"calibration": sample, "modules": wanda(model, sequences, float(spec["sparsity"]))}
        if (prefix := decoder_layers(model)[1]) != "model.layers":
            record["layer_prefix"] = prefix  # absent for Qwen, so existing edit records are unchanged
        model.to("cpu")
    model.save_pretrained(dest, safe_serialization=True)
    copy_auxiliary_files(base.source, dest)
    checkpoint_hash = _checkpoint_hash(dest)
    write_json_atomic(dest / "edit.json", {
        "spec": spec, "base_state_id": base.state_id, "base": base.as_dict(), "checkpoint_hash": checkpoint_hash,
        "weights": {path.name: file_sha256(path) for path in sorted(dest.glob("*.safetensors"))},
        "code": code_version(), "environment": environment_metadata(("torch", "transformers")),
        "seconds": time.time() - started, **record,
    })
    state = ModelState(source=str(dest), revision=None, condition=f"edit_{spec['method']}", cycle=0,
                       phase=spec["name"], parent_state_id=base.state_id, checkpoint_hash=checkpoint_hash)
    write_json_atomic(dest / "state.json", {**state.as_dict(), "state_id": state.state_id})
    return dest
