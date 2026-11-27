"""Compression units: which linear layers are projected together, on which side,
and how many parameters they store before and after factorisation.

Adapted from calibration-data-lsp (Apache-2.0, commit 75dc3d7), src/fsc/arch.py.
Changes: Qwen-style grouping of Bini et al. (2026, App. B) instead of Q/K/V input
tying; output-tied groups (several members sharing one output-side projector);
``d_ins`` per member; Qwen2 and Llama (same projection names; Llama has no biases).

Grouping, five units per decoder block (140 for 28 blocks):

    L{i}.q       q_proj                 input side   (square; smaller-side rule, ties go to input)
    L{i}.kv      k_proj, v_proj         output side, one projector shared by K and V outputs
    L{i}.o       o_proj                 input side   (square)
    L{i}.gateup  gate_proj, up_proj     input side, one projector on their shared input
    L{i}.down    down_proj              output side  (d_out = hidden < d_in = intermediate)

The paper applies this grouping to Qwen3 (K and V are narrow under grouped-query
attention); here it is applied to Qwen2.5. Embeddings, the LM head and the norms are
not compressed. Rank allocation may leave any unit dense.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch.nn as nn

SUPPORTED = ("qwen2", "llama", "gemma4_unified")


def decoder_prefix(model: nn.Module) -> str:
    """Module path of the decoder blocks: ``model.layers`` (Qwen2, Llama) or ``model.language_model.layers``
    (Gemma-4, whose causal-LM class wraps a multimodal model; port 2026-11-14)."""
    inner = model.model
    if hasattr(inner, "layers"):
        return "model.layers"
    if hasattr(getattr(inner, "language_model", None), "layers"):
        return "model.language_model.layers"
    raise NotImplementedError(f"no decoder layers found in {type(model).__name__}")


def num_blocks(model: nn.Module) -> int:
    return len(model.get_submodule(decoder_prefix(model)))


def lm_logits(model: nn.Module, h):
    """The model's output logits from final hidden states: ``lm_head`` plus Gemma's final logit soft-capping
    (cap * tanh(z / cap)), which ``model.lm_head`` alone omits. Qwen and Llama have no soft-cap."""
    z = model.lm_head(h)
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    return z if not cap else cap * (z / cap).tanh()


@dataclass
class Unit:
    name: str           # e.g. "L3.kv"
    kind: str           # q | kv | o | gateup | down
    block: int
    side: str           # "in": project the shared input; "out": project the (bias-free) output
    members: list[str]  # module paths inside the model
    d_ins: list[int]    # one per member
    d_outs: list[int]   # one per member

    def __post_init__(self):
        if self.side == "in":
            assert len(set(self.d_ins)) == 1, f"{self.name}: input-tied members disagree on d_in"
        else:
            assert len(set(self.d_outs)) == 1, f"{self.name}: output-tied members disagree on d_out"

    @property
    def d(self) -> int:
        """Dimension of the projected side."""
        return self.d_ins[0] if self.side == "in" else self.d_outs[0]

    @property
    def dense_params(self) -> int:
        return sum(i * o for i, o in zip(self.d_ins, self.d_outs))

    def factor_params(self, r: int) -> int:
        """Weights stored by the merged factors at rank r, shared factors counted once.

        Input side: shared A (r x d_in) plus B_m (d_out_m x r) per member.
        Output side: shared B (d_out x r) plus A_m (r x d_in_m) per member.
        """
        if self.side == "in":
            return r * (self.d_ins[0] + sum(self.d_outs))
        return r * (self.d_outs[0] + sum(self.d_ins))

    def params(self, k: int) -> int:
        """Weights stored after removing k directions; k = 0 leaves the unit dense."""
        return self.dense_params if k <= 0 else self.factor_params(self.d - k)

    def savings(self, k: int) -> int:
        return self.dense_params - self.params(k)

    def break_even_k(self) -> int:
        """Smallest k whose factors are strictly smaller than the dense unit."""
        per_rank = self.factor_params(1)
        r_max = (self.dense_params - 1) // per_rank
        return max(self.d - r_max, 1)

    def to_dict(self) -> dict:
        return asdict(self)


def _linear(model: nn.Module, path: str) -> nn.Linear:
    mod = model.get_submodule(path)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{path} is {type(mod).__name__}, expected nn.Linear")
    return mod


def _has(model: nn.Module, path: str) -> bool:
    try:
        return isinstance(model.get_submodule(path), nn.Linear)
    except AttributeError:
        return False


def _single(model, name, kind, block, path) -> Unit:
    lin = _linear(model, path)
    side = "in" if lin.in_features <= lin.out_features else "out"
    return Unit(name, kind, block, side, [path], [lin.in_features], [lin.out_features])


def _tied(model, name, kind, block, paths, side) -> Unit:
    lins = [_linear(model, p) for p in paths]
    return Unit(name, kind, block, side, list(paths),
                [l.in_features for l in lins], [l.out_features for l in lins])


def discover_units(model: nn.Module) -> list[Unit]:
    """All compression units of a Qwen2, Llama or Gemma-4 model, in forward order (Qwen-style grouping)."""
    mt = model.config.model_type
    if mt not in SUPPORTED:
        raise NotImplementedError(f"model_type {mt!r} is not supported (only {SUPPORTED})")
    units: list[Unit] = []
    prefix = decoder_prefix(model)
    for i in range(num_blocks(model)):
        a, m = f"{prefix}.{i}.self_attn", f"{prefix}.{i}.mlp"
        units.append(_single(model, f"L{i}.q", "q", i, f"{a}.q_proj"))
        # Gemma-4 full-attention layers with attention_k_eq_v have no v_proj (values reuse k_proj's output):
        # the kv unit is then k_proj alone. Every other layer (and every Qwen/Llama layer) has both.
        kv = [f"{a}.k_proj"] + ([f"{a}.v_proj"] if _has(model, f"{a}.v_proj") else [])
        units.append(_tied(model, f"L{i}.kv", "kv", i, kv, "out"))
        units.append(_single(model, f"L{i}.o", "o", i, f"{a}.o_proj"))
        units.append(_tied(model, f"L{i}.gateup", "gateup", i, [f"{m}.gate_proj", f"{m}.up_proj"], "in"))
        units.append(_single(model, f"L{i}.down", "down", i, f"{m}.down_proj"))
    return units


def total_dense(units: list[Unit]) -> int:
    return sum(u.dense_params for u in units)


def realized_ratio(units: list[Unit], ks: dict[str, int]) -> float:
    """Fraction of compressible-linear weights removed by the allocation ``ks``."""
    kept = sum(u.params(ks.get(u.name, 0)) for u in units)
    return 1.0 - kept / total_dense(units)
