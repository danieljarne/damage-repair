"""Measured-KL rank allocation: how many directions each unit removes under a global budget.

Adapted from calibration-data-lsp (Apache-2.0, commit 75dc3d7), src/fsc/alloc.py.
Changes: KL is measured on the response tokens of padded maths batches (the positions
the training loss sees) instead of fixed-length windows; the uniform allocator is
dropped.

Truncate one unit at a time to each point of a removal grid, with the rest of the
network dense, and record the KL divergence this induces on the output
distribution. Starting dense, a greedy allocator repeatedly takes the move with
the smallest KL increase per parameter saved, then trims the last move to land on
the target (Bini et al., 2026).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .arch import Unit, total_dense, lm_logits
from .project import ProjectorBank


def grid_ks(u: Unit, fracs: list[float]) -> list[int]:
    return sorted({int(round(f * u.d)) for f in fracs} - {0})


def response_logits(model, batch: dict, device) -> torch.Tensor:
    """Logits at the positions that predict response tokens, shape (n_response_tokens, vocab)."""
    out = model.model(input_ids=batch["input_ids"].to(device),
                      attention_mask=batch["attention_mask"].to(device), use_cache=False)
    sel = (batch["labels"][:, 1:] != -100).to(device)
    return lm_logits(model, out.last_hidden_state[:, :-1][sel])


def kl_sum(logp_t: torch.Tensor, s_logits: torch.Tensor, chunk: int = 1024) -> float:
    """Sum over rows of KL(p_t || p_s); logp_t are teacher log-probs (fp32), rows are tokens."""
    total = 0.0
    for i in range(0, s_logits.shape[0], chunk):
        lt = logp_t[i:i + chunk]
        ls = s_logits[i:i + chunk].float().log_softmax(-1)
        total += float((lt.exp() * (lt - ls)).sum())
    return total


@torch.no_grad()
def measure_kl_curves(model, units: list[Unit], bases: dict, loader, fracs: list[float],
                      dtype: torch.dtype, device, log=print) -> tuple[dict[str, dict[int, float]], int]:
    """Per-unit mean KL(dense || unit truncated to k) per response token, for every grid k."""
    bank = ProjectorBank(units, {u.name: torch.zeros(u.d, 0) for u in units}).to(device)
    bank.attach(model)
    bank.set_active(False)
    try:
        # candidate bases are built per unit when needed: holding every unit's grid at once
        # does not fit next to a large model (about 70 GB at 14B)
        sums = {u.name: {k: 0.0 for k in grid_ks(u, fracs)} for u in units}
        n_tok, t0 = 0, time.time()
        batches = list(loader)
        for b, batch in enumerate(batches):
            logp_t = response_logits(model, batch, device).float().log_softmax(-1)
            for u in units:
                p = bank[u.name]
                p.active = True
                for k in grid_ks(u, fracs):
                    p.set_basis(bases[u.name].removed(k, device=device).to(dtype), dtype)
                    sums[u.name][k] += kl_sum(logp_t, response_logits(model, batch, device))
                p.active = False
                p.clear()
            n_tok += logp_t.shape[0]
            del logp_t
            log(f"  kl-measure batch {b + 1}/{len(batches)} ({time.time() - t0:.0f}s)")
        return {name: {k: s / n_tok for k, s in d.items()} for name, d in sums.items()}, n_tok
    finally:
        bank.detach()


def _curve(curve: dict[int, float]):
    """Nondecreasing piecewise-linear interpolant through (0, 0) and the grid."""
    ks = [0] + sorted(curve)
    vals = np.maximum.accumulate(np.array([0.0] + [curve[k] for k in sorted(curve)]))
    return ks, (lambda k: float(np.interp(k, ks, vals)))


def greedy_alloc(units: list[Unit], curves: dict[str, dict[int, float]],
                 target: float) -> tuple[dict[str, int], float]:
    """Greedy measured-KL allocation; returns ks and the predicted (additive) KL."""
    need = target * total_dense(units)
    fns = {u.name: _curve(curves[u.name]) for u in units}
    state = {u.name: 0 for u in units}
    saved, last = 0, None
    while saved < need:
        best = None
        for u in units:
            k0 = state[u.name]
            s0 = u.savings(k0)
            grid, f = fns[u.name]
            f0 = f(k0)
            for k1 in grid:
                if k1 <= k0:
                    continue
                s1 = u.savings(k1)
                if s1 <= s0:
                    continue
                cost = (f(k1) - f0) / (s1 - s0)
                if best is None or cost < best[0]:
                    best = (cost, u, k0, k1)
        if best is None:
            raise ValueError(f"target {target} not reachable on the measurement grid")
        _, u, k0, k1 = best
        saved += u.savings(k1) - u.savings(k0)
        state[u.name] = k1
        last = (u, k0, k1, saved - (u.savings(k1) - u.savings(k0)))

    # Trim the last move to the smallest k that still meets the target.
    u, k0, k1, saved_before = last
    required = need - saved_before
    lo, hi = k0 + 1, k1
    while lo < hi:
        mid = (lo + hi) // 2
        if u.savings(mid) - u.savings(k0) >= required:
            hi = mid
        else:
            lo = mid + 1
    state[u.name] = lo
    predicted = sum(fns[v.name][1](state[v.name]) for v in units)
    return state, predicted
