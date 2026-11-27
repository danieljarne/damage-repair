"""Second-order statistics of every unit on the (padded) maths training batches.

Adapted from calibration-data-lsp (Apache-2.0, commit 75dc3d7), src/fsc/stats.py.
Changes: padded variable-length batches (pad positions are masked out); output-tied
units sum the bias-free output Grams of their members; batches come from a loader.

Input-side units need the Gram of their shared input, G = X^T X / n. Output-side
units need the Gram of their bias-free output, sum_m W_m G_m W_m^T, accumulated
directly from the outputs. Per-batch products run in float32 (TF32 off) and
accumulate in ``acc_dtype``.
"""

from __future__ import annotations

import torch

from .arch import Unit


@torch.no_grad()
def collect_grams(model, units: list[Unit], loader, device, acc_dtype=torch.float64, store=None
                  ) -> tuple[dict[str, torch.Tensor], int]:
    """Gram matrix per unit (normalised by the number of non-pad tokens) and that count.
    Products run on ``device``; the accumulators live on ``store`` (default: ``device``), e.g.
    the CPU when the fp64 Grams of a large model do not fit next to it on the GPU."""
    store = store or device
    grams = {u.name: torch.zeros(u.d, u.d, dtype=acc_dtype, device=store) for u in units}
    state: dict = {"mask": None}
    hooks = []

    def in_hook(name):
        def fn(_mod, args):
            x = args[0][state["mask"]].float()
            grams[name].add_((x.T @ x).to(device=grams[name].device, dtype=acc_dtype))
        return fn

    def out_hook(name):
        def fn(mod, _args, y):
            y = y[state["mask"]].float()
            if mod.bias is not None:
                y = y - mod.bias.float()
            grams[name].add_((y.T @ y).to(device=grams[name].device, dtype=acc_dtype))
        return fn

    for u in units:
        if u.side == "in":   # members share one input: hook the first
            hooks.append(model.get_submodule(u.members[0]).register_forward_pre_hook(in_hook(u.name)))
        else:                # members have separate outputs: sum their Grams
            for p in u.members:
                hooks.append(model.get_submodule(p).register_forward_hook(out_hook(u.name)))

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    n_tok = 0
    try:
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            state["mask"] = mask.bool()
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            n_tok += int(mask.sum())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        for h in hooks:
            h.remove()
    for g in grams.values():
        g.div_(n_tok)
    return grams, n_tok
