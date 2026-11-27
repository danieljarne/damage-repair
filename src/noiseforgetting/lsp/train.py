"""LSP trainer: a response-token objective on the frozen backbone.

Ported from BMAS ``src/bmas/train.py`` @ dd8383f. Changes: resumable training state
(``resume_every``, ``bmas.resume``) is dropped (a 7B run fits one job); ``backbone_checksum`` is
inlined from ``bmas.model``. The objectives, step structure, chunked loss, clipping, schedules,
optimiser (incl. the CPU-offloaded Adam) and checkpoint selection are unchanged.

Objectives, summed over the positions that predict response tokens:
    ce  cross-entropy against the response tokens (LSP^T on self-distilled data)
    kl  KL(p_dense || p_restricted), the dense distribution computed on the fly with the
        intervention switched off (``iv.dense()``): standard LSP distillation

Every optimiser step is one entry of an explicit batch plan (``data.batch_plan``), split
into micro-batches. The loss of a step is the sum of the per-position losses of all its
micro-batches divided by the step's total number of response tokens, so the gradient does
not depend on how a step is split into micro-batches, and no micro-batch is ever carried
across steps or epochs.

Validation always runs at the intervention's evaluation operator (``eval_mode``: the
fully applied restriction, no direction dropout) with the model in eval mode, on the
training objective. The best checkpoint by validation loss is kept.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from .arch import lm_logits


@torch.no_grad()
def backbone_checksum(model) -> float:
    """Order-sensitive float64 checksum of every backbone parameter (detects any change)."""
    total = torch.zeros((), dtype=torch.float64, device=next(model.parameters()).device)
    for i, p in enumerate(model.parameters()):
        total += (i + 1) * p.double().sum() + p.double().abs().sum()
    return float(total)


OBJECTIVES = ("ce", "kl")


# Response positions per lm_head call. The full-vocabulary fp32 logits of a whole micro-batch
# (thousands of positions x 152K vocabulary) do not fit next to a 14B backbone, so the head and
# the per-position loss run chunk by chunk, each chunk under activation checkpointing: only one
# chunk's logits are ever live, in the forward pass and in the backward pass.
LOSS_CHUNK = 1024


def _response_hidden(model, batch):
    """Final hidden states at the positions that predict response tokens, and those tokens."""
    out = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    labels = batch["labels"][:, 1:]
    sel = labels != -100
    return out.last_hidden_state[:, :-1][sel], labels[sel]


def _response_logits(model, batch):
    """Logits (fp32) at the positions that predict response tokens, and those tokens."""
    h, targets = _response_hidden(model, batch)
    return lm_logits(model, h).float(), targets


def _chunked_sum(fn, *xs):
    """sum_i fn(*chunk_i(xs)), checkpointing each chunk when gradients flow."""
    total, chunk = 0.0, LOSS_CHUNK
    for i in range(0, xs[0].shape[0], chunk):
        part = [x[i:i + chunk] for x in xs]
        if torch.is_grad_enabled() and any(x.requires_grad for x in part):
            total = total + torch.utils.checkpoint.checkpoint(fn, *part, use_reentrant=False)
        else:
            total = total + fn(*part)
    return total


def response_loss(model, batch):
    """Summed CE on response tokens only."""
    h, targets = _response_hidden(model, batch)
    ce = lambda h, y: F.cross_entropy(lm_logits(model, h).float(), y, reduction="sum")
    return _chunked_sum(ce, h, targets), int(targets.numel())


def kl_loss(model, iv, batch):
    """Summed KL(p_dense || p_restricted) over the response-predicting positions. The teacher is
    kept as final hidden states (lm_head is never restricted), its logits recomputed per chunk."""
    with torch.no_grad(), iv.dense():
        h_t, _ = _response_hidden(model, batch)

    def kl(h_s, h_t):
        with torch.no_grad():
            logp_t = lm_logits(model, h_t).float().log_softmax(-1)
        return F.kl_div(lm_logits(model, h_s).float().log_softmax(-1), logp_t, log_target=True, reduction="sum")

    h_s, targets = _response_hidden(model, batch)
    return _chunked_sum(kl, h_s, h_t), int(targets.numel())


def objective_loss(model, iv, batch, objective: str):
    if objective == "ce":
        return response_loss(model, batch)
    if objective == "kl":
        return kl_loss(model, iv, batch)
    raise ValueError(f"unknown objective {objective!r}")


@torch.no_grad()
def evaluate_loss(model, loader, iv=None, objective: str = "ce") -> float:
    """Mean per-response-token objective over ``loader`` (KL needs the intervention ``iv``)."""
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        loss, k = objective_loss(model, iv, batch, objective)
        total += loss.item()
        n += k
    return total / n


def accumulate_step(model, iv, ds, idx: list[int], micro_batch: int, collate_fn, device,
                    objective: str = "ce") -> tuple[float, int]:
    """Forward/backward of one optimiser step's examples, in micro-batches.

    Gradients accumulate as d/dθ [summed objective over the step / step's token count],
    independent of ``micro_batch``. Returns (summed loss, token count).
    """
    n_tok = ds.n_response_tokens(idx)
    loss_sum = 0.0
    for j in range(0, len(idx), micro_batch):
        batch = {k: v.to(device) for k, v in collate_fn([ds[i] for i in idx[j:j + micro_batch]]).items()}
        iv.begin_micro()
        loss, _ = objective_loss(model, iv, batch, objective)
        (loss / n_tok).backward()
        iv.end_micro()
        loss_sum += loss.item()
    return loss_sum, n_tok


def lr_lambda(schedule: str, warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        if schedule == "constant":
            return 1.0
        if schedule == "warmup_cosine":
            p = (step - warmup) / max(total - warmup, 1)
            return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
        raise ValueError(f"unknown schedule {schedule!r}")
    return f


class OffloadedAdam:
    """torch.optim.Adam with the fp32 master parameters and moments in CPU memory: the same update,
    for trainable sets whose optimiser state does not fit next to the backbone (14B, broad
    calibration). ``step`` moves each gradient to the CPU (freeing it on the GPU), updates there
    and copies the parameters back. ``inner`` is the torch optimiser, for the LR scheduler."""

    def __init__(self, params, **kw):
        self.params = list(params)
        # A parameter already in CPU memory (lsp.bases_device: cpu) is its own master.
        self.master = [p if p.device.type == "cpu" else torch.nn.Parameter(p.detach().to("cpu", copy=True))
                       for p in self.params]
        self.inner = torch.optim.Adam(self.master, **kw)

    @torch.no_grad()
    def step(self):
        for p, m in zip(self.params, self.master):
            if m is not p:
                m.grad = None if p.grad is None else p.grad.to("cpu")
                p.grad = None
        self.inner.step()
        for p, m in zip(self.params, self.master):
            if m is not p:
                p.copy_(m)
                m.grad = None

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            p.grad = None

    def state_dict(self) -> dict:
        return self.inner.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        """Moments and step counts; the masters are re-synchronised from the (restored) parameters,
        which equal them exactly after every step."""
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                if m is not p:
                    m.copy_(p.detach().to("cpu"))
        self.inner.load_state_dict(sd)


def make_optimizer(params, oc: dict, total_steps: int):
    if oc["name"] != "adam":
        raise ValueError(f"unknown optimiser {oc['name']!r}")
    kw = dict(lr=oc["lr"], betas=tuple(oc["betas"]), eps=oc["eps"], weight_decay=oc["weight_decay"])
    opt = OffloadedAdam(params, **kw) if oc.get("offload") else torch.optim.Adam(params, **kw)
    warmup = oc["warmup_steps"] if "warmup_steps" in oc else int(oc.get("warmup_frac", 0.0) * total_steps)
    if oc["schedule"] == "warmup_cosine":
        warmup = max(1, warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(getattr(opt, "inner", opt), lr_lambda(oc["schedule"], warmup, total_steps))
    return opt, sched


def _save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(model, iv, ds, plan: list[list[int]], val_loader, *, collate_fn, micro_batch: int,
          optim: dict, eval_every: int, steps_per_epoch: int, out_dir: Path, meta: dict,
          objective: str = "ce", max_steps: int | None = None, gradient_checkpointing: bool = False,
          save_best: bool = True, save_last: bool = True, on_validate=None,
          select: tuple[str, str] = ("val_loss", "min"), log=print) -> dict:
    """Train ``iv`` in place on ``ds`` following ``plan`` with ``objective``; returns a summary.

    Writes train_log.jsonl, best.pt (unless ``save_best`` is off) and last.pt (if
    ``save_last``) into ``out_dir``. Raises if any backbone parameter changed.
    ``on_validate(step)``, if given, runs after every validation (restriction fully
    applied) and returns extra metrics to log. ``select = (metric, "min" | "max")`` picks
    best.pt among the validated checkpoints, step 0 (the initialisation) included; only a
    strict improvement replaces it, so ties keep the earliest checkpoint.
    """
    metric, mode = select
    if mode not in ("min", "max"):
        raise ValueError(f"select mode must be min or max, got {mode!r}")
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    total = len(plan) if max_steps is None else min(max_steps, len(plan))
    log_f = open(out_dir / "train_log.jsonl", "w")

    def record(**kv):
        log_f.write(json.dumps(kv) + "\n")
        log_f.flush()
        log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()))

    checksum = backbone_checksum(model)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    history, best = [], {"step": -1, "score": None}

    def validate(step):
        model.eval()
        iv.eval_mode()
        v = evaluate_loss(model, val_loader, iv, objective)
        history.append({"step": step, "val_loss": v})
        record(step=step, val_loss=v)
        if on_validate is not None:
            extra = on_validate(step)
            history[-1].update(extra)
            record(step=step, **extra)
        if metric not in history[-1]:
            raise KeyError(f"checkpoint selection metric {metric!r} was not computed at step {step}")
        score = history[-1][metric]
        if best["score"] is None or (score < best["score"] if mode == "min" else score > best["score"]):
            best.update(step=step, score=score, val_loss=v)
            if save_best:
                _save({"intervention": iv.state(), "step": step, "val_loss": v, metric: score, "meta": meta},
                      out_dir / "best.pt")

    try:
        with iv.applied(model):
            params = iv.trainable()
            if not params:
                raise ValueError(f"{iv.method} intervention has no trainable parameters")
            opt, sched = make_optimizer(params, optim, total)
            validate(0)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for s in range(total):
                step = s + 1
                if gradient_checkpointing:
                    model.train()   # HF only checkpoints in train mode; Qwen2 has no dropout
                iv.begin_step(step)
                loss_sum, n_tok = accumulate_step(model, iv, ds, plan[s], micro_batch, collate_fn, device,
                                                  objective)
                extra = iv.end_step()
                gnorm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in params if p.grad is not None))
                clip_scale = 1.0
                if optim.get("clip") and gnorm > optim["clip"]:      # global norm clipping (Experiment 1 v2)
                    clip_scale = optim["clip"] / gnorm
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(clip_scale)
                lr = sched.get_last_lr()[0]
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                record(step=step, epoch=(step - 1) // steps_per_epoch, train_loss=loss_sum / n_tok,
                       n_tokens=n_tok, grad_norm=gnorm, clip_scale=clip_scale, lr=lr, sec_per_step=(time.time() - t0) / step,
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0, **extra)
                if step % eval_every == 0 or step == total:
                    validate(step)
            train_seconds = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
            if save_last:
                _save({"intervention": iv.state(), "step": total, "val_loss": history[-1]["val_loss"], "meta": meta},
                      out_dir / "last.pt")
    finally:   # also on errors (e.g. an OOM while calibrating)
        if gradient_checkpointing:
            model.gradient_checkpointing_disable()
        model.eval()
        log_f.close()
    if backbone_checksum(model) != checksum:
        raise RuntimeError("backbone parameters changed during training")

    vals = [h["val_loss"] for h in history]
    return {
        "objective": objective, "steps": total, "initial_val_loss": vals[0], "final_val_loss": vals[-1],
        "selection": {"metric": metric, "mode": mode, "best_score": best["score"],
                      "initial_score": history[0][metric], "final_score": history[-1][metric]},
        "best_val_loss": best["val_loss"], "best_step": best["step"],
        # Best checkpoint is the last one: still improving on the selection metric at this budget.
        "budget_limited": best["step"] == total and len(vals) > 1,
        "last_interval_improvement": (vals[-2] - vals[-1]) if len(vals) > 1 else None,
        "train_seconds": train_seconds, "peak_mem_gb": peak, "val_history": history,
        "backbone_unchanged": True,
    }
