"""The projector bank as one trainable intervention.

Ported from BMAS ``src/bmas/interventions.py`` @ dd8383f (classes ``Intervention`` and
``LSPIntervention``). Changes: the residual-bottleneck intervention and the recovery hook are
dropped; ``Intervention``'s generic context managers are folded into ``LSPIntervention``. The
behaviour of every method is unchanged.

Forms of the same model:

    applied(model)    projector wrappers on the linear layers, fp32 projection arithmetic (training)
    deployed(model)   the exact merged low-rank factors (what is evaluated and exported)
    dense()           inside applied(): every projector idle, i.e. the unrestricted model (KL targets)
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from . import project as lsp_project
from .arch import Unit, realized_ratio, total_dense


class LSPIntervention:
    """Learnable subspace projections inside every attention and MLP linear map."""

    method = "lsp"

    def __init__(self, units: list[Unit], bases: dict[str, torch.Tensor], *,
                 compute_dtype=torch.bfloat16, drop_p: float = 0.0, lam_ort: float = 0.0,
                 alpha_steps: int = 0, seed: int = 0, bases_device: str | None = None):
        self.units = units
        self.bases_device = bases_device      # e.g. "cpu": V (and its Adam state) in CPU memory
        self.ks = {u.name: int(bases[u.name].shape[1]) if u.name in bases else 0 for u in units}
        self.bank = lsp_project.ProjectorBank(units, {k: v for k, v in bases.items() if v.shape[1] > 0})
        self.compute_dtype, self.drop_p, self.lam_ort = compute_dtype, drop_p, lam_ort
        self.alpha_steps, self.seed = alpha_steps, seed
        self.alpha = 1.0
        self.gen = None

    def attach(self, model) -> None:
        device = next(model.parameters()).device
        if self.bases_device is None:
            self.bank.to(device)
        else:                                 # V stays in (pinned) host memory; QR etc. run on ``device``
            pin = device.type == "cuda"
            for p in self.bank.projs.values():
                p.dev = device
                v = p.V.data.to(self.bases_device)
                p.V.data = v.pin_memory() if pin and not v.is_pinned() else v
        self.bank.attach(model)
        if self.gen is None:
            self.gen = torch.Generator(device=device).manual_seed(self.seed + 1)
        self.eval_mode()

    def detach(self) -> None:
        self.bank.clear()
        self.bank.detach()

    @contextmanager
    def applied(self, model):
        self.attach(model)
        try:
            yield self
        finally:
            self.detach()

    @contextmanager
    def deployed(self, model):
        """The merged low-rank factors (what is evaluated and reported)."""
        was = self.bank.attached
        if was:
            self.bank.detach()
        dtype = next(model.parameters()).dtype
        device = next(model.parameters()).device
        bases = {k: v.to(device) for k, v in self.bank.export().items()}
        try:
            with lsp_project.merged(model, self.units, bases, dtype):
                yield self
        finally:
            if was:
                self.bank.attach(model)

    @contextmanager
    def dense(self):
        """Every projector idle: the wrapped model computes the dense function exactly.
        Re-entrant: a nested dense() (e.g. dense-vs-dense KL) leaves the projectors idle."""
        self._dense_depth = getattr(self, "_dense_depth", 0) + 1
        self.bank.set_active(False)
        self.bank.clear()
        try:
            yield self
        finally:
            self._dense_depth -= 1
            if self._dense_depth == 0:
                self.bank.set_active(True)
            self.bank.clear()

    def trainable(self):
        return [p.V for p in self.bank.projs.values()]

    def begin_step(self, step: int) -> None:
        self.alpha = 1.0 if self.alpha_steps <= 0 else min(1.0, step / self.alpha_steps)
        self.bank.set_alpha(self.alpha)
        self.bank.begin_step(self.drop_p, self.gen)

    def begin_micro(self) -> None:
        self.bank.begin_micro(self.compute_dtype)

    def end_micro(self) -> None:
        self.bank.clear()

    def end_step(self) -> dict:
        self.bank.end_step()
        pen = self.bank.ortho_penalty(self.lam_ort if self.lam_ort > 0 else None)   # backpropagated unit by unit
        return {"alpha": self.alpha, "ortho_penalty": float(pen)}

    def eval_mode(self) -> None:
        self.bank.set_alpha(1.0)
        with torch.no_grad():
            self.bank.refresh(self.compute_dtype, 0.0)

    def state(self) -> dict:
        return {"method": self.method, "ks": self.ks, "Vs": self.bank.raw()}

    def load_state(self, s: dict) -> None:
        if s["ks"] != self.ks:
            raise ValueError("checkpoint allocation differs from this intervention's allocation")
        self.bank.load_raw(s["Vs"])

    def describe(self, model) -> dict:
        # Dense size, whether ``model`` is currently dense, wrapped or merged.
        n = (sum(p.numel() for p in model.parameters()) - lsp_project.stored_params(model, self.units)
             + total_dense(self.units))
        saved = sum(u.savings(self.ks[u.name]) for u in self.units)
        return {"method": self.method, "realized_ratio": realized_ratio(self.units, self.ks),
                "compressible_params": total_dense(self.units),
                "n_units": len(self.units), "n_dense_units": sum(k == 0 for k in self.ks.values()),
                "removed_directions": sum(self.ks.values()),
                "deployed_params": n - saved, "deployed_bytes_bf16": 2 * (n - saved)}
