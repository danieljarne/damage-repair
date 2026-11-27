"""Projector modules, the bank that owns them, and the exact merge into low-rank factors.

Adapted from calibration-data-lsp (Apache-2.0, commit 75dc3d7), src/fsc/project.py.
Changes: output-tied units (K/V) whose members share the output factor B = U_perp;
``swapped`` shares both A and B tensors by identity; the free-factor control
(FactorBank) is dropped.

A unit removes k directions with the orthogonal projector P = I - U U^T, where
U = qf(V) is the orthonormal factor of the thin QR of an unconstrained V (d x k).
Input-side units apply P to the shared input of all members, output-side units
to the bias-free output of every member (biases are left unchanged). The
projection runs in activation space, so no dense projected weight is formed and the
decoder blocks, norms and residual connections are untouched.

During training the effective operator is P_{alpha,m} = I - alpha U diag(m) U^T:
alpha ramps from 0 to 1 over the first epoch and m is a Bernoulli keep-mask
(direction dropout) shared by the members of a tied group.

``merged`` swaps every unit for its exact factors:
    input side   W_m P = (W_m U_perp) U_perp^T     shared A = U_perp^T,   B_m = W_m U_perp
    output side  P W_m = U_perp (U_perp^T W_m)     shared B = U_perp,     A_m = U_perp^T W_m
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import Unit


def _key(name: str) -> str:
    return name.replace(".", "_")


def _parent(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    parent_path, attr = path.rsplit(".", 1)
    return model.get_submodule(parent_path), attr


class Projector(nn.Module):
    """Removes span(qf(V)) from a d-dimensional activation."""

    def __init__(self, V: torch.Tensor):
        super().__init__()
        self.V = nn.Parameter(V.detach().to(torch.float32).clone())
        self.dev: torch.device | None = None       # compute device when V is kept elsewhere (CPU); None = V's device
        self.alpha = 1.0
        self.active = True
        self._Uc: torch.Tensor | None = None       # basis in compute dtype
        self._U_leaf: torch.Tensor | None = None   # qf(V) without graph; the micro-batches differentiate it
        self._mask: torch.Tensor | None = None
        self._key: torch.Tensor | None = None      # identity cache: the input seen last
        self._val: torch.Tensor | None = None

    @property
    def k(self) -> int:
        return self.V.shape[1] if self._Uc is None else self._Uc.shape[1]

    def device(self) -> torch.device:
        return self.V.device if self.dev is None else self.dev

    def on_device(self) -> torch.Tensor:
        """V on the compute device (a differentiable copy when V is kept in CPU memory)."""
        return self.V if self.V.device == self.device() else self.V.to(self.device(), non_blocking=True)

    def basis(self) -> torch.Tensor:
        """Orthonormal basis of span(V), on the compute device; differentiable through QR."""
        if self.V.shape[1] == 0:
            return self.V
        q, _ = torch.linalg.qr(self.on_device(), mode="reduced")
        return q

    def refresh(self, dtype: torch.dtype, drop_p: float = 0.0,
                generator: torch.Generator | None = None) -> None:
        """Recompute U from V; call before each forward pass that should see V."""
        self._Uc = self.basis().to(dtype)
        if drop_p > 0 and self.k > 0:
            keep = torch.rand(self.k, device=self.device(), generator=generator) >= drop_p
            self._mask = keep.to(dtype)
        else:
            self._mask = None
        self.clear()

    def begin_step(self, drop_p: float = 0.0, generator: torch.Generator | None = None) -> None:
        """One QR per optimiser step: micro-batches accumulate into a detached basis. No graph is
        kept through QR (its saved R factors are ~0.7x the bases at 14B); ``end_step`` recomputes
        it per unit for the single backward."""
        self._Uc = None                     # drop the evaluation-mode basis before allocating this one
        with torch.no_grad():
            self._U_leaf = self.basis().requires_grad_(True)
        if drop_p > 0 and self.k > 0:
            keep = torch.rand(self.k, device=self.device(), generator=generator) >= drop_p
            self._mask = keep.float()
        else:
            self._mask = None

    def begin_micro(self, dtype: torch.dtype) -> None:
        """Cast the step's basis for one micro-batch (a fresh graph node each time)."""
        self._Uc = self._U_leaf.to(dtype)
        if self._mask is not None:
            self._mask = self._mask.to(dtype)
        self.clear()

    def end_step(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(U with graph, accumulated dL/dU) for the single backward through QR. QR is recomputed
        here from the same V (deterministic), so only this unit's graph is ever live."""
        out = None
        if self._U_leaf is not None and self._U_leaf.grad is not None:
            out = (self.basis(), self._U_leaf.grad)
        self._U_leaf = None
        self._Uc = None
        return out

    def set_basis(self, U: torch.Tensor, dtype: torch.dtype) -> None:
        """Use a fixed orthonormal basis (no gradient); for allocation measurements."""
        self._Uc = U.to(dtype)
        self._mask = None
        self.clear()

    def clear(self) -> None:
        self._key = None
        self._val = None

    def idle(self) -> bool:
        return (not self.active) or self.alpha == 0.0 or self._Uc is None or self.k == 0

    def remove(self, x: torch.Tensor) -> torch.Tensor:
        # Arithmetic in the compute dtype (e.g. fp32 on a bf16 backbone): x - U U^T x cancels
        # most of x when many directions are removed, which bf16 cannot resolve.
        U = self._Uc
        xc = x.to(U.dtype)
        c = xc @ U
        if self._mask is not None:
            c = c * self._mask
        if self.alpha != 1.0:
            c = c * self.alpha
        return (xc - c @ U.T).to(x.dtype)

    def project_shared(self, x: torch.Tensor) -> torch.Tensor:
        """Project an input shared by several members, computing it once per forward."""
        if self.idle():
            return x
        if x is self._key:
            return self._val
        y = self.remove(x)
        self._key, self._val = x, y
        return y


class InProj(nn.Module):
    """Member of an input-side unit: W (P x) + b."""

    def __init__(self, linear: nn.Linear, proj: Projector):
        super().__init__()
        self.linear = linear
        object.__setattr__(self, "proj", proj)   # owned by the bank, not by the model

    def forward(self, x):
        return self.linear(self.proj.project_shared(x))


class OutProj(nn.Module):
    """Member of an output-side unit: P (W x) + b, the bias left unchanged."""

    def __init__(self, linear: nn.Linear, proj: Projector):
        super().__init__()
        self.linear = linear
        object.__setattr__(self, "proj", proj)

    def forward(self, x):
        y = self.linear(x)
        p = self.proj
        if p.idle():
            return y
        b = self.linear.bias
        return p.remove(y) if b is None else p.remove(y - b) + b


class ProjectorBank(nn.Module):
    """All projectors of a model. Holds the only trainable parameters (the V's)."""

    def __init__(self, units: list[Unit], Vs: dict[str, torch.Tensor]):
        super().__init__()
        self.units = [u for u in units if u.name in Vs]
        self.projs = nn.ModuleDict({_key(u.name): Projector(Vs[u.name]) for u in self.units})
        self._swaps: list[tuple[nn.Module, str, nn.Module]] = []

    def __getitem__(self, name: str) -> Projector:
        return self.projs[_key(name)]

    @property
    def attached(self) -> bool:
        return bool(self._swaps)

    # -- wiring ---------------------------------------------------------------
    def attach(self, model: nn.Module) -> None:
        assert not self._swaps, "bank already attached"
        for u in self.units:
            p = self[u.name]
            for path in u.members:
                parent, attr = _parent(model, path)
                lin = getattr(parent, attr)
                if not isinstance(lin, nn.Linear):
                    raise TypeError(f"{path} is already wrapped ({type(lin).__name__})")
                wrapper = InProj(lin, p) if u.side == "in" else OutProj(lin, p)
                setattr(parent, attr, wrapper)
                self._swaps.append((parent, attr, lin))

    def detach(self) -> None:
        for parent, attr, lin in reversed(self._swaps):
            setattr(parent, attr, lin)
        self._swaps = []

    # -- state ----------------------------------------------------------------
    def set_active(self, flag: bool) -> None:
        for p in self.projs.values():
            p.active = flag

    def set_alpha(self, alpha: float) -> None:
        for p in self.projs.values():
            p.alpha = float(alpha)

    def refresh(self, dtype, drop_p=0.0, generator=None) -> None:
        for p in self.projs.values():
            p.refresh(dtype, drop_p, generator)

    def clear(self) -> None:
        for p in self.projs.values():
            p.clear()

    def begin_step(self, drop_p=0.0, generator=None) -> None:
        for p in self.projs.values():
            p.begin_step(drop_p, generator)

    def begin_micro(self, dtype) -> None:
        for p in self.projs.values():
            p.begin_micro(dtype)

    def end_step(self) -> None:
        """Backpropagate the step's accumulated basis gradients through QR, once, unit by unit
        (the units are independent), so each unit's basis and basis gradient are freed before the
        next unit's V gradient is allocated."""
        for p in self.projs.values():
            r = p.end_step()
            if r is not None:
                torch.autograd.backward(r[0], r[1])
                del r

    def ortho_penalty(self, backward_scale: float | None = None) -> torch.Tensor:
        """Sum over units of the mean absolute off-diagonal inner product between columns of V, on
        the compute device. With ``backward_scale``, each unit's term is backpropagated (scaled) as
        soon as it is computed, so only one unit's k x k Gram is ever live; the sum is returned
        detached (its gradient is the same as backpropagating the scaled sum)."""
        total = None
        for p in self.projs.values():
            k = p.V.shape[1]
            if k < 2:
                continue
            V = p.on_device()
            g = V.T @ V
            off = (g.abs().sum() - g.diagonal().abs().sum()) / (k * (k - 1))
            if backward_scale is not None and off.requires_grad:
                (backward_scale * off).backward()
                off = off.detach()
            total = off if total is None else total + off
        if total is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return total

    def export(self) -> dict[str, torch.Tensor]:
        """Orthonormal removed bases U = qf(V), on CPU, float32."""
        with torch.no_grad():
            return {u.name: self[u.name].basis().detach().float().cpu() for u in self.units}

    def raw(self) -> dict[str, torch.Tensor]:
        return {u.name: self[u.name].V.detach().float().cpu().clone() for u in self.units}

    def load_raw(self, Vs: dict[str, torch.Tensor]) -> None:
        if set(Vs) != {u.name for u in self.units}:
            raise KeyError("checkpoint units do not match the bank's units")
        with torch.no_grad():
            for u in self.units:
                self[u.name].V.copy_(Vs[u.name].to(self[u.name].V.device))


# ----------------------------------------------------------------------------
# Merging
# ----------------------------------------------------------------------------

def complement_basis(U: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis of span(U)^perp, for U (d x k) with orthonormal columns."""
    d, k = U.shape
    q, _ = torch.linalg.qr(U.double(), mode="complete")
    return q[:, k:]


class LowRankLinear(nn.Module):
    """y = B (A x) + b. A (input-tied) or B (output-tied) may be shared across a group."""

    def __init__(self, A: nn.Parameter, B: nn.Parameter, bias: torch.Tensor | None):
        super().__init__()
        self.A = A
        self.B = B
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.in_features = A.shape[1]
        self.out_features = B.shape[0]

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B, self.bias)


def merge_factors(model: nn.Module, unit: Unit, U: torch.Tensor, dtype: torch.dtype | None = None):
    """Exact factors of a unit whose removed subspace has orthonormal basis U.

    Returns [(path, A, B, bias), ...] on the weight's device, computed in float64 and
    cast to ``dtype`` if given. The shared factor (A on the input side, B on the
    output side) is one tensor object for the whole group.
    """
    cast = (lambda t: t.to(dtype)) if dtype is not None else (lambda t: t)

    def lin(path):
        m = model.get_submodule(path)
        return getattr(m, "linear", m)

    dev = lin(unit.members[0]).weight.device
    Up = complement_basis(U.to(dev))
    out = []
    if unit.side == "in":
        A = cast(Up.T.contiguous())
        for path in unit.members:
            l = lin(path)
            out.append((path, A, cast(l.weight.double() @ Up), l.bias))
    else:
        B = cast(Up.contiguous())
        for path in unit.members:
            l = lin(path)
            out.append((path, cast(Up.T @ l.weight.double()), B, l.bias))
    return out


@contextmanager
def swapped(model: nn.Module, parts: list[tuple[str, torch.Tensor, torch.Tensor, object]],
            dtype: torch.dtype | None = None):
    """Replace members by LowRankLinear(A, B, bias) for every (path, A, B, bias) in parts.

    Parts that pass the same A (or B) tensor object share one stored Parameter.
    The original modules are restored on exit.
    """
    swaps, shared = [], {}

    def param(t, dt):
        if id(t) not in shared:
            shared[id(t)] = nn.Parameter(t.to(dt), requires_grad=False)
        return shared[id(t)]

    try:
        for path, A, B, bias in parts:
            parent, attr = _parent(model, path)
            lin = getattr(parent, attr)
            dt = dtype or getattr(lin, "linear", lin).weight.dtype
            setattr(parent, attr, LowRankLinear(param(A, dt), param(B, dt), bias))
            swaps.append((parent, attr, lin))
        yield model
    finally:
        for parent, attr, lin in reversed(swaps):
            setattr(parent, attr, lin)


def merge_parts(model: nn.Module, units: list[Unit], bases: dict[str, torch.Tensor],
                dtype: torch.dtype | None = None) -> list:
    parts = []
    for u in units:
        U = bases.get(u.name)
        if U is not None and U.shape[1] > 0:
            parts += merge_factors(model, u, U, dtype)
    return parts


@contextmanager
def merged(model: nn.Module, units: list[Unit], bases: dict[str, torch.Tensor],
           dtype: torch.dtype | None = None):
    """Swap every unit with a non-empty removed basis for its exact low-rank factors."""
    with swapped(model, merge_parts(model, units, bases, dtype), dtype):
        yield model


def stored_params(model: nn.Module, units: list[Unit]) -> int:
    """Weights currently stored by the members of ``units`` (shared tensors once, no biases)."""
    seen, total = set(), 0
    for u in units:
        for path in u.members:
            for name, p in model.get_submodule(path).named_parameters():
                if name.endswith("bias") or id(p) in seen:
                    continue
                seen.add(id(p))
                total += p.numel()
    return total
