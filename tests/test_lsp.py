"""LSP baseline: grouping, exact merge and dense export, statistics, init, allocation, trainer, data.

Most checks are ported from BMAS (fmfsa/bmas @ dd8383f: tests/test_lsp.py, tests/test_train.py and the
LSP cases of tests/test_interventions.py) and run on a tiny random Qwen2 on CPU in fp32, where a logic
error shows up as a large relative difference. They are the parity checks for running the vendored
code under this repository's torch / transformers versions. New here: the pool draw and the dense
export (``lsp_run.dense_weights_``).
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from noiseforgetting.lsp.alloc import greedy_alloc, measure_kl_curves  # noqa: E402
from noiseforgetting.lsp.arch import Unit, discover_units, realized_ratio, total_dense  # noqa: E402
from noiseforgetting.lsp.data import PoolDataset, batch_plan, collate, draw_rows  # noqa: E402
from noiseforgetting.lsp.init import InBasis, OutBasis, build_bases, robust_cholesky  # noqa: E402
from noiseforgetting.lsp.intervention import LSPIntervention  # noqa: E402
from noiseforgetting.lsp.project import LowRankLinear, stored_params  # noqa: E402
from noiseforgetting.lsp.stats import collect_grams  # noqa: E402
from noiseforgetting.lsp.train import accumulate_step, evaluate_loss, objective_loss, train  # noqa: E402
from noiseforgetting.lsp_run import dense_weights_  # noqa: E402

OPT = {"name": "adam", "lr": 1e-2, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
       "schedule": "warmup_cosine", "warmup_frac": 0.25}


# ---------------------------------------------------------------------------- fixtures (from BMAS conftest)

def tiny_qwen(n_layers=2, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=257, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).to(torch.float32)
    # Larger weights than HF's 0.02 init and non-zero q/k/v biases, so a wrong projection or a
    # mishandled bias shows up clearly.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 2:
                p.normal_(0, 0.2)
            elif name.endswith("bias"):
                p.normal_(0, 0.5)
    return m.eval().requires_grad_(False)


def random_orthonormal(d, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return q


def forward_logits(model, ids, mask):
    pos = (mask.cumsum(-1) - 1).clamp_min(0).masked_fill(mask == 0, 1)
    return model(input_ids=ids, attention_mask=mask, position_ids=pos).logits.float()


def max_rel(a, b, mask=None):
    if mask is not None:
        a, b = a[mask.bool()], b[mask.bool()]
    return float((a - b).abs().max() / b.abs().max())


def toy_rows(n=8, seed=0, vocab=257):
    """Pool-like rows of random tokens: ``prompt_ids`` + labelled ``completion_ids``."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        lp, lr = int(torch.randint(3, 6, (1,), generator=g)), int(torch.randint(2, 9, (1,), generator=g))
        rows.append({"prompt_ids": torch.randint(6, vocab, (lp,), generator=g).tolist(),
                     "completion_ids": torch.randint(6, vocab, (lr,), generator=g).tolist(),
                     "completion_id": f"c{i:03d}", "source_row_index": i // 2})
    return rows


def toy_ds(n=8, seed=0):
    return PoolDataset(toy_rows(n, seed), max_len=64)


@pytest.fixture(scope="module")
def setup():
    model = tiny_qwen()
    ids = torch.randint(6, 257, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, :3] = 0          # left padding on the second row
    ids[1, :3] = 0
    return model, ids, mask


def make_iv(model, frac=0.3, seed=0, **kw):
    units = discover_units(model)
    bases = {u.name: random_orthonormal(u.d, max(1, int(frac * u.d)), seed + i).float()
             for i, u in enumerate(units) if u.name != "L0.o"}     # one unit stays dense
    return LSPIntervention(units, bases, compute_dtype=torch.float32, seed=seed, **kw)


# ---------------------------------------------------------------------------- grouping (transformers layout)

def test_qwen25_grouping_has_140_units():
    cfg = Qwen2Config(hidden_size=1536, intermediate_size=8960, num_hidden_layers=28, num_attention_heads=12,
                      num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    units = discover_units(model)
    assert len(units) == 140
    by_kind = {}
    for u in units:
        by_kind.setdefault(u.kind, []).append(u)
    assert {k: len(v) for k, v in by_kind.items()} == {"q": 28, "kv": 28, "o": 28, "gateup": 28, "down": 28}
    q, kv, o, gu, dn = (by_kind[k][0] for k in ("q", "kv", "o", "gateup", "down"))
    assert (q.side, q.d, q.members) == ("in", 1536, ["model.layers.0.self_attn.q_proj"])
    assert (kv.side, kv.d, kv.d_ins) == ("out", 256, [1536, 1536])          # shared K/V output projector
    assert (o.side, o.d) == ("in", 1536)
    assert (gu.side, gu.d, gu.d_outs) == ("in", 1536, [8960, 8960])          # shared gate/up input projector
    assert (dn.side, dn.d, dn.d_ins) == ("out", 1536, [8960])
    per_block = 1536 * 1536 * 2 + 2 * 256 * 1536 + 3 * 1536 * 8960
    assert total_dense(units) == 28 * per_block


# ---------------------------------------------------------------------------- identity, merge, export

def test_identity_reproduces_base(setup):
    model, ids, mask = setup
    base = forward_logits(model, ids, mask)
    for form in ("applied", "deployed"):
        iv = LSPIntervention(discover_units(model), {}, compute_dtype=torch.float32)
        with getattr(iv, form)(model):
            assert max_rel(forward_logits(model, ids, mask), base, mask) < 1e-6
    assert max_rel(forward_logits(model, ids, mask), base, mask) < 1e-6


def test_restriction_changes_model_and_detaches_cleanly(setup):
    model, ids, mask = setup
    base = forward_logits(model, ids, mask)
    iv = make_iv(model, frac=0.4)
    with iv.applied(model):
        assert max_rel(forward_logits(model, ids, mask), base, mask) > 1e-2
        with iv.dense():
            assert max_rel(forward_logits(model, ids, mask), base, mask) < 1e-6
    assert not [n for n, m in model.named_modules() if type(m).__name__ in ("InProj", "OutProj", "LowRankLinear")]
    assert max_rel(forward_logits(model, ids, mask), base, mask) < 1e-6


def test_merged_matches_unmerged(setup):
    model, ids, mask = setup
    iv = make_iv(model, frac=0.4)
    with iv.applied(model):
        a = forward_logits(model, ids, mask)
    with iv.deployed(model):
        b = forward_logits(model, ids, mask)
    assert max_rel(b, a, mask) < 1e-5


def test_export_structure(setup):
    """Shared K/V output factor, shared gate/up input factor, untouched biases, exact sizes."""
    model, _, _ = setup
    iv = make_iv(model, frac=0.6)
    n_dense_model = sum(p.numel() for p in model.parameters())
    biases = {n: p.detach().clone() for n, p in model.named_parameters() if n.endswith("bias")}
    with iv.deployed(model):
        for u in iv.units:
            mods = [model.get_submodule(p) for p in u.members]
            if iv.ks[u.name] == 0:
                assert all(isinstance(m, torch.nn.Linear) for m in mods), u.name
                continue
            assert all(isinstance(m, LowRankLinear) for m in mods), u.name
            r = u.d - iv.ks[u.name]
            if u.kind == "kv":
                k, v = mods
                assert k.B is v.B and k.A is not v.A and k.B.shape == (u.d, r)
            if u.kind == "gateup":
                g, up = mods
                assert g.A is up.A and g.B is not up.B and g.A.shape == (r, u.d)
        after = dict(model.named_parameters())
        for n, b in biases.items():
            assert n in after and torch.equal(after[n], b), n
        assert stored_params(model, iv.units) == sum(u.params(iv.ks[u.name]) for u in iv.units)
        assert sum(p.numel() for p in model.parameters()) == iv.describe(model)["deployed_params"]
    assert sum(p.numel() for p in model.parameters()) == n_dense_model
    assert iv.describe(model)["deployed_params"] < n_dense_model


def test_dense_export_equals_merged_factors(setup):
    """``dense_weights_`` writes W P / P W into a plain HF model with unchanged biases; that model
    computes the merged-factor model (BMAS test_merged_equals_dense_effective_weights, applied to
    the function the export uses)."""
    model, ids, mask = setup
    iv = make_iv(model, frac=0.4)
    with iv.deployed(model):
        want = forward_logits(model, ids, mask)
    dense = copy.deepcopy(model)
    biases = {n: p.detach().clone() for n, p in dense.named_parameters() if n.endswith("bias")}
    dense_weights_(dense, iv)
    assert all(type(m) is not LowRankLinear for m in dense.modules())
    for n, p in dense.named_parameters():
        if n.endswith("bias"):
            assert torch.equal(p, biases[n]), n
    assert max_rel(forward_logits(dense, ids, mask), want, mask) < 1e-5
    # the dense export of the untouched L0.o unit is the original weight
    assert torch.equal(dense.model.layers[0].self_attn.o_proj.weight, model.model.layers[0].self_attn.o_proj.weight)


def test_state_round_trip(setup):
    model, ids, mask = setup
    iv = make_iv(model, frac=0.3)
    with iv.applied(model):
        for p in iv.trainable():
            p.data.add_(0.05 * torch.randn_like(p))
        iv.eval_mode()
        want = forward_logits(model, ids, mask)
    other = make_iv(model, frac=0.3)
    other.load_state(iv.state())
    with other.applied(model):
        assert max_rel(forward_logits(model, ids, mask), want, mask) < 1e-6
    wrong = make_iv(model, frac=0.5)
    with pytest.raises(ValueError):
        wrong.load_state(iv.state())


def test_fp32_projection_on_bf16_backbone():
    ref_model = tiny_qwen()
    units = discover_units(ref_model)
    bases = {u.name: random_orthonormal(u.d, max(1, int(0.3 * u.d)), i).float() for i, u in enumerate(units)}
    ids = torch.randint(6, 257, (2, 10))
    mask = torch.ones_like(ids)
    with LSPIntervention(units, bases, compute_dtype=torch.float32).applied(ref_model):
        want = forward_logits(ref_model, ids, mask)
    model = copy.deepcopy(ref_model).to(torch.bfloat16)
    iv = LSPIntervention(discover_units(model), bases, compute_dtype=torch.float32, lam_ort=0.05)
    with iv.applied(model):
        got = model(input_ids=ids, attention_mask=mask).logits
        assert got.dtype == torch.bfloat16
        assert max_rel(got.float(), want) < 5e-2
        ds = toy_ds(4)
        iv.begin_step(1)
        accumulate_step(model, iv, ds, [0, 1, 2, 3], 2, collate(0), "cpu", "kl")
        iv.end_step()
    grads = [p.grad for p in iv.trainable()]
    assert all(g is not None and g.dtype == torch.float32 and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


# ---------------------------------------------------------------------------- statistics and init

def test_grams_on_padded_batches_match_manual():
    model = tiny_qwen()
    units = discover_units(model)
    ds = toy_ds(6)
    loader = torch.utils.data.DataLoader(ds, batch_size=3, collate_fn=collate(0))
    grams, n = collect_grams(model, units, loader, "cpu")
    assert n == sum(len(x) for x, _ in ds.items)
    xs, ks, vs = [], [], []
    hooks = [model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(lambda m, a: xs.append(a[0][0])),
             model.model.layers[0].self_attn.k_proj.register_forward_hook(lambda m, a, y: ks.append(y[0] - m.bias)),
             model.model.layers[0].self_attn.v_proj.register_forward_hook(lambda m, a, y: vs.append(y[0] - m.bias))]
    for x, _ in ds.items:     # one unpadded sequence at a time
        model.model(input_ids=torch.tensor([x]))
    for h in hooks:
        h.remove()
    X, K, V = (torch.cat(t).double() for t in (xs, ks, vs))
    assert torch.allclose(grams["L0.q"], X.T @ X / n, atol=1e-5)
    assert torch.allclose(grams["L0.kv"], (K.T @ K + V.T @ V) / n, atol=1e-5)


def _spd(d, seed=0, cond=50.0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    ev = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), d, dtype=torch.float64)
    return q @ torch.diag(ev) @ q.T


def _err(W, What, G):
    D = W - What
    return float(torch.trace(D @ G @ D.T))


def test_input_side_recast_matches_proposition():
    """E(W P_init) = sum_{i>r} s_i^2 + ||S_r C_r^+ C_{>r}||_F^2 (Bini et al., Prop. 1(ii))."""
    torch.manual_seed(0)
    d, m, k = 12, 20, 5
    W = torch.randn(m, d, dtype=torch.float64)
    G = _spd(d)
    b = InBasis([W], G)
    U = b.removed(k)
    P = torch.eye(d, dtype=torch.float64) - U @ U.T
    err = _err(W, W @ P, G)
    r = d - k
    C_r, C_t = b.S @ b.Vw[:, :r], b.S @ b.Vw[:, r:]
    excess = float(((torch.diag(b.sv[:r]) @ torch.linalg.pinv(C_r) @ C_t) ** 2).sum())
    assert abs(err - (b.whitened_error(k) + excess)) < 1e-8 * max(err, 1.0)


def test_output_tied_init_is_optimal_for_summed_error():
    torch.manual_seed(2)
    d_out, d_in, k = 8, 20, 3
    Wk, Wv = torch.randn(d_out, d_in, dtype=torch.float64), torch.randn(d_out, d_in, dtype=torch.float64)
    G = _spd(d_in, 3)
    b = OutBasis(Wk @ G @ Wk.T + Wv @ G @ Wv.T)
    U = b.removed(k)

    def summed(Uk):
        P = torch.eye(d_out, dtype=torch.float64) - Uk @ Uk.T
        return _err(Wk, P @ Wk, G) + _err(Wv, P @ Wv, G)

    best = summed(U)
    assert abs(best - b.whitened_error(k)) < 1e-8 * max(best, 1.0)
    for seed in range(20):
        assert summed(random_orthonormal(d_out, k, seed)) >= best - 1e-9


def test_cholesky_ridge_on_singular():
    G = torch.zeros(4, 4, dtype=torch.float64)
    G[0, 0] = 1.0
    L, eta = robust_cholesky(G)
    assert eta > 0 and torch.isfinite(L).all()


# ---------------------------------------------------------------------------- allocation

def test_greedy_prefers_cheap_units_and_trims():
    a = Unit("a", "q", 0, "in", ["a"], [16], [16])
    b = Unit("b", "q", 0, "in", ["b"], [16], [16])
    grid = [2, 4, 6, 8, 10, 12, 14]
    curves = {"a": {k: 0.001 * k for k in grid}, "b": {k: 0.1 * k for k in grid}}
    ks, _ = greedy_alloc([a, b], curves, 0.2)
    assert ks["a"] > 0 and ks["b"] == 0
    assert realized_ratio([a, b], ks) >= 0.2
    ks2 = dict(ks)
    ks2["a"] -= 1
    assert realized_ratio([a, b], ks2) < 0.2


def test_measured_kl_allocation_end_to_end():
    model = tiny_qwen()
    units = discover_units(model)
    ds = toy_ds(6)
    loader = torch.utils.data.DataLoader(ds, batch_size=3, collate_fn=collate(0))
    grams, _ = collect_grams(model, units, loader, "cpu")
    bases = build_bases(model, units, grams)
    fracs = [i / 8 for i in range(1, 8)]
    curves, n_tok = measure_kl_curves(model, units, bases, loader, fracs, torch.float32, "cpu", log=lambda *a: None)
    assert n_tok == ds.n_response_tokens(range(len(ds)))
    assert set(curves) == {u.name for u in units}
    assert all(v >= -1e-6 for c in curves.values() for v in c.values())
    assert not [m for m in model.modules() if type(m).__name__ in ("InProj", "OutProj")]
    for target in (0.1, 0.3, 0.5):
        ks, pred = greedy_alloc(units, curves, target)
        assert target <= realized_ratio(units, ks) < target + 0.05
        assert pred >= 0


# ---------------------------------------------------------------------------- trainer

@pytest.mark.parametrize("objective", ["ce", "kl"])
def test_gradient_independent_of_micro_batch(setup, objective):
    model, _, _ = setup
    ds = toy_ds(6)
    idx = [4, 0, 5, 2, 1, 3]
    grads = []
    for micro in (6, 1, 4):
        iv = make_iv(model, frac=0.5, lam_ort=0.05, alpha_steps=3)
        with iv.applied(model):
            iv.begin_step(1)
            _, n = accumulate_step(model, iv, ds, idx, micro, collate(0), "cpu", objective)
            iv.end_step()
            grads.append([p.grad.detach().clone() for p in iv.trainable()])
        assert n == ds.n_response_tokens(idx)
    for g in grads[1:]:
        for a, b in zip(grads[0], g):
            assert float((a - b).abs().max() / a.abs().max()) < 1e-4


def test_kl_objective_is_zero_without_restriction_and_positive_with_it(setup):
    model, _, _ = setup
    ds = toy_ds(4)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=collate(0))
    iv = make_iv(model, frac=0.5, alpha_steps=4)
    with iv.applied(model):
        iv.eval_mode()
        iv.bank.set_alpha(0.0)
        assert evaluate_loss(model, loader, iv, "kl") < 1e-6
        iv.bank.set_alpha(1.0)
        assert evaluate_loss(model, loader, iv, "kl") > 1e-3
        iv.begin_step(4)
        loss, n = accumulate_step(model, iv, ds, [0, 1, 2, 3], 2, collate(0), "cpu", "kl")
        iv.end_step()
    assert loss / n > 1e-3 and any(float(p.grad.abs().max()) > 0 for p in iv.trainable())


@pytest.mark.parametrize("objective", ["ce", "kl"])
def test_chunked_loss_matches_unchunked(setup, objective, monkeypatch):
    import noiseforgetting.lsp.train as T
    model, _, _ = setup
    ds = toy_ds(6)
    out = []
    for chunk in (10**6, 3):
        monkeypatch.setattr(T, "LOSS_CHUNK", chunk)
        iv = make_iv(model, frac=0.5)
        with iv.applied(model):
            iv.begin_step(1)
            loss, _ = accumulate_step(model, iv, ds, list(range(6)), 6, collate(0), "cpu", objective)
            iv.end_step()
            out.append((loss, [p.grad.detach().clone() for p in iv.trainable()]))
    (l0, g0), (l1, g1) = out
    assert abs(l0 - l1) <= 1e-5 * abs(l0)
    for a, b in zip(g0, g1):
        assert float((a - b).abs().max() / a.abs().max()) < 1e-4


@pytest.mark.parametrize("bases_device", [None, "cpu"])
@pytest.mark.parametrize("lam_ort", [0.0, 0.05])
def test_lsp_step_gradient_matches_direct_autograd(setup, lam_ort, bases_device):
    """The step protocol (graph-free basis for the micro-batches, QR recomputed per unit at
    end_step) gives the gradient of plain autograd through QR in a single forward."""
    model, _, _ = setup
    ds = toy_ds(4)
    idx = [0, 1, 2, 3]
    batch = collate(0)([ds[i] for i in idx])
    iv = make_iv(model, frac=0.5, lam_ort=lam_ort)
    iv.bases_device = bases_device
    params = iv.trainable()
    with iv.applied(model):
        iv.begin_step(1)
        accumulate_step(model, iv, ds, idx, 2, collate(0), "cpu", "kl")
        iv.end_step()
        g_step = [p.grad.detach().clone() for p in params]
        for p in params:
            p.grad = None
        iv.bank.refresh(iv.compute_dtype)
        loss, n = objective_loss(model, iv, batch, "kl")
        (loss / n).backward()
        if iv.lam_ort > 0:
            (iv.lam_ort * iv.bank.ortho_penalty()).backward()
    for a, p in zip(g_step, params):
        assert float((a - p.grad).abs().max() / p.grad.abs().max()) < 1e-4


def test_train_lowers_validation_kl_and_leaves_backbone(tmp_path):
    model = tiny_qwen()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ds, val = toy_ds(8, seed=1), toy_ds(4, seed=2)
    iv = make_iv(model, frac=0.4, lam_ort=0.05)
    plan = batch_plan(len(ds), 4, 4, seed=0)
    summary = train(model, iv, ds, plan, torch.utils.data.DataLoader(val, batch_size=2, collate_fn=collate(0)),
                    collate_fn=collate(0), micro_batch=2, optim={**OPT, "lr": 3e-3, "clip": 1.0}, eval_every=2,
                    steps_per_epoch=2, out_dir=tmp_path, objective="kl", meta={}, save_last=False, log=lambda *a: None)
    assert summary["backbone_unchanged"] and summary["best_val_loss"] < summary["initial_val_loss"]
    assert (tmp_path / "best.pt").exists() and (tmp_path / "train_log.jsonl").exists()
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n
    for p in iv.bank.projs.values():          # every basis stays orthonormal
        U = p.basis().detach()
        assert torch.allclose(U.T @ U, torch.eye(U.shape[1]), atol=1e-5)


# ---------------------------------------------------------------------------- data

def test_pool_dataset_masks_prompt_and_keeps_terminator():
    row = {"prompt_ids": [1, 2, 3], "completion_ids": [7, 8, 151645], "completion_id": "x", "source_row_index": 0}
    ds = PoolDataset([row], max_len=6)
    ids, labels = ds[0]
    assert ids == [1, 2, 3, 7, 8, 151645] and labels == [-100, -100, -100, 7, 8, 151645]
    assert ds.n_response_tokens([0]) == 3
    with pytest.raises(ValueError):
        PoolDataset([row], max_len=5)


def test_draw_rows_is_seeded_and_keeps_validation_questions_out_of_training():
    rows = toy_rows(40)                          # 20 questions x 2 completions
    rows.append({**rows[0], "completion_id": "long", "completion_ids": list(range(6, 70))})
    a, rec = draw_rows(rows, n_val=5, n_train=20, n_prep=8, max_len=16, seed=3)
    b, _ = draw_rows(list(reversed(rows)), n_val=5, n_train=20, n_prep=8, max_len=16, seed=3)
    c, _ = draw_rows(rows, n_val=5, n_train=20, n_prep=8, max_len=16, seed=4)
    ids = lambda part: [r["completion_id"] for r in part]
    assert ids(a["val"]) == ids(b["val"]) and ids(a["train"]) == ids(b["train"])     # order-independent
    assert ids(a["train"]) != ids(c["train"])
    assert {r["source_row_index"] for r in a["val"]}.isdisjoint({r["source_row_index"] for r in a["train"]})
    assert len({r["source_row_index"] for r in a["val"]}) == 5 and len(a["train"]) == 20
    assert ids(a["prep"]) == ids(a["train"])[:8]
    assert rec["dropped_overlength"] == 1 and "long" not in ids(a["train"]) + ids(a["val"])
    small, rec = draw_rows(rows, n_val=5, n_train=1000, n_prep=8, max_len=16, seed=3)
    assert rec["n_train"] == len(small["train"]) == 30                                # all remaining rows


def _write_pool(path, rows):
    import hashlib
    import json
    path.mkdir(parents=True)
    (path / "accepted.json").write_text(json.dumps(rows))
    digest = hashlib.sha256((path / "accepted.json").read_bytes()).hexdigest()
    (path / "complete.json").write_text(json.dumps({"files": {"accepted.json": digest}}))


def test_draw_with_extra_pools_mixes_exact_shares(tmp_path):
    from noiseforgetting import lsp_run

    main = toy_rows(200, seed=1)                                   # 100 questions x 2
    extra = [{**r, "source_row_index": 1_000_000 + r["source_row_index"], "completion_id": "x" + r["completion_id"]}
             for r in toy_rows(80, seed=2)]                        # 40 questions x 2, offset like reference pools
    _write_pool(tmp_path / "main", main)
    _write_pool(tmp_path / "safety", extra)
    spec = {"seed": 1, "pool_dir": str(tmp_path / "main"),
            "data": {"max_length": 16, "n_val": 20, "n_train": 100, "n_prep": 40}}
    plain_root, mixed_root = tmp_path / "plain", tmp_path / "mixed"
    plain_root.mkdir(), mixed_root.mkdir()
    plain, rec = lsp_run.draw(spec, plain_root)
    assert "extra_pools" not in rec and "mixed" not in rec          # unchanged record without extra pools
    mixed_spec = {**spec, "extra_pools": [{"pool_dir": str(tmp_path / "safety"), "share": 0.1}]}
    rows, rec = lsp_run.draw(mixed_spec, mixed_root)
    is_extra = lambda r: r["source_row_index"] >= 1_000_000
    assert [len(rows[k]) for k in ("val", "train", "prep")] == [20, 100, 40]
    assert [sum(map(is_extra, rows[k])) for k in ("val", "train", "prep")] == [2, 10, 4]
    val_q = {r["source_row_index"] for r in rows["val"]}
    assert val_q.isdisjoint({r["source_row_index"] for r in rows["train"]})
    assert {r["completion_id"] for r in rows["prep"]} <= {r["completion_id"] for r in rows["train"]}
    again, _ = lsp_run.draw(mixed_spec, mixed_root)                # data.json re-check passes, same draw
    assert [r["completion_id"] for r in again["train"]] == [r["completion_id"] for r in rows["train"]]
    assert rec["extra_pools"][0]["share"] == 0.1 and rec["mixed"]["n_train"] == 100
    full = {**spec, "split_dir": "s", "prep": {}}
    assert lsp_run.identity(full) == {k: full[k] for k in lsp_run.PREP_KEYS}      # old preparations still match
    assert lsp_run.identity({**full, "extra_pools": mixed_spec["extra_pools"]})["extra_pools"][0]["share"] == 0.1
