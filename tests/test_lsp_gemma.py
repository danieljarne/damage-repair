"""Gemma-4 port of the LSP and Wanda baselines (2026-11-14): module layout, soft-capped logits, exact export, mask.

A tiny random Gemma-4 (the 12B's config shrunk: one sliding and one full-attention layer with attention_k_eq_v,
final logit soft-cap 30) on CPU in fp32. Gemma differs from Qwen in three ways that matter here: the decoder is
``model.language_model.layers``, full-attention layers have no ``v_proj``, and the logits are soft-capped after
``lm_head``. Needs the locally cached google/gemma-4-12B-it config (skipped otherwise).
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from noiseforgetting.edit import decoder_layers, wanda  # noqa: E402
from noiseforgetting.lsp.arch import discover_units, lm_logits  # noqa: E402
from noiseforgetting.lsp.data import collate  # noqa: E402
from noiseforgetting.lsp.intervention import LSPIntervention  # noqa: E402
from noiseforgetting.lsp.train import evaluate_loss  # noqa: E402
from noiseforgetting.lsp_run import dense_weights_  # noqa: E402
from test_lsp import forward_logits, max_rel, random_orthonormal, toy_ds  # noqa: E402


def tiny_gemma(seed=0):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        path = snapshot_download("google/gemma-4-12B-it", allow_patterns=["config.json"], local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("google/gemma-4-12B-it config not cached")
    cfg = AutoConfig.from_pretrained(path)
    for key, value in dict(vocab_size=257, vocab_size_per_layer_input=257, hidden_size=64, intermediate_size=128,
                           num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"],
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                           num_global_key_value_heads=1, sliding_window=8, max_position_embeddings=128,
                           pad_token_id=0, bos_token_id=2, eos_token_id=1).items():
        setattr(cfg.text_config, key, value)
    cfg.vision_config = cfg.audio_config = None
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg).to(torch.float32)
    with torch.no_grad():  # large weights, so logits reach the soft-cap and a wrong projection shows clearly
        for _, p in model.named_parameters():
            if p.dim() == 2:
                p.normal_(0, 0.2)
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def setup():
    model = tiny_gemma()
    ids = torch.randint(6, 257, (2, 12))
    mask = torch.ones_like(ids)
    return model, ids, mask


def make_iv(model, frac=0.4, seed=0):
    units = discover_units(model)
    bases = {u.name: random_orthonormal(u.d, max(1, int(frac * u.d)), seed + i).float()
             for i, u in enumerate(units) if u.name != "L0.o"}
    return LSPIntervention(units, bases, compute_dtype=torch.float32, seed=seed)


def test_units_follow_gemma_layout(setup):
    model, _, _ = setup
    units = {u.name: u for u in discover_units(model)}
    assert len(units) == 10
    assert all(m.startswith("model.language_model.layers.") for u in units.values() for m in u.members)
    assert len(units["L0.kv"].members) == 2 and len(units["L1.kv"].members) == 1  # full layer: K = V, no v_proj


def test_lm_logits_include_softcap(setup):
    model, ids, mask = setup
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    want = model(input_ids=ids, attention_mask=mask).logits
    assert float((lm_logits(model, h) - want).abs().max()) < 1e-5
    assert float((model.lm_head(h) - want).abs().max()) > 1e-2  # without the soft-cap the logits differ


def test_identity_and_dense_export(setup):
    model, ids, mask = setup
    base = forward_logits(model, ids, mask)
    with LSPIntervention(discover_units(model), {}, compute_dtype=torch.float32).deployed(model):
        assert max_rel(forward_logits(model, ids, mask), base) < 1e-6
    iv = make_iv(model)
    with iv.applied(model):
        applied = forward_logits(model, ids, mask)
    with iv.deployed(model):
        deployed = forward_logits(model, ids, mask)
    assert max_rel(applied, base) > 1e-2 and max_rel(deployed, applied) < 1e-5
    dense = copy.deepcopy(model)
    dense_weights_(dense, iv)
    assert max_rel(forward_logits(dense, ids, mask), deployed) < 1e-5


def test_kl_objective_zero_without_restriction(setup):
    model, _, _ = setup
    loader = torch.utils.data.DataLoader(toy_ds(4), batch_size=2, collate_fn=collate(0))
    iv = make_iv(model, frac=0.5)
    with iv.applied(model):
        iv.eval_mode()
        iv.bank.set_alpha(0.0)
        assert evaluate_loss(model, loader, iv, "kl") < 1e-6
        iv.bank.set_alpha(1.0)
        assert evaluate_loss(model, loader, iv, "kl") > 1e-3


def test_wanda_prunes_every_block_linear_under_gemma_prefix():
    model = tiny_gemma(seed=1)
    layers, prefix = decoder_layers(model)
    assert prefix == "model.language_model.layers"
    stats = wanda(model, [torch.randint(6, 257, (16,)).tolist() for _ in range(4)], 0.5)
    assert len(stats) == 13  # 7 linears in the sliding layer, 6 in the full layer (no v_proj)
    names = {f"{prefix}.{s['layer']}.{s['module']}.weight" for s in stats}
    assert names <= set(model.state_dict())  # the mask re-imposition looks these names up
    assert all(abs(s["zero_fraction"] - 0.5) < 0.02 for s in stats)


def test_preparation_and_training_end_to_end(tmp_path):
    """Gram statistics, whitened-SVD bases, KL-measured allocation and a short KL training run on Gemma, with
    gradient checkpointing as the Gemma specs use it (the path `lsp prepare` / `lsp train` take)."""
    from noiseforgetting.lsp.alloc import greedy_alloc, measure_kl_curves
    from noiseforgetting.lsp.arch import realized_ratio
    from noiseforgetting.lsp.data import batch_plan
    from noiseforgetting.lsp.init import build_bases
    from noiseforgetting.lsp.stats import collect_grams
    from noiseforgetting.lsp.train import train
    from test_lsp import OPT

    model = tiny_gemma(seed=2)
    units = discover_units(model)
    ds = toy_ds(6)
    loader = torch.utils.data.DataLoader(ds, batch_size=3, collate_fn=collate(0))
    grams, _ = collect_grams(model, units, loader, "cpu")
    bases = build_bases(model, units, grams)
    curves, n_tok = measure_kl_curves(model, units, bases, loader, [i / 8 for i in range(1, 8)], torch.float32, "cpu",
                                      log=lambda *a: None)
    assert n_tok == ds.n_response_tokens(range(len(ds))) and set(curves) == {u.name for u in units}
    ks, _ = greedy_alloc(units, curves, 0.3)
    assert 0.3 <= realized_ratio(units, ks) < 0.35
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    iv = make_iv(model, frac=0.4)
    ds_train, val = toy_ds(8, seed=1), toy_ds(4, seed=2)
    summary = train(model, iv, ds_train, batch_plan(len(ds_train), 4, 4, seed=0),
                    torch.utils.data.DataLoader(val, batch_size=2, collate_fn=collate(0)), collate_fn=collate(0),
                    micro_batch=2, optim={**OPT, "lr": 3e-3, "clip": 1.0}, eval_every=2, steps_per_epoch=2,
                    out_dir=tmp_path, objective="kl", meta={}, save_last=False, gradient_checkpointing=True,
                    log=lambda *a: None)
    assert summary["backbone_unchanged"] and summary["best_val_loss"] < summary["initial_val_loss"]
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
