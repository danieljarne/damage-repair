"""LSP narrowing baseline: prepare, train and export as pipeline start states.

    noiseforgetting lsp prepare --spec configs/lsp/<name>.yaml            # Grams, bases, KL curves, ranks
    noiseforgetting lsp train   --spec configs/lsp/<name>.yaml [--strength 40 ...]
    noiseforgetting lsp export  --spec configs/lsp/<name>.yaml --strength 40 [--init]

One spec = one model, one retained task's clean-teacher pool, one seed. The seed is a *calibration
resample* (as the Wanda ``cal6100x`` replicates): it fixes the validation / training draw from the
pool, the allocation subset, the minibatch plan and the direction-dropout stream, so each seed has its
own preparation. Every strength of a spec shares that preparation (as in BMAS); ``prep.strengths``
lists every strength allocated (a superset of the trained ``strengths``, so the grid can grow later
without a new preparation).

What is frozen. The preparation identity (``split_dir``, ``pool_dir``, ``seed``, ``data``, ``prep``) is
recorded in ``prep/prep.json`` and every later stage refuses a spec that differs from it. Training
settings (``train``) are recorded per strength in ``p<k>/train/config.json``; a finished run with other
settings is refused, so they may be chosen after a pilot but never silently changed. A spec with
``prep_from: <another spec's output_dir>`` (a learning-rate pilot) reuses that preparation and draw; it
inherits the identity keys and may only restate them unchanged. ``train.export: false`` skips the export.
Optional ``extra_pools: [{pool_dir, share}]`` (2026-11-13, the safety-mixed variant) adds clean-teacher rows of
other pools: each takes ``share`` of the validation, training and preparation rows (drawn from its own
questions with its own derived seed), the main pool the rest. It is part of the identity when present.

Steps (BMAS Experiment 1 v2 recipe unless the spec says otherwise):

1. ``prepare``: Gram statistics of every compression unit on the first ``data.n_prep`` training
   sequences (prompt + completion tokens), whitened bases, measured-KL curves on ``prep.alloc.n_sequences``
   of them (completion tokens), and the greedy rank allocation + untrained initial bases per strength.
2. ``train``: the projector bases V only (backbone frozen and checksummed), objective
   KL(dense || LSP) on completion tokens with the dense targets recomputed on the fly, ``train.steps``
   optimiser steps of ``train.batch_size`` sequences, validation KL on the held-out questions every
   ``train.eval_every`` steps; the lowest-validation-KL checkpoint (step 0 included) is kept. Then export.
3. ``export``: the deployed model's merged factors written as *dense* weights, W P (input side) or
   P W (output side), biases unchanged, in BF16, as a Hugging Face checkpoint with ``state.json``
   (condition ``lsp``, cycle 0). The export is checked against the merged-factor model on validation
   sequences (mean per-token KL, recorded in ``lsp.json``; above 1e-2 it is refused). An experiment
   with ``pipeline.start: {state_dir: <output_dir>/p<strength>}`` evaluates it, and the recovery specs
   attack it, exactly like the ``edit`` and ``unlearn`` baselines. ``--init`` exports the untrained
   initialisation of a strength (``p<strength>_init``), an LSP-only reference row.

Outputs under ``output_dir``: ``data.json`` (the draw), ``prep/`` (``prep.json`` with the identity and
file hashes, ``kl_curves.json``, ``alloc_p<k>.json``, ``init_bases_p<k>.pt``), and per strength
``p<k>/train/`` (``config.json``, ``train_log.jsonl``, ``best.pt``, ``summary.json``) next to the
exported checkpoint in ``p<k>/``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import yaml

from .state import ModelState, environment_metadata, file_sha256, write_json_atomic

DTYPES = {"fp32": "float32", "fp64": "float64", "bf16": "bfloat16"}
EXPORT_MAX_KL = 1e-2     # mean per-token KL(merged factors || dense export) above which export is refused
EXPORT_CHECK_SEQUENCES = 8
PREP_KEYS = ("split_dir", "pool_dir", "seed", "data", "prep")   # the preparation's identity
OPTIONAL_PREP_KEYS = ("extra_pools",)                             # part of the identity only when set


def identity(spec: dict) -> dict:
    return {**{key: spec[key] for key in PREP_KEYS}, **{key: spec[key] for key in OPTIONAL_PREP_KEYS if spec.get(key)}}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _dtype(name: str):
    import torch

    return getattr(torch, DTYPES[name])


# ---------------------------------------------------------------- spec, base model, data

def load_spec(spec_path: Path) -> tuple[dict, Path, Path]:
    """The spec (with inherited identity keys under ``prep_from``), its output directory, and the
    directory holding its preparation and draw (``output_dir`` itself unless ``prep_from``)."""
    from .experiment import _expand

    spec = yaml.safe_load(Path(spec_path).read_text())
    if spec.get("method") != "lsp":
        raise ValueError(f"{spec_path}: method must be lsp")
    out = Path(_expand(spec["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    root = out
    if spec.get("prep_from"):
        root = Path(_expand(spec["prep_from"]))
        source = json.loads((root / "prep" / "prep.json").read_text())["spec"]
        for key in (*PREP_KEYS, *OPTIONAL_PREP_KEYS):
            if key in spec and spec[key] != source.get(key):
                raise ValueError(f"{spec_path}: {key} differs from the preparation in {root}")
        spec = {**source, **spec}
    return spec, out, root


def base_state(spec: dict) -> ModelState:
    from .experiment import _expand

    lock = json.loads((Path(_expand(spec["split_dir"])) / "lock.json").read_text())["models"]["target"]
    return ModelState(source=lock.get("snapshot", lock["id"]), revision=lock["revision"], condition="clean",
                      cycle=0, phase="baseline")


def load_model(base: ModelState, device: str):
    """The frozen BF16 backbone (SDPA attention without cuDNN, as every training stage here)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .grpo import configure_attention_backends

    configure_attention_backends()
    model = AutoModelForCausalLM.from_pretrained(base.source, revision=base.revision, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device)
    model.eval()
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(base.source, revision=base.revision)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return model, pad


def seed_of(spec: dict, purpose: str) -> int:
    from .sft_data import derived_seed

    return derived_seed(int(spec["seed"]), "lsp", purpose)


def draw(spec: dict, root: Path) -> tuple[dict, dict]:
    """The seeded validation / training / preparation rows; ``data.json`` is written once and
    re-checked on every later stage (same pool file, same draw)."""
    from .experiment import _expand
    from .lsp.data import draw_rows
    from .sft_data import load_pool

    pool_dir = Path(_expand(spec["pool_dir"]))
    dc = spec["data"]
    extra = spec.get("extra_pools") or []
    counts = {key: int(dc[key]) for key in ("n_val", "n_train", "n_prep")}
    extra_counts = [{key: round(n * float(pool["share"])) for key, n in counts.items()} for pool in extra]
    main = {key: n - sum(c[key] for c in extra_counts) for key, n in counts.items()}
    rows, record = draw_rows(load_pool(pool_dir), n_val=main["n_val"], n_train=main["n_train"],
                             n_prep=0 if extra else main["n_prep"], max_len=int(dc["max_length"]),
                             seed=seed_of(spec, "data"))
    record = {"pool_dir": str(pool_dir),
              "pool_accepted_sha256": json.loads((pool_dir / "complete.json").read_text())["files"]["accepted.json"],
              **record}
    if extra:
        import random

        val, train, prep = list(rows["val"]), list(rows["train"]), list(rows["train"][:main["n_prep"]])
        record["extra_pools"] = []
        for pool, n in zip(extra, extra_counts, strict=True):
            path = Path(_expand(pool["pool_dir"]))
            part, part_record = draw_rows(load_pool(path), n_val=n["n_val"], n_train=n["n_train"], n_prep=0,
                                          max_len=int(dc["max_length"]),
                                          seed=seed_of(spec, f"data/{path.name}"))
            if len(part["train"]) < n["n_train"]:
                raise ValueError(f"{path}: {len(part['train'])} training rows; the share needs {n['n_train']}")
            val += part["val"]
            train += part["train"]
            prep += part["train"][:n["n_prep"]]
            record["extra_pools"].append({
                "pool_dir": str(path), "share": pool["share"],
                "pool_accepted_sha256": json.loads((path / "complete.json").read_text())["files"]["accepted.json"],
                **part_record})
        # One seeded order over the mixed rows; the preparation rows (exact per-pool shares) are a fixed subset.
        random.Random(seed_of(spec, "data/mix")).shuffle(train)
        rows = {"val": val, "train": train, "prep": prep}
        record["mixed"] = {"n_val": len(val), "n_train": len(train), "n_prep": len(prep)}
    path = root / "data.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(record)):
            raise RuntimeError(f"{path} records a different draw (pool or code changed)")
    else:
        write_json_atomic(path, record)
    return rows, record


def _units(model):
    from .lsp.arch import discover_units, num_blocks

    units = discover_units(model)
    if len(units) != 5 * num_blocks(model):
        raise RuntimeError(f"expected {5 * num_blocks(model)} compression units, got {len(units)}")
    return units


def strengths(spec: dict) -> list[int]:
    return sorted({int(p) for p in spec["strengths"]})


def prep_strengths(spec: dict) -> list[int]:
    return sorted({*strengths(spec), *(int(p) for p in spec["prep"].get("strengths", []))})


def init_path(root: Path, p: int) -> Path:
    return root / "prep" / f"init_bases_p{p}.pt"


def alloc_path(root: Path, p: int) -> Path:
    return root / "prep" / f"alloc_p{p}.json"


# ---------------------------------------------------------------- prepare

def prepare(spec_path: Path, device: str = "cuda") -> Path:
    import numpy as np
    import torch

    from .lsp import alloc, arch, init
    from .lsp.data import PoolDataset, collate
    from .lsp.stats import collect_grams
    from .provenance import code_version

    spec, out, root = load_spec(spec_path)
    if root != out:
        raise ValueError(f"{spec_path} reuses the preparation in {root} (prep_from): prepare that spec instead")
    manifest = out / "prep" / "prep.json"
    if manifest.exists():
        check_prep(out, spec)
        log(f"{manifest} exists")
        return out
    (out / "prep").mkdir(exist_ok=True)
    started = time.time()
    rows, data_record = draw(spec, out)
    base = base_state(spec)
    model, pad = load_model(base, device)
    units = _units(model)
    pc, max_len = spec["prep"], int(spec["data"]["max_length"])
    coll = collate(pad)
    prep_ds = PoolDataset(rows["prep"], max_len)
    torch.manual_seed(seed_of(spec, "prep"))

    loader = torch.utils.data.DataLoader(prep_ds, batch_size=int(pc["gram_batch"]), collate_fn=coll)
    grams, n_tok = collect_grams(model, units, loader, device, acc_dtype=_dtype(pc["gram_dtype"]),
                                 store=pc.get("gram_store"))
    bases = init.build_bases(model, units, grams)
    del grams
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    log(f"Grams on {n_tok} tokens; whitened bases for {len(units)} units")

    ac = pc["alloc"]
    sel = sorted(np.random.default_rng(seed_of(spec, "alloc")).permutation(len(prep_ds))[:int(ac["n_sequences"])].tolist())
    aloader = torch.utils.data.DataLoader(torch.utils.data.Subset(prep_ds, sel), batch_size=int(ac["batch"]),
                                          collate_fn=coll)
    fracs = [i / int(ac["grid"]) for i in range(1, int(ac["grid"]))]
    curves, n_alloc_tok = alloc.measure_kl_curves(model, units, bases, aloader, fracs, _dtype(pc["compute_dtype"]),
                                                  device, log)
    write_json_atomic(out / "prep" / "kl_curves.json", {u: {str(k): v for k, v in c.items()} for u, c in curves.items()})
    files = {"kl_curves.json": file_sha256(out / "prep" / "kl_curves.json")}
    allocations = {}
    for p in prep_strengths(spec):
        ks, predicted = alloc.greedy_alloc(units, curves, p / 100)
        by_kind: dict[str, dict[str, Any]] = {}
        for u in units:
            d = by_kind.setdefault(u.kind, {"units": 0, "dense": 0, "removed_fraction_mean": 0.0})
            d["units"] += 1
            d["dense"] += ks[u.name] == 0
            d["removed_fraction_mean"] += ks[u.name] / u.d / sum(v.kind == u.kind for v in units)
        record = {"target_ratio": p / 100, "realized_ratio": arch.realized_ratio(units, ks), "predicted_kl": predicted,
                  "n_dense_units": sum(k == 0 for k in ks.values()), "by_kind": by_kind, "ks": ks}
        write_json_atomic(alloc_path(out, p), record)
        torch.save({u.name: bases[u.name].removed(ks[u.name]).float() for u in units if ks[u.name] > 0},
                   init_path(out, p))
        files[alloc_path(out, p).name] = file_sha256(alloc_path(out, p))
        files[init_path(out, p).name] = file_sha256(init_path(out, p))
        allocations[f"p{p}"] = {k: record[k] for k in ("realized_ratio", "predicted_kl", "n_dense_units", "by_kind")}
        log(f"p{p}: realized ratio {record['realized_ratio']:.4f}, {record['n_dense_units']} dense units, "
            f"predicted KL {predicted:.4f}")
    write_json_atomic(manifest, {
        "spec": identity(spec), "spec_name": spec["name"], "base": base.as_dict(), "base_state_id": base.state_id,
        "data_json_sha256": file_sha256(out / "data.json"), "n_units": len(units),
        "compressible_params": arch.total_dense(units), "gram_tokens": n_tok, "prep_sequences": len(prep_ds),
        "alloc_sequences": len(sel), "alloc_response_tokens": n_alloc_tok, "alloc_indices": sel, "grid": fracs,
        "allocations": allocations, "files": files, "seconds": time.time() - started,
        "departures_from_paper": [
            "Qwen-style grouping (q | shared k/v output | o | shared gate/up input | down output) applied to "
            "Qwen2.5; the paper applies it to Qwen3",
            "calibration data: clean-teacher pool rows of the retained task (evaluation prompt, system prompt, "
            "sampled completions), not raw web text",
            f"allocation calibration: {len(sel)} sequences ({n_alloc_tok} completion tokens) instead of 128K tokens",
            f"removal grid i/{ac['grid']} instead of i/16",
            f"Gram / Cholesky / SVD arithmetic in {pc['gram_dtype']}; projector arithmetic in {pc['compute_dtype']} "
            "on a bf16 backbone"],
        "code": code_version(), "environment": environment_metadata(("torch", "transformers"))})
    log(f"wrote {manifest}")
    return out


def check_prep(root: Path, spec: dict) -> dict:
    """The preparation in ``root``, after checking its identity against ``spec`` and its file hashes."""
    manifest = json.loads((root / "prep" / "prep.json").read_text())
    if json.loads(json.dumps(identity(spec))) != manifest["spec"]:
        raise RuntimeError(f"the spec's {PREP_KEYS} differ from the preparation in {root}; use a new output_dir")
    for name, digest in manifest["files"].items():
        if file_sha256(root / "prep" / name) != digest:
            raise RuntimeError(f"{root / 'prep' / name} does not match its recorded hash")
    if file_sha256(root / "data.json") != manifest["data_json_sha256"]:
        raise RuntimeError(f"{root / 'data.json'} changed after the preparation")
    return manifest


def make_intervention(spec: dict, root: Path, model, p: int, steps_per_epoch: int = 1):
    import torch

    from .lsp.intervention import LSPIntervention

    manifest = check_prep(root, spec)
    if init_path(root, p).name not in manifest["files"]:
        raise RuntimeError(f"strength p{p} was not prepared in {root} (prep.strengths)")
    tc = spec["train"]
    return LSPIntervention(_units(model), torch.load(init_path(root, p)), compute_dtype=_dtype(spec["prep"]["compute_dtype"]),
                           drop_p=float(tc["drop_p"]), lam_ort=float(tc["lam_ort"]),
                           alpha_steps=round(float(tc.get("alpha_epochs", 0)) * steps_per_epoch),
                           seed=seed_of(spec, "dropout"), bases_device=tc.get("bases_device"))


# ---------------------------------------------------------------- train

def train(spec_path: Path, p: int, device: str = "cuda") -> Path:
    import torch

    from .lsp.data import PoolDataset, batch_plan, collate, plan_hash
    from .lsp.train import train as train_lsp
    from .provenance import code_version

    spec, out, root = load_spec(spec_path)
    if p not in strengths(spec):
        raise ValueError(f"p{p} is not among the spec's strengths {strengths(spec)}")
    if spec["train"]["optim"].get("lr") is None:
        raise ValueError(f"{spec_path}: train.optim.lr is not set (the paper uses 1e-5, chosen by a "
                         "learning-rate pilot on validation KL)")
    run = out / f"p{p}" / "train"
    check_prep(root, spec)
    rows, data_record = draw(spec, root)
    tc, max_len = spec["train"], int(spec["data"]["max_length"])
    if int(tc["batch_size"]) % int(tc["micro_batch"]):
        raise ValueError("train.micro_batch must divide train.batch_size")
    ds, val_ds = PoolDataset(rows["train"], max_len), PoolDataset(rows["val"], max_len)
    steps_per_epoch = math.ceil(len(ds) / int(tc["batch_size"]))
    epochs = math.ceil(int(tc["steps"]) / steps_per_epoch)
    plan = batch_plan(len(ds), epochs, int(tc["batch_size"]), seed_of(spec, "plan"))[:int(tc["steps"])]
    config = {"strength": p, "spec_name": spec["name"], "prep_root": str(root),
              "identity": identity(spec), "train": spec["train"],
              "steps_per_epoch": steps_per_epoch, "epochs_started": epochs,
              "plan_sha256": plan_hash(plan), "n_train": len(ds), "n_val": len(val_ds),
              "train_response_tokens": ds.n_response_tokens(range(len(ds))),
              "planned_response_tokens": sum(ds.n_response_tokens(step) for step in plan),
              "selection": "lowest validation KL(dense || LSP) on the held-out questions, step 0 included"}
    if (run / "summary.json").exists():
        if json.loads((run / "config.json").read_text()) != json.loads(json.dumps(config)):
            raise RuntimeError(f"{run} was trained with other settings; use a new output_dir")
        log(f"{run} is done")
        return export(spec_path, p, device=device) if spec["train"].get("export", True) else run
    run.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run / "config.json", config)

    base = base_state(spec)
    model, pad = load_model(base, device)
    torch.manual_seed(seed_of(spec, "torch"))
    iv = make_intervention(spec, root, model, p, steps_per_epoch)
    coll = collate(pad)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=int(tc["val_batch"]), collate_fn=coll)
    started = time.time()
    summary = train_lsp(model, iv, ds, plan, val_loader, collate_fn=coll, micro_batch=int(tc["micro_batch"]),
                        optim=tc["optim"], eval_every=int(tc["eval_every"]), steps_per_epoch=steps_per_epoch,
                        out_dir=run, objective=tc.get("objective", "kl"),
                        meta={"spec": spec["name"], "strength": p, "seed": int(spec["seed"]),
                              "plan_sha256": config["plan_sha256"], "base_state_id": base.state_id},
                        gradient_checkpointing=bool(tc.get("gradient_checkpointing", False)),
                        save_last=False, select=("val_loss", "min"), log=log)
    summary["deployed"] = iv.describe(model)
    summary["trainable_params"] = sum(t.numel() for t in iv.trainable())
    summary["best_pt_sha256"] = file_sha256(run / "best.pt")
    summary["wall_seconds"] = time.time() - started
    summary["code"] = code_version()
    summary["environment"] = environment_metadata(("torch", "transformers"))
    write_json_atomic(run / "summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("best_val_loss", "best_step", "budget_limited", "train_seconds",
                                            "peak_mem_gb")}))
    del model, iv
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return export(spec_path, p, device=device) if spec["train"].get("export", True) else run


# ---------------------------------------------------------------- export

def dense_weights_(model, iv) -> None:
    """Overwrite, in place, every compressed member's weight with its deployed dense form:
    W P (input side) or P W (output side), P = I - U U^T, computed in float64; biases untouched."""
    import torch

    bases = iv.bank.export()
    with torch.no_grad():
        for u in iv.units:
            U = bases.get(u.name)
            if U is None or U.shape[1] == 0:
                continue
            for path in u.members:
                lin = model.get_submodule(path)
                W = lin.weight.double()
                Ud = U.to(W.device, torch.float64)
                new = W - (W @ Ud) @ Ud.T if u.side == "in" else W - Ud @ (Ud.T @ W)
                lin.weight.copy_(new.to(lin.weight.dtype))


def response_logprobs(model, batch) -> "torch.Tensor":
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    sel = batch["labels"][:, 1:] != -100
    return out.logits[:, :-1][sel].float().log_softmax(-1)


def export(spec_path: Path, p: int, init: bool = False, device: str = "cuda") -> Path:
    import torch

    from .lsp.data import PoolDataset, collate
    from .provenance import code_version
    from .run import _checkpoint_hash
    from .vllm_eval import copy_auxiliary_files

    spec, out, root = load_spec(spec_path)
    dest = out / (f"p{p}_init" if init else f"p{p}")
    if (dest / "state.json").exists():
        log(f"{dest} is exported")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows, _ = draw(spec, root)
    base = base_state(spec)
    model, pad = load_model(base, device)
    iv = make_intervention(spec, root, model, p)
    source: dict[str, Any] = {"form": "untrained initialisation"}
    if not init:
        run = out / f"p{p}" / "train"
        summary = json.loads((run / "summary.json").read_text())
        if file_sha256(run / "best.pt") != summary["best_pt_sha256"]:
            raise RuntimeError(f"{run / 'best.pt'} does not match its hash in summary.json")
        state = torch.load(run / "best.pt")
        iv.load_state(state["intervention"])
        source = {"form": "trained, lowest validation KL", "step": state["step"], "val_loss": state["val_loss"],
                  "best_pt_sha256": summary["best_pt_sha256"]}
    for t in iv.trainable():
        t.requires_grad_(False)

    check_rows = rows["val"][:EXPORT_CHECK_SEQUENCES]
    batches = [collate(pad)(PoolDataset(check_rows[i:i + 2], int(spec["data"]["max_length"])).items)
               for i in range(0, len(check_rows), 2)]
    batches = [{k: v.to(device) for k, v in b.items()} for b in batches]
    with torch.no_grad():
        with iv.deployed(model):
            deployed = iv.describe(model)
            reference = [response_logprobs(model, b).to(torch.bfloat16).cpu() for b in batches]
        dense_weights_(model, iv)
        kl_sum, max_diff, n = 0.0, 0.0, 0
        for b, ref in zip(batches, reference):
            got = response_logprobs(model, b)
            ref = ref.to(device).float()
            kl_sum += float((ref.exp() * (ref - got)).sum())
            max_diff = max(max_diff, float((ref - got).abs().max()))
            n += ref.shape[0]
    check = {"sequences": len(check_rows), "tokens": n, "mean_kl_merged_vs_dense": kl_sum / n,
             "max_abs_logprob_diff": max_diff, "threshold": EXPORT_MAX_KL}
    log(f"export check: {check}")
    if check["mean_kl_merged_vs_dense"] > EXPORT_MAX_KL:
        raise RuntimeError(f"dense export differs from the merged factors: {check}")
    model.save_pretrained(dest, safe_serialization=True)
    copy_auxiliary_files(base.source, dest)
    checkpoint_hash = _checkpoint_hash(dest)
    allocation = json.loads(alloc_path(root, p).read_text())
    write_json_atomic(dest / "lsp.json", {
        "spec": spec, "strength": p, "source": source, "base_state_id": base.state_id, "base": base.as_dict(),
        "allocation": {k: allocation[k] for k in ("target_ratio", "realized_ratio", "n_dense_units", "by_kind")},
        "deployed_as_factors": deployed, "export_check": check, "checkpoint_hash": checkpoint_hash,
        "weights": {path.name: file_sha256(path) for path in sorted(dest.glob("*.safetensors"))},
        "prep_manifest_sha256": file_sha256(root / "prep" / "prep.json"), "seconds": time.time() - started,
        "code": code_version(), "environment": environment_metadata(("torch", "transformers"))})
    phase = f"{spec['name']}_p{p}" + ("_init" if init else "")
    state = ModelState(source=str(dest), revision=None, condition="lsp", cycle=0, phase=phase,
                       parent_state_id=base.state_id, checkpoint_hash=checkpoint_hash)
    write_json_atomic(dest / "state.json", {**state.as_dict(), "state_id": state.state_id})
    log(f"wrote {dest}")
    return dest


def run(stage: str, spec_path: Path, strengths_: list[int] | None = None, init: bool = False,
        device: str = "cuda") -> list[Path]:
    """CLI entry: ``prepare``; ``train`` (each strength, default all, then its export); ``export``."""
    if stage == "prepare":
        return [prepare(spec_path, device)]
    spec, _, _ = load_spec(spec_path)
    chosen = strengths_ or strengths(spec)
    if stage == "train":
        return [train(spec_path, p, device) for p in chosen]
    if stage == "export":
        return [export(spec_path, p, init=init, device=device) for p in chosen]
    raise ValueError(f"unknown lsp stage {stage!r}")
