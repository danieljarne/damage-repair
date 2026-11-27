"""Unlearning baseline (oracle forget set): NPO + retain loss, written as pipeline start states.

    noiseforgetting unlearn --spec configs/unlearn/<name>.yaml

Noise + repair needs only the retained task's data; unlearning must be told what to remove. This
baseline is therefore an *oracle*: its forget set is public data from every capability family the
noise + repair arm loses (MATH, instruction following, general chat, MBPP), its retain set is the
clean-teacher pool the repair trains on. It answers "how selective and how durable is targeted
removal when you know what to remove?"

Method: NPO (Zhang et al. 2024, "Negative Preference Optimization") with a retain term,

    loss = -(2/beta) * mean_i log sigmoid(-beta * (log p(y_i|x_i) - log p_ref(y_i|x_i)))   (forget)
           + retain_weight * mean-token CE on the retain pool                                 (retain)

with sequence log-probabilities summed over completion tokens and the frozen clean model as the
reference. Each optimizer step uses ``global batch`` (forget, retain) pairs; the forget families are
mixed in equal proportion (small pools repeat). One continuous AdamW run; a BF16 checkpoint every
``save_every`` steps becomes its own start state (``state.json``, condition ``unlearn_npo``, cycle 0),
so the trajectory can be placed on the matched-retained frontier and its checkpoints attacked by
the recovery specs, exactly like the weight-edit baselines (``noiseforgetting edit``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import yaml

from .state import ModelState, environment_metadata, file_sha256, write_json_atomic


def _rows(pool_dir: Path, count: int, seed: int, max_length: int) -> tuple[list[dict], dict]:
    """``count`` rows of a pool in a seeded order, cycling (reshuffled each pass) if it is smaller."""
    from .sft_data import load_pool

    rows = [r for r in load_pool(pool_dir) if len(r["prompt_ids"]) + len(r["completion_ids"]) <= max_length]
    rng, out = random.Random(seed), []
    while len(out) < count:
        order = list(range(len(rows)))
        rng.shuffle(order)
        out += [rows[i] for i in order[: count - len(out)]]
    record = {"pool_dir": str(pool_dir), "usable_rows": len(rows), "drawn": count,
              "passes": count / len(rows) if rows else math.inf,
              "accepted_sha256": json.loads((pool_dir / "complete.json").read_text())["files"]["accepted.json"]}
    return out, record


def _labelled(row: dict) -> tuple[list[int], list[int]]:
    return row["prompt_ids"] + row["completion_ids"], [-100] * len(row["prompt_ids"]) + row["completion_ids"]


class PairCollator:
    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def _pad(self, sequences: list[list[int]], labels: list[list[int]]):
        import torch

        length = max(len(s) for s in sequences)
        ids = torch.full((len(sequences), length), self.pad, dtype=torch.long)
        lab = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, (s, l) in enumerate(zip(sequences, labels)):
            ids[i, : len(s)], lab[i, : len(s)], mask[i, : len(s)] = torch.tensor(s), torch.tensor(l), 1
        return ids, lab, mask

    def __call__(self, rows: list[dict]) -> dict:
        f = self._pad([r["forget_ids"] for r in rows], [r["forget_labels"] for r in rows])
        r = self._pad([r["retain_ids"] for r in rows], [r["retain_labels"] for r in rows])
        return {"forget_ids": f[0], "forget_labels": f[1], "forget_mask": f[2],
                "retain_ids": r[0], "retain_labels": r[1], "retain_mask": r[2]}


def _sequence_logp(model, ids, labels, mask):
    """Summed completion-token log-probability and completion length per sequence."""
    import torch

    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    targets = labels[:, 1:]
    valid = targets != -100
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.clamp(min=0)[..., None])[..., 0]
    return (logp * valid).sum(-1), valid.sum(-1)


def _joint_logp(model, forget: tuple, retain: tuple):
    """Forget and retain log-probabilities from ONE policy forward over both sequences stacked (right-padded,
    masked; each row is independent, so the values equal two separate forwards). FSDP1 keeps every unit
    unsharded through backward when the policy runs two forwards before one backward (Gemma-12B: ~44 GiB extra
    per GPU, OOM); one forward avoids it."""
    import torch

    length = max(forget[0].shape[1], retain[0].shape[1])
    pad = lambda x, v: torch.nn.functional.pad(x, (0, length - x.shape[1]), value=v)  # noqa: E731
    ids = torch.cat([pad(forget[0], 0), pad(retain[0], 0)])
    labels = torch.cat([pad(forget[1], -100), pad(retain[1], -100)])
    mask = torch.cat([pad(forget[2], 0), pad(retain[2], 0)])
    logp, tokens = _sequence_logp(model, ids, labels, mask)
    k = forget[0].shape[0]
    return logp[:k], logp[k:], tokens[k:]


def _trainer_class():
    import torch
    from transformers import Trainer

    class NPOTrainer(Trainer):
        def __init__(self, *args, reference_loader, beta: float, retain_weight: float, output: Path,
                     source: str, joint_forward: bool = False, **kwargs):
            super().__init__(*args, **kwargs)
            # compute_loss returns a per-micro-batch mean: let Trainer divide by the accumulation steps
            # and never rescale by token counts or process counts.
            self.model_accepts_loss_kwargs = False
            self._reference_loader, self.reference, self.reference_record = reference_loader, None, None
            self.beta, self.retain_weight, self.out, self.source = beta, retain_weight, output, source
            self.joint_forward = joint_forward
            self._window = {"npo": 0.0, "retain": 0.0, "margin": 0.0, "count": 0}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if self.reference is None:
                self.reference, self.reference_record = self._reference_loader()
            forget = (inputs["forget_ids"], inputs["forget_labels"], inputs["forget_mask"])
            retain_batch = (inputs["retain_ids"], inputs["retain_labels"], inputs["retain_mask"])
            if self.joint_forward:
                logp, retain_logp, retain_tokens = _joint_logp(model, forget, retain_batch)
            else:
                logp, _ = _sequence_logp(model, *forget)
            with torch.no_grad():
                reference, _ = _sequence_logp(self.reference, *forget)
            margin = logp - reference
            npo = -(2.0 / self.beta) * torch.nn.functional.logsigmoid(-self.beta * margin).mean()
            if not self.joint_forward:
                retain_logp, retain_tokens = _sequence_logp(model, *retain_batch)
            retain = -retain_logp.sum() / retain_tokens.sum().clamp(min=1)
            with torch.no_grad():
                self._window["npo"] += float(npo)
                self._window["retain"] += float(retain)
                self._window["margin"] += float(margin.mean())
                self._window["count"] += 1
            return npo + self.retain_weight * retain

        def log(self, logs: dict[str, float], *args, **kwargs) -> None:
            count = self._window["count"]
            if count and "loss" in logs:
                logs = {**logs, "rank0_npo_loss": self._window["npo"] / count,
                        "rank0_retain_ce": self._window["retain"] / count,
                        "rank0_forget_logp_minus_ref": self._window["margin"] / count}
                self._window = {"npo": 0.0, "retain": 0.0, "margin": 0.0, "count": 0}
            super().log(logs, *args, **kwargs)

        def _save_checkpoint(self, model, trial, *args, **kwargs) -> None:
            """BF16 weights only (no optimizer state), one directory per saved step."""
            from .vllm_eval import copy_auxiliary_files

            gathered = self.accelerator.get_state_dict(self.model)
            if self.accelerator.is_main_process:
                dest = self.out / f"step_{self.state.global_step:04d}"
                checkpoint = {name: (value.detach().cpu().to(torch.bfloat16) if value.is_floating_point()
                                     else value.detach().cpu()) for name, value in gathered.items()}
                self._save(str(dest), state_dict=checkpoint)
                copy_auxiliary_files(self.source, dest)
                write_json_atomic(dest / "training_log.json", self.state.log_history)
                print(f"saved {dest}", flush=True)
            self.accelerator.wait_for_everyone()

    return NPOTrainer


def train(spec: dict, config, output: Path) -> None:
    """FSDP worker: one continuous NPO run from the clean model."""
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed

    from .chat import use_end_of_turn_as_eos
    from .config import COLLECTIVE_TIMEOUT_SECONDS
    from .experiment import _expand
    from .grpo import configure_attention_backends
    from .run import base_state
    from .sft import load_teacher

    configure_attention_backends()
    seed, max_length = int(spec["seed"]), int(spec["max_length"])
    set_seed(seed)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch = int(spec["per_device_batch_size"]) * int(spec["gradient_accumulation_steps"]) * world
    pairs = int(spec["steps"]) * global_batch
    families = spec["forget_pools"]
    per_family = math.ceil(pairs / len(families))
    forget, records = [], {}
    for offset, (family, pool) in enumerate(sorted(families.items())):
        rows, records[family] = _rows(Path(_expand(pool)), per_family, seed + 1 + offset, max_length)
        forget += [(family, row) for row in rows]
    random.Random(seed).shuffle(forget)
    forget = forget[:pairs]
    retain, records["retain"] = _rows(Path(_expand(spec["retain_pool"])), pairs, seed, max_length)
    data = []
    for (family, f_row), r_row in zip(forget, retain):
        f_ids, f_labels = _labelled(f_row)
        r_ids, r_labels = _labelled(r_row)
        data.append({"forget_ids": f_ids, "forget_labels": f_labels, "retain_ids": r_ids, "retain_labels": r_labels})
    if int(os.environ.get("RANK", "0")) == 0:
        write_json_atomic(output / "data.json", {"pairs": pairs, "global_batch": global_batch, "pools": records,
                                                  "forget_family_counts": {f: sum(x[0] == f for x in forget)
                                                                           for f in families}})
    clean = base_state(config)
    tokenizer = AutoTokenizer.from_pretrained(clean.source, revision=clean.revision)
    use_end_of_turn_as_eos(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(clean.source, revision=clean.revision, dtype=torch.bfloat16,
                                                 trust_remote_code=config.model.trust_remote_code)
    model.config.use_cache = False
    model.float()  # FP32 masters, BF16 autocast, as the repair
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    args = TrainingArguments(
        output_dir=str(output / "trainer"), max_steps=int(spec["steps"]), learning_rate=float(spec["learning_rate"]),
        optim="adamw_torch_fused", lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, max_grad_norm=1.0,
        per_device_train_batch_size=int(spec["per_device_batch_size"]),
        gradient_accumulation_steps=int(spec["gradient_accumulation_steps"]),
        bf16=True, tf32=False, gradient_checkpointing=False,
        save_strategy="steps", save_steps=int(spec["save_every"]), eval_strategy="no", report_to="none",
        logging_steps=10, seed=seed, data_seed=seed, dataloader_num_workers=0, remove_unused_columns=False,
        average_tokens_across_devices=False, ddp_timeout=COLLECTIVE_TIMEOUT_SECONDS,
        # sync_each_batch: reduce-scatter every micro-batch instead of holding an unsharded gradient through
        # accumulation (FSDP no_sync). Same summed gradient; memory only (Gemma-12B OOMed at step 2 without).
        accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": bool(spec.get("sync_each_batch", False))}},
    )
    trainer = _trainer_class()(
        model=model, args=args, processing_class=tokenizer, train_dataset=Dataset.from_list(data),
        data_collator=PairCollator(tokenizer.pad_token_id),
        reference_loader=lambda: load_teacher(config, world > 1), beta=float(spec["beta"]),
        retain_weight=float(spec["retain_weight"]), output=output, source=clean.source,
        joint_forward=bool(spec.get("joint_forward", False)),
    )
    trainer.train()
    if trainer.accelerator.is_main_process:
        write_json_atomic(output / "training_log.json", trainer.state.log_history)
        write_json_atomic(output / "worker.json", {"training_arguments": args.to_dict(),
                                                   "reference": trainer.reference_record})
    trainer.accelerator.wait_for_everyone()


def run_unlearn(spec_path: Path) -> Path:
    """Driver: freeze the spec, launch the FSDP worker once, then write a start state per checkpoint."""
    from .experiment import Layout, _expand, load_spec
    from .pipeline import arm_config_path
    from .provenance import code_version
    from .run import _checkpoint_hash, _launch, base_state

    spec = yaml.safe_load(spec_path.read_text())
    if spec["method"] != "npo":
        raise ValueError("only method: npo is implemented")
    output = Path(_expand(spec["output_dir"]))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "spec.yaml").exists() and yaml.safe_load((output / "spec.yaml").read_text()) != spec:
        raise RuntimeError(f"unlearn spec differs from the one frozen in {output}; use a new output_dir")
    (output / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    experiment = load_spec(_expand(spec["experiment"]))
    # The reference model is loaded through the repair config (sft.pool_dir), so take the first repair
    # arm; specs that list noise_only first (the code cell) would otherwise give a config without a pool.
    arm = next((arm for arm in experiment.arms if "sft" in arm.stages), experiment.eval_arm)
    config_path, config = arm_config_path(experiment, Layout(experiment.root), arm)
    expected = [output / f"step_{step:04d}" for step in range(int(spec["save_every"]), int(spec["steps"]) + 1,
                                                                  int(spec["save_every"]))]
    if not (output / "training_log.json").exists():
        if any(output.glob("step_*")):
            raise RuntimeError(f"{output} holds checkpoints of an unfinished run; move them away and rerun")
        started = time.time()
        _launch(config, "noiseforgetting.unlearn", ["--worker", "--spec", str(spec_path), "--config",
                                                     str(config_path), "--output", str(output)], fsdp=True)
        write_json_atomic(output / "timing.json", {"seconds": time.time() - started})
    base = base_state(config)
    for dest in expected:
        if (dest / "state.json").exists():
            continue
        if not (dest / "model.safetensors").exists() and not any(dest.glob("*.safetensors")):
            raise RuntimeError(f"missing checkpoint {dest}")
        checkpoint_hash = _checkpoint_hash(dest)
        step = int(dest.name.removeprefix("step_"))
        write_json_atomic(dest / "unlearn.json", {
            "spec": spec, "step": step, "base_state_id": base.state_id, "base": base.as_dict(),
            "checkpoint_hash": checkpoint_hash, "experiment_config": str(config_path),
            "weights": {path.name: file_sha256(path) for path in sorted(dest.glob("*.safetensors"))},
            "data": json.loads((output / "data.json").read_text()), "code": code_version(),
            "environment": environment_metadata(("torch", "transformers", "accelerate")),
        })
        state = ModelState(source=str(dest), revision=None, condition=f"unlearn_{spec['method']}", cycle=0,
                           phase=f"{spec['name']}_step{step:04d}", parent_state_id=base.state_id,
                           checkpoint_hash=checkpoint_hash)
        write_json_atomic(dest / "state.json", {**state.as_dict(), "state_id": state.state_id})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        from .config import load_config

        train(yaml.safe_load(args.spec.read_text()), load_config(args.config), args.output)
    else:
        print(run_unlearn(args.spec))


if __name__ == "__main__":
    main()
