"""Completion-only supervised repair with the same FSDP/BF16 checkpoint policy as GRPO.

Settings come from ``ExperimentConfig.sft``. Noise is replayed in BF16, updates use FP32
masters with a fresh AdamW state per stage, and the checkpoint is rounded back to BF16.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from .config import COLLECTIVE_TIMEOUT_SECONDS, ExperimentConfig, load_config
from .grpo import _checkpoint_state_and_update_stats, configure_attention_backends
from .vllm_eval import copy_auxiliary_files
from .noise import apply_noise_events, snapshot_parameters
from .provenance import code_version
from .state import ModelState, environment_metadata, file_sha256, write_json_atomic
from .chat import use_end_of_turn_as_eos


class CompletionCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        length = max(len(row["input_ids"]) for row in rows)
        inputs = torch.full((len(rows), length), self.pad_token_id, dtype=torch.long)
        labels = torch.full_like(inputs, -100)
        mask = torch.zeros_like(inputs)
        for index, row in enumerate(rows):
            count = len(row["input_ids"])
            inputs[index, :count] = torch.tensor(row["input_ids"])
            labels[index, :count] = torch.tensor(row["labels"])
            mask[index, :count] = 1
        return {"input_ids": inputs, "labels": labels, "attention_mask": mask}


LOSS_DESCRIPTIONS = {
    "ce": "completion-token cross entropy; prompt and padding labels -100; EOS included",
    "kl_teacher": "completion-token forward KL(clean teacher || student), full vocabulary, temperature 1; "
                  "prompt and padding positions excluded; EOS included; teacher-forced on pool completions",
}


def forward_teacher_kl(logits: torch.Tensor, teacher_log_probs: torch.Tensor,
                       backward: str = "autograd") -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token KL, with an optional stable first-order derivative at equal logits.

    Autograd through log_softmax can produce a roundoff gradient at exactly equal
    distributions: it subtracts q from p * sum(q), and the floating-point sum need
    not be exactly one. The optional surrogate keeps the reported KL unchanged but
    supplies its analytical logit gradient p - q, exactly zero when p == q. This
    implementation is for first-order optimizers, not higher-order differentiation.
    """
    student = torch.log_softmax(logits, dim=-1)
    teacher = teacher_log_probs.detach()
    kl = (teacher.exp() * (teacher - student)).sum(-1)
    if backward == "probability_difference":
        delta = student.detach().exp() - teacher.exp()
        surrogate = (logits * delta).sum(-1)
        kl = (surrogate - surrogate.detach()) + kl.detach()
    elif backward != "autograd":
        raise ValueError(f"unknown KL backward: {backward}")
    return kl, student


class TeacherKLTrainer(Trainer):
    """Forward KL(teacher || student) per completion token, normalized like the CE loss.

    The teacher is the clean model, frozen in BF16 (see ``load_teacher`` for its placement). It is
    loaded at the first loss evaluation, after the student has been FSDP-wrapped, so the host never
    holds both full models. Prompt and padding positions (label -100) are excluded; the per-token
    KL sum is divided by the global completion-token count of the optimizer step, exactly as
    Trainer normalizes CE.
    """

    def __init__(self, *args, teacher_loader, kl_backward="autograd", **kwargs):
        super().__init__(*args, **kwargs)
        self._teacher_loader = teacher_loader
        self.teacher, self.teacher_record = None, None
        self._window = {"kl": 0.0, "nll": 0.0, "tokens": 0}
        self.kl_backward = kl_backward

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.teacher is None:
            self.teacher, self.teacher_record = self._teacher_loader()
        labels = inputs["labels"]
        mask = labels[:, 1:] != -100
        targets = labels[:, 1:][mask]
        logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        with torch.no_grad():
            teacher_logits = self.teacher(input_ids=inputs["input_ids"],
                                          attention_mask=inputs["attention_mask"]).logits
        # Same-family teachers share the tokenizer but pad the vocabulary differently (Qwen2.5-3B
        # 151936 rows, 7B/14B 152064); the rows past the smaller size are never-produced padding.
        vocab = min(logits.shape[-1], teacher_logits.shape[-1])
        student_logits = logits[:, :-1, :vocab][mask].float()
        with torch.no_grad():
            teacher = torch.log_softmax(teacher_logits[:, :-1, :vocab][mask].float(), dim=-1)
            del teacher_logits
        kl, student = forward_teacher_kl(student_logits, teacher, self.kl_backward)
        loss = kl.sum()
        with torch.no_grad():
            self._window["kl"] += float(kl.sum())
            self._window["nll"] += float(-student.gather(1, targets[:, None]).sum())
            self._window["tokens"] += int(mask.sum())
        if num_items_in_batch is None:
            return loss / mask.sum().clamp(min=1)
        loss = loss / num_items_in_batch
        if self.args.average_tokens_across_devices:
            loss = loss * self.accelerator.num_processes
        return loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        tokens = self._window["tokens"]
        if tokens and "loss" in logs:
            # Rank-local means over the logging window; nll is the CE loss of the "ce" variant.
            logs = {**logs, "rank0_kl_per_token": self._window["kl"] / tokens,
                    "rank0_sample_nll_per_token": self._window["nll"] / tokens}
            self._window = {"kl": 0.0, "nll": 0.0, "tokens": 0}
        super().log(logs, *args, **kwargs)


def load_teacher(config: ExperimentConfig, shard: bool) -> tuple[torch.nn.Module, dict]:
    """The clean pinned model, which also generated the SFT pool (checked by revision).

    ``shard``: FSDP FULL_SHARD over the training ranks with the student's decoder-layer wrap policy
    (no mixed-precision cast: BF16 weights, BF16 compute, as when replicated). A replicated 14B
    teacher (28 GB) does not fit beside the 14B FSDP training state on a 96 GB GPU. Placement is
    computational only: the logits are the same up to BF16 kernel nondeterminism.

    ``config.sft.teacher`` replaces it with a larger model of the same family (distillation from a
    stronger teacher). The pool then only supplies prompts (on-policy), so its revision is recorded,
    not checked.
    """
    from .run import _fsdp_wrap_classes, base_state

    clean = base_state(config)
    pool = json.loads((Path(config.sft.pool_dir) / "complete.json").read_text())
    # Pipeline pools record teacher_revision; the legacy 3B pool records a teacher state.
    pool_revision = pool.get("teacher_revision") or (pool.get("teacher") or {}).get("revision")
    if config.sft.teacher is not None:
        from huggingface_hub import snapshot_download

        model_id, revision = config.sft.teacher["model_id"], config.sft.teacher["revision"]
        clean = dataclasses.replace(clean, source=snapshot_download(model_id, revision=revision,
                                                                    local_files_only=True),
                                    revision=revision)
    elif pool_revision != clean.revision:
        raise RuntimeError(f"pool teacher revision {pool_revision} != clean model {clean.revision}")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    record = {"source": clean.source, "revision": clean.revision, "dtype": "bfloat16",
              "pool_teacher_revision": pool_revision,
              **({"model_id": config.sft.teacher["model_id"]} if config.sft.teacher else {})}
    if not shard:
        # Straight to this rank's GPU: no host copy (GH200 host overflow lands in HBM).
        teacher = AutoModelForCausalLM.from_pretrained(
            clean.source, revision=clean.revision, dtype=torch.bfloat16, device_map={"": device},
            trust_remote_code=config.model.trust_remote_code,
        ).eval()
        teacher.requires_grad_(False)
        return teacher, {**record, "placement": "replicated per rank"}
    import functools

    from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    teacher = AutoModelForCausalLM.from_pretrained(
        clean.source, revision=clean.revision, dtype=torch.bfloat16,
        trust_remote_code=config.model.trust_remote_code,
    ).eval()
    teacher.requires_grad_(False)
    names = set(_fsdp_wrap_classes(config).split(","))
    layers = {type(module) for module in teacher.modules() if type(module).__name__ in names}
    if not layers:
        raise RuntimeError(f"teacher has none of the FSDP wrap classes {sorted(names)}")
    teacher = FullyShardedDataParallel(
        teacher, auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=layers),
        sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=device, limit_all_gathers=True,
    )
    return teacher, {**record, "placement": f"FSDP FULL_SHARD over {os.environ.get('WORLD_SIZE', '1')} ranks",
                     "wrap_classes": sorted(type_.__name__ for type_ in layers)}


def supervised_rows(rows: list[dict], max_length: int) -> list[dict]:
    """Prompt tokens are masked with -100; targets are never truncated."""
    out = []
    for row in rows:
        prefix, target = row["prompt_ids"], row["completion_ids"]
        if not prefix or not target or len(prefix) + len(target) > max_length:
            raise ValueError("invalid supervised sequence; targets must never be truncated")
        out.append({"input_ids": prefix + target, "labels": [-100] * len(prefix) + target})
    return out


def train_sft(
    config: ExperimentConfig,
    state: ModelState,
    sample_path: Path,
    output: Path,
    seed: int,
    max_steps: int = -1,
) -> None:
    settings = config.sft
    if not settings.enabled:
        raise RuntimeError("set sft.enabled: true to run SFT")
    attention_backends = configure_attention_backends()
    sample = json.loads(sample_path.read_text())
    rows = sample["rows"]
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite an existing SFT attempt: {output}")
    if settings.mask_from is not None:
        from .edit import wanda_mask_source

        wanda_mask_source(settings.mask_from)  # fail before training, not after
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(state.source, revision=state.revision)
    use_end_of_turn_as_eos(tokenizer)  # Gemma 4 ends turns with <turn|>, not <eos>; no-op for Qwen
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # On-policy samples cut at the token cap are kept without EOS (and flagged); all others end with it.
    if any(row["completion_ids"][-1] != tokenizer.eos_token_id and not row.get("truncated") for row in rows):
        raise RuntimeError("SFT target lacks the pinned EOS token")
    train_rows = supervised_rows(rows, settings.max_length)
    training_args = TrainingArguments(
        output_dir=str(output / "trainer"), num_train_epochs=settings.epochs, max_steps=max_steps,
        learning_rate=settings.learning_rate, optim="adamw_torch_fused",
        lr_scheduler_type="linear" if settings.lr_schedule == "linear"
        else "constant_with_warmup" if settings.warmup_ratio else "constant",
        warmup_steps=settings.warmup_ratio or 0, weight_decay=0.0,
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        max_grad_norm=settings.max_grad_norm,
        per_device_train_batch_size=settings.per_device_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        bf16=True, tf32=False, gradient_checkpointing=False,
        save_strategy="no", eval_strategy="no", report_to="none", logging_steps=1,
        seed=seed, data_seed=seed, dataloader_num_workers=0,
        dataloader_drop_last=False, remove_unused_columns=False,
        average_tokens_across_devices=True,
        ddp_timeout=COLLECTIVE_TIMEOUT_SECONDS,
    )
    previous_manifest = Path(state.source) / "checkpoint_manifest.json"
    previous_fp32 = (previous_manifest.exists() and
                     json.loads(previous_manifest.read_text()).get("checkpoint_dtype") == "float32")
    if previous_fp32 and state.noise_events:
        raise ValueError("noise replay from an FP32 repair checkpoint is not supported; use noise-free repair")
    model = AutoModelForCausalLM.from_pretrained(
        state.source, revision=state.revision,
        dtype=torch.float32 if previous_fp32 else torch.bfloat16,
        trust_remote_code=config.model.trust_remote_code,
    )
    model.config.use_cache = False
    noise = apply_noise_events(model, state.noise_events)
    rank = int(os.environ.get("RANK", "0"))
    reference = snapshot_parameters(model) if rank == 0 else None
    model.float()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    teacher_record = None
    trainer_class, extra = Trainer, {}
    if settings.loss == "kl_teacher":
        shard = int(os.environ.get("WORLD_SIZE", "1")) > 1
        trainer_class, extra = TeacherKLTrainer, {
            "teacher_loader": lambda: load_teacher(config, shard),
            "kl_backward": settings.kl_backward}
    trainer = trainer_class(
        model=model, args=training_args, processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        data_collator=CompletionCollator(tokenizer.pad_token_id), **extra,
    )
    if settings.fsdp_buffer_dtype is not None:
        plugin = trainer.accelerator.state.fsdp_plugin
        if plugin is None or plugin.fsdp_version != 1:
            raise ValueError("sft.fsdp_buffer_dtype requires FSDP1")
        plugin.mixed_precision_policy = dataclasses.replace(
            plugin.mixed_precision_policy, buffer_dtype=torch.float32)
    result = trainer.train()
    teacher_record = getattr(trainer, "teacher_record", None)
    gathered = trainer.accelerator.get_state_dict(trainer.model)
    if trainer.accelerator.is_main_process:
        mask_record = None
        if settings.mask_from is not None:
            from .edit import reimpose_wanda_mask

            clock = time.perf_counter()
            mask_record = reimpose_wanda_mask(gathered, settings.mask_from)
            print(f"rank0 post-training: re-imposed Wanda mask {time.perf_counter() - clock:.0f}s "
                  f"({mask_record['masked_weights_moved_by_repair']} pruned weights had moved)", flush=True)
        clock = time.perf_counter()
        checkpoint, updates = _checkpoint_state_and_update_stats(gathered, reference)
        if settings.checkpoint_dtype == "float32":
            checkpoint = {name: value.detach().cpu().float() if value.is_floating_point()
                          else value.detach().cpu() for name, value in gathered.items()}
        print(f"rank0 post-training: update stats {time.perf_counter() - clock:.0f}s", flush=True)
        clock = time.perf_counter()
        trainer._save(str(output), state_dict=checkpoint)
        print(f"rank0 post-training: save {time.perf_counter() - clock:.0f}s", flush=True)
        copy_auxiliary_files(state.source, output)
        write_json_atomic(output / "training_log.json", trainer.state.log_history)
        write_json_atomic(output / "input_noise.json", noise)
        write_json_atomic(output / "checkpoint_manifest.json", {
            "schema_version": 1,
            "stage": "sft",
            "input_state": {**state.as_dict(), "state_id": state.state_id},
            "config_digest": config.digest,
            "config": json.loads(json.dumps(config.as_dict())),
            "cycle_seed": seed,
            "training_arguments": training_args.to_dict(),
            "sample_path": str(sample_path),
            **({"on_policy": sample["on_policy"]} if "on_policy" in sample else {}),
            "sample_sha256": file_sha256(sample_path),
            "examples": len(rows),
            "max_steps": max_steps,
            "source_row_indices": [row["source_row_index"] for row in rows],
            "completion_ids": [row["completion_id"] for row in rows],
            "loss": LOSS_DESCRIPTIONS[settings.loss],
            **({"teacher": teacher_record} if teacher_record else {}),
            **({"wanda_mask": mask_record} if mask_record else {}),
            "train_metrics": result.metrics,
            "optimizer_update": updates,
            "optimizer_state_saved": False,
            "optimizer_policy": "fresh AdamW state at every training stage",
            "precision_policy": "BF16 input and noise replay; FP32 masters; BF16 checkpoint",
            **({"checkpoint_dtype": "float32",
                "precision_policy": "BF16 initial input and noise replay; FP32 masters and checkpoint; "
                                    "FP32 residuals preserved on noise-free continuation; BF16 evaluation",
                "optimizer_update_note": "bf16_* statistics describe the hypothetical BF16 cast; "
                                         "fp32_* statistics describe the saved update"}
               if settings.checkpoint_dtype == "float32" else {}),
            **({"fsdp_buffer_dtype": settings.fsdp_buffer_dtype} if settings.fsdp_buffer_dtype else {}),
            "attention_backends": attention_backends,
            "weights": {path.name: file_sha256(path) for path in sorted(output.glob("*.safetensors"))},
            "code": code_version(),
            "environment": environment_metadata(("torch", "transformers", "accelerate", "datasets")),
        })
    trainer.accelerator.wait_for_everyone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "state", "sample", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()
    train_sft(
        load_config(args.config),
        ModelState.from_dict(json.loads(args.state.read_text())),
        args.sample, args.output, args.seed, args.max_steps,
    )


if __name__ == "__main__":
    main()
