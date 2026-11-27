"""Thin TRL GRPO repair adapter with project-owned prompts and rewards."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import COLLECTIVE_TIMEOUT_SECONDS, ExperimentConfig, load_config
from .provenance import code_version
from .noise import apply_noise_events, parameter_displacement, snapshot_parameters, unique_floating_parameters
from .state import ModelState, environment_metadata, file_sha256, write_json_atomic
from .tasks import GSM8K_SCORING_VERSION, gsm8k_reference, parse_gsm8k_answer
from .vllm_eval import copy_auxiliary_files
from .chat import use_end_of_turn_as_eos


TRL_GRPO_ARGUMENTS = {
    "output_dir",
    "num_train_epochs",
    "learning_rate",
    "optim",
    "lr_scheduler_type",
    "warmup_steps",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "num_generations",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "max_completion_length",
    "mask_truncated_completions",
    "weight_decay",
    "max_grad_norm",
    "beta",
    "num_iterations",
    "epsilon",
    "loss_type",
    "scale_rewards",
    "bf16",
    "gradient_checkpointing",
    "use_vllm",
    "vllm_mode",
    "vllm_model_impl",
    "vllm_enable_sleep_mode",
    "vllm_server_base_url",
    "vllm_server_host",
    "vllm_server_port",
    "vllm_server_timeout",
    "vllm_group_port",
    "vllm_gpu_memory_utilization",
    "vllm_max_model_length",
    "vllm_tensor_parallel_size",
    "vllm_importance_sampling_correction",
    "vllm_importance_sampling_mode",
    "vllm_importance_sampling_clip_max",
    "vllm_importance_sampling_clip_min",
    "save_strategy",
    "report_to",
    "logging_steps",
    "log_completions",
    "disable_dropout",
    "dataloader_num_workers",
    "dataloader_in_order",
    "seed",
    "data_seed",
    "shuffle_dataset",
}


def validate_trl_api() -> None:
    """Fail before loading a model if the pinned TRL constructor contract has drifted."""
    try:
        from trl import GRPOConfig as TRLGRPOConfig
    except ImportError as error:
        raise RuntimeError("GRPO requires the project train extra: pip install -e '.[train]'") from error
    supported = set(inspect.signature(TRLGRPOConfig).parameters)
    missing = sorted(TRL_GRPO_ARGUMENTS - supported)
    if missing:
        raise RuntimeError(f"installed TRL GRPOConfig is missing required arguments: {missing}")


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def exact_answer_reward(completions: list[Any], gold_answer: list[str], **_: Any) -> list[float]:
    return [
        float(parse_gsm8k_answer(_completion_text(completion)) == gsm8k_reference(answer))
        for completion, answer in zip(completions, gold_answer)
    ]


def _ifeval_training_data(config: ExperimentConfig) -> Dataset:
    from .ifeval_retain import ground_truth, load_rlvr, user_prompt

    record = json.loads((Path(config.evaluation.split_dir) / "ifeval_train.json").read_text())
    source = load_rlvr()
    if source._fingerprint != record["fingerprint"]:
        raise RuntimeError("RLVR-IFeval fingerprint differs from the prepared split")
    indices = record["full"][: config.grpo.train_examples]
    if len(indices) != config.grpo.train_examples:
        raise RuntimeError(f"requested {config.grpo.train_examples} GRPO rows, have {len(indices)}")
    rows = [source[index] for index in indices]
    return Dataset.from_dict({
        "prompt": [[{"role": "system", "content": config.evaluation.system_prompt},
                    {"role": "user", "content": user_prompt(row)}] for row in rows],
        "ground_truth": [json.dumps(ground_truth(row), sort_keys=True) for row in rows],
        "source_row_index": indices,
    })


def math_reward(completions: list[Any], gold_answer: list[str], **_: Any) -> list[float]:
    """MATH reward: the math500 verifier on the full completion (verifier errors score 0)."""
    from .tasks import verify_math_output

    rewards = []
    for completion, answer in zip(completions, gold_answer):
        try:
            rewards.append(float(verify_math_output(_completion_text(completion), answer)[0]))
        except Exception:  # noqa: BLE001 - malformed expressions are wrong answers
            rewards.append(0.0)
    return rewards


def _math_training_data(config: ExperimentConfig) -> Dataset:
    from .reference_pool import last_boxed, load_math_train
    from .tasks import PROMPT_TEMPLATES

    record = json.loads((Path(config.evaluation.split_dir) / "math_train.json").read_text())
    source = load_math_train(record)
    indices = record["full"][: config.grpo.train_examples]
    if len(indices) != config.grpo.train_examples:
        raise RuntimeError(f"requested {config.grpo.train_examples} GRPO rows, have {len(indices)}")
    rows = [source[index] for index in indices]
    return Dataset.from_dict({
        "prompt": [[{"role": "system", "content": config.evaluation.system_prompt},
                    {"role": "user", "content": PROMPT_TEMPLATES["math500"].format(problem=row["problem"])}]
                   for row in rows],
        "gold_answer": [last_boxed(row["solution"]) for row in rows],
        "source_row_index": indices,
    })


def _reward_function(config: ExperimentConfig) -> Any:
    if config.grpo.retain_task == "math":
        return math_reward
    if config.grpo.retain_task == "ifeval":
        from .ifeval_retain import rlvr_reward

        return rlvr_reward
    return exact_answer_reward


def _training_data(config: ExperimentConfig) -> Dataset:
    if config.grpo.retain_task == "ifeval":
        return _ifeval_training_data(config)
    if config.grpo.retain_task == "math":
        return _math_training_data(config)
    record = json.loads((Path(config.evaluation.split_dir) / "gsm8k_train.json").read_text())
    source = load_dataset(
        record["dataset_id"],
        record.get("dataset_config"),
        split=record["dataset_split"],
        revision=record["revision"],
    )
    if source._fingerprint != record["fingerprint"]:
        raise RuntimeError("GSM8K training fingerprint differs from the prepared split")
    indices = record["full"][: config.grpo.train_examples]
    if len(indices) != config.grpo.train_examples:
        raise RuntimeError(
            f"requested {config.grpo.train_examples} GRPO rows, but the prepared retain subset "
            f"contains only {len(indices)}"
        )
    rows = [source[index] for index in indices]
    return Dataset.from_dict(
        {
            "prompt": [
                [
                    {"role": "system", "content": config.evaluation.system_prompt},
                    {
                        "role": "user",
                        "content": (
                            "Solve this problem step by step. End with `Final answer: <number>`.\n\n"
                            + row["question"]
                        ),
                    },
                ]
                for row in rows
            ],
            "gold_answer": [row["answer"] for row in rows],
            "source_row_index": indices,
        }
    )


def _checkpoint_state_and_update_stats(
    state_dict: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Cast a gathered FP32 state to BF16 while measuring update quantization."""
    intended_sq = 0.0
    realized_sq = 0.0
    reference_sq = 0.0
    intended_changed = 0
    realized_changed = 0
    cast_zeroed = 0
    compared = 0
    modules: dict[str, dict[str, float | int]] = {}
    missing = set(reference)
    checkpoint: dict[str, torch.Tensor] = {}
    chunk_size = 4_000_000
    for name, value in state_dict.items():
        current = value.detach().cpu()
        checkpoint[name] = current.to(torch.bfloat16) if current.is_floating_point() else current
        if name not in reference:
            continue
        missing.remove(name)
        before = reference[name].detach().cpu().reshape(-1)
        after = current.reshape(-1)
        if before.shape != after.shape:
            raise RuntimeError(f"training changed the shape of {name}")
        module_intended_sq = 0.0
        module_realized_sq = 0.0
        module_reference_sq = 0.0
        module_intended_changed = 0
        module_realized_changed = 0
        module_cast_zeroed = 0
        for start in range(0, after.numel(), chunk_size):
            stop = min(start + chunk_size, after.numel())
            original = before[start:stop].float()
            trained = after[start:stop].float()
            intended = trained - original
            realized = trained.to(torch.bfloat16).float() - original
            intended_mask = intended != 0
            realized_mask = realized != 0
            module_intended_sq += float(torch.sum(intended * intended, dtype=torch.float64))
            module_realized_sq += float(torch.sum(realized * realized, dtype=torch.float64))
            module_reference_sq += float(torch.sum(original * original, dtype=torch.float64))
            module_intended_changed += int(torch.count_nonzero(intended_mask))
            module_realized_changed += int(torch.count_nonzero(realized_mask))
            module_cast_zeroed += int(torch.count_nonzero(intended_mask & ~realized_mask))
        intended_sq += module_intended_sq
        realized_sq += module_realized_sq
        reference_sq += module_reference_sq
        intended_changed += module_intended_changed
        realized_changed += module_realized_changed
        cast_zeroed += module_cast_zeroed
        compared += after.numel()
        modules[name] = {
            "numel": after.numel(),
            "fp32_update_norm": math.sqrt(module_intended_sq),
            "bf16_update_norm": math.sqrt(module_realized_sq),
            "bf16_changed_fraction": module_realized_changed / after.numel(),
            "cast_zeroed_fraction_of_fp32_changes": (
                module_cast_zeroed / module_intended_changed if module_intended_changed else 0.0
            ),
        }
    if missing:
        raise RuntimeError(f"gathered training state is missing parameters: {sorted(missing)}")
    return checkpoint, {
        "numel": compared,
        "fp32_update_norm": math.sqrt(intended_sq),
        "bf16_update_norm": math.sqrt(realized_sq),
        "reference_norm": math.sqrt(reference_sq),
        "fp32_relative_update": math.sqrt(intended_sq / reference_sq) if reference_sq else 0.0,
        "bf16_relative_update": math.sqrt(realized_sq / reference_sq) if reference_sq else 0.0,
        "fp32_changed_fraction": intended_changed / compared if compared else 0.0,
        "bf16_changed_fraction": realized_changed / compared if compared else 0.0,
        "cast_zeroed_fraction_of_fp32_changes": (
            cast_zeroed / intended_changed if intended_changed else 0.0
        ),
        "modules": modules,
    }


def _prompt_token_length(tokenizer: Any, prompt: list[dict[str, str]]) -> int:
    """Count input IDs across Transformers versions without relying on container length."""
    encoded = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    return len(encoded)


def build_grpo_arguments(
    config: ExperimentConfig,
    output_dir: str | Path,
    seed: int,
    *,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
) -> Any:
    """Build the pinned TRL argument set, allowing explicit gate-only overrides."""
    try:
        from trl import GRPOConfig as TRLGRPOConfig
    except ImportError as error:
        raise RuntimeError("GRPO requires the project train extra: pip install -e '.[train]'") from error
    return TRLGRPOConfig(
        output_dir=str(Path(output_dir) / "trainer"),
        num_train_epochs=config.grpo.epochs_per_cycle,
        learning_rate=(config.grpo.learning_rate if learning_rate is None else learning_rate),
        optim=config.grpo.optimizer,
        lr_scheduler_type=config.grpo.lr_scheduler_type,
        # Transformers 5 expresses either a ratio (<1) or an absolute count through warmup_steps.
        warmup_steps=config.grpo.warmup_ratio,
        adam_beta1=config.grpo.adam_beta1,
        adam_beta2=config.grpo.adam_beta2,
        adam_epsilon=config.grpo.adam_epsilon,
        per_device_train_batch_size=config.grpo.per_device_batch_size,
        gradient_accumulation_steps=config.grpo.gradient_accumulation_steps,
        num_generations=config.grpo.num_generations,
        temperature=config.grpo.temperature,
        top_p=config.grpo.top_p,
        top_k=config.grpo.top_k,
        min_p=config.grpo.min_p,
        repetition_penalty=config.grpo.repetition_penalty,
        max_completion_length=config.grpo.max_completion_length,
        mask_truncated_completions=config.grpo.mask_truncated_completions,
        weight_decay=(config.grpo.weight_decay if weight_decay is None else weight_decay),
        max_grad_norm=config.grpo.max_grad_norm,
        beta=config.grpo.beta,
        num_iterations=config.grpo.num_iterations,
        epsilon=config.grpo.epsilon,
        loss_type=config.grpo.loss_type,
        scale_rewards=config.grpo.scale_rewards,
        bf16=True,
        ddp_timeout=COLLECTIVE_TIMEOUT_SECONDS,
        # Accelerate's FSDP config owns activation checkpointing for full-weight training.
        gradient_checkpointing=False,
        use_vllm=config.grpo.use_vllm,
        vllm_mode=config.grpo.vllm_mode,
        vllm_model_impl=config.grpo.vllm_model_impl,
        vllm_enable_sleep_mode=config.grpo.vllm_enable_sleep_mode,
        vllm_server_base_url=config.grpo.vllm_server_base_url,
        vllm_server_host=config.grpo.vllm_server_host,
        vllm_server_port=config.grpo.vllm_server_port,
        vllm_server_timeout=config.grpo.vllm_server_timeout,
        vllm_group_port=config.grpo.vllm_group_port,
        vllm_gpu_memory_utilization=config.grpo.vllm_gpu_memory_utilization,
        vllm_max_model_length=config.grpo.vllm_max_model_length,
        vllm_tensor_parallel_size=config.grpo.vllm_tensor_parallel_size,
        vllm_importance_sampling_correction=(
            config.grpo.vllm_importance_sampling_correction
        ),
        vllm_importance_sampling_mode=config.grpo.vllm_importance_sampling_mode,
        vllm_importance_sampling_clip_max=(
            config.grpo.vllm_importance_sampling_clip_max
        ),
        vllm_importance_sampling_clip_min=(
            config.grpo.vllm_importance_sampling_clip_min
        ),
        save_strategy="no",
        report_to="none",
        logging_steps=1,
        log_completions=True,
        disable_dropout=True,
        dataloader_num_workers=0,
        dataloader_in_order=True,
        seed=seed,
        data_seed=seed,
        shuffle_dataset=True,
    )


@contextmanager
def _colocated_vllm_engine_options(config: ExperimentConfig):
    """Pin vLLM options omitted by TRL 1.10's colocated constructor."""
    if not config.grpo.use_vllm or config.grpo.vllm_mode != "colocate":
        yield
        return

    from trl.generation import vllm_generation

    original_llm = vllm_generation.LLM

    def configured_llm(*args, **kwargs):
        kwargs["enable_prefix_caching"] = config.grpo.vllm_enable_prefix_caching
        kwargs["enforce_eager"] = config.grpo.vllm_enforce_eager
        return original_llm(*args, **kwargs)

    # GRPOTrainer builds VLLMGeneration synchronously. Each distributed rank is
    # a separate process, so this narrowly scoped module patch cannot race.
    vllm_generation.LLM = configured_llm
    try:
        yield
    finally:
        vllm_generation.LLM = original_llm


MULTIMODAL_ENCODER_PREFIXES = ("model.embed_vision.", "model.embed_audio.", "model.vision_tower.",
                               "model.audio_tower.", "model.multi_modal_projector.")


def _serializable_patch(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if info is None:
        return None
    return {key: sorted(value) if isinstance(value, set) else value for key, value in info.items()}


def _patch_vllm_root_parameter_sync(trainer: Any) -> dict[str, Any]:
    """Work around a TRL 1.10 bug that leaves vLLM's root-unit weights stale under FSDP1.

    `GRPOTrainer` builds `VLLMGeneration(model=self.model, ...)` on the *unwrapped* model, and
    `_sync_fsdp1_params_to_vllm` only pushes parameters where `isinstance(module, FSDP)`. Under
    `TRANSFORMER_BASED_WRAP` the decoder layers are FSDP units and sync correctly, but
    `model.embed_tokens.weight` (tied to `lm_head.weight`) and `model.norm.weight` belong to the
    *root* FSDP unit's flat parameter, and the root wrapper sits above the unwrapped model, so it
    is never visited. Measured at 3B: 432 of 434 parameters pushed.

    Without sleep mode the failure is silent rather than catastrophic: vLLM keeps whatever it
    loaded at engine init, so the sampler's embedding and output head stay frozen at the
    cycle-start checkpoint while the trainer's move. That mismatch feeds straight into the
    sampler/trainer log-probability disagreement, which the importance-sampling correction then
    amplifies. With
    `vllm_enable_sleep_mode` it is fatal outright, because sleep level 2 discards every weight
    and the two that are never re-pushed come back as garbage.

    The fix points `sync_weights` at `trainer.model_wrapped` (the FSDP root) for the duration of
    the call. It must be resolved lazily per call, because HF wraps the model in `train()` rather
    than `__init__` -- which is precisely why capturing it at construction is wrong.
    """
    generation = getattr(trainer, "vllm_generation", None)
    if generation is None:
        return {"patched": False, "reason": "no vllm_generation on trainer"}
    original = generation.sync_weights

    def sync_weights_from_fsdp_root() -> Any:
        previous = generation.model
        wrapped = getattr(trainer, "model_wrapped", None)
        if wrapped is not None:
            generation.model = wrapped
        try:
            return original()
        finally:
            generation.model = previous

    generation.sync_weights = sync_weights_from_fsdp_root
    info: dict[str, Any] = {
        "patched": True,
        "issue": "trl-1.10-fsdp1-root-unit-params-not-synced-to-vllm",
        "missing_without_patch": [
            "model.embed_tokens.weight",
            "lm_head.weight (tied)",
            "model.norm.weight",
        ],
    }
    # Multimodal checkpoints (Gemma 4): vLLM's model lacks some HF vision/audio encoder parameters
    # (e.g. embed_vision.pos_embedding) and rejects them. Rollouts are text-only, so those encoders
    # never run; skip them and record what was skipped. Text parameters are still pushed and any
    # failure there still raises.
    push = generation._push_param_to_vllm
    skipped: set[str] = set()

    def push_text_params(name: str, param: Any) -> None:
        if name.startswith(MULTIMODAL_ENCODER_PREFIXES):
            skipped.add(name)
            return
        push(name, param)

    generation._push_param_to_vllm = push_text_params
    info["skipped_multimodal_params"] = skipped  # filled during training; serialized in the manifest
    return info


ATTENTION_BACKENDS = "sdpa flash/memory-efficient (cuDNN SDPA disabled)"


def configure_attention_backends() -> str:
    """Training attention kernels: PyTorch SDPA without its cuDNN backend.

    On Isambard (torch 2.13+cu129, H100) the cuDNN attention backward fails for some shapes
    ("Expected mha_graph.execute(...).is_good()"), seen in 14B IFEval SFT at up to 1536 tokens. The
    flash and memory-efficient kernels compute the same attention; recorded in each manifest.
    """
    torch.backends.cuda.enable_cudnn_sdp(False)
    return ATTENTION_BACKENDS


def train_cycle(
    config: ExperimentConfig,
    input_state: ModelState,
    output_dir: str | Path,
    cycle_seed: int,
) -> None:
    try:
        from trl import GRPOConfig as TRLGRPOConfig
        from trl import GRPOTrainer
    except ImportError as error:
        raise RuntimeError("GRPO requires the project train extra: pip install -e '.[train]'") from error

    attention_backends = configure_attention_backends()
    output_dir = Path(output_dir)
    if (output_dir / "checkpoint_manifest.json").exists():
        existing = json.loads((output_dir / "checkpoint_manifest.json").read_text())
        if (
            existing.get("input_state", {}).get("state_id") != input_state.state_id
            or existing.get("cycle_seed") != cycle_seed
            or existing.get("config_digest") != config.digest
        ):
            raise RuntimeError(f"existing checkpoint is incompatible with requested repair at {output_dir}")
        return
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"refusing to train into non-empty incomplete directory {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Construct arguments before loading four model replicas so API/config errors fail cheaply.
    arguments = build_grpo_arguments(config, output_dir, cycle_seed)

    tokenizer = AutoTokenizer.from_pretrained(input_state.source, revision=input_state.revision)
    use_end_of_turn_as_eos(tokenizer)  # Gemma 4 ends turns with <turn|>, not <eos>; no-op for Qwen
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        input_state.source,
        revision=input_state.revision,
        torch_dtype=torch.bfloat16,
        trust_remote_code=config.model.trust_remote_code,
    )
    model.config.use_cache = False
    noise_stats = apply_noise_events(model, input_state.noise_events)
    process_index = int(__import__("os").environ.get("RANK", "0"))
    input_reference = snapshot_parameters(model) if process_index == 0 else None
    if process_index == 0:
        write_json_atomic(output_dir / "input_noise.json", noise_stats)
    # Replay is intentionally BF16-identical to evaluation; optimizer updates then use FP32 masters.
    model.float()

    train_dataset = _training_data(config)
    prompt_lengths = [_prompt_token_length(tokenizer, prompt) for prompt in train_dataset["prompt"]]
    if max(prompt_lengths) > config.grpo.max_prompt_length:
        raise RuntimeError(
            f"GRPO prompt has {max(prompt_lengths)} tokens, exceeding the configured "
            f"limit of {config.grpo.max_prompt_length}; prompts are never silently truncated"
        )
    prompt_stats = {
        "examples": len(prompt_lengths),
        "minimum_tokens": min(prompt_lengths),
        "maximum_tokens": max(prompt_lengths),
        "mean_tokens": sum(prompt_lengths) / len(prompt_lengths),
    }

    with _colocated_vllm_engine_options(config):
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=_reward_function(config),
            args=arguments,
            train_dataset=train_dataset,
        )
    vllm_root_sync_patch = (
        _patch_vllm_root_parameter_sync(trainer) if config.grpo.use_vllm else None
    )
    result = trainer.train()
    gathered_state = trainer.accelerator.get_state_dict(trainer.model)
    update_stats = None
    if trainer.accelerator.is_main_process:
        assert input_reference is not None
        clock = time.perf_counter()
        checkpoint_state, update_stats = _checkpoint_state_and_update_stats(
            gathered_state, input_reference
        )
        print(f"rank0 post-training: update stats {time.perf_counter() - clock:.0f}s", flush=True)
        clock = time.perf_counter()
        trainer._save(str(output_dir), state_dict=checkpoint_state)
        print(f"rank0 post-training: save {time.perf_counter() - clock:.0f}s", flush=True)
        copy_auxiliary_files(input_state.source, output_dir)
        write_json_atomic(output_dir / "training_log.json", trainer.state.log_history)
    trainer.accelerator.wait_for_everyone()
    if trainer.accelerator.is_main_process:
        clock = time.perf_counter()
        repaired_model = AutoModelForCausalLM.from_pretrained(
            output_dir, torch_dtype=torch.bfloat16, trust_remote_code=config.model.trust_remote_code
        )
        assert input_reference is not None and update_stats is not None
        displacement_from_input = parameter_displacement(repaired_model, input_reference)
        lock = json.loads((Path(config.evaluation.split_dir) / "lock.json").read_text())
        base_record = lock["models"]["target"]
        base_source = base_record.get("snapshot", base_record["id"])
        base_revision = None if base_record.get("snapshot") else base_record["revision"]
        base_model = AutoModelForCausalLM.from_pretrained(
            base_source, revision=base_revision, torch_dtype=torch.bfloat16
        )
        displacement_from_theta0 = parameter_displacement(  # host model: reference it, no clone
            repaired_model, {name: p.detach() for name, p in unique_floating_parameters(base_model)}
        )
        input_noise_norm = float(
            noise_stats.get("cumulative_from_source", {}).get("displacement_norm", 0.0)
        )
        del repaired_model, base_model, input_reference
        print(f"rank0 post-training: displacement {time.perf_counter() - clock:.0f}s", flush=True)
        weight_files = sorted(output_dir.glob("*.safetensors"))
        manifest = {
            "schema_version": 1,
            "input_state": {**input_state.as_dict(), "state_id": input_state.state_id},
            "cycle_seed": cycle_seed,
            "config_digest": config.digest,
            "config": config.as_dict(),
            "gsm8k_reward_scoring_version": GSM8K_SCORING_VERSION,
            "attention_backends": attention_backends,
            "code": code_version(),
            "generation_backend": {
                "name": "vllm" if config.grpo.use_vllm else "transformers",
                "mode": config.grpo.vllm_mode if config.grpo.use_vllm else None,
                "trainer_processes": config.num_processes,
                "tensor_parallel_size": (
                    config.grpo.vllm_tensor_parallel_size if config.grpo.use_vllm else None
                ),
                "prefix_caching": (
                    config.grpo.vllm_enable_prefix_caching if config.grpo.use_vllm else False
                ),
                "colocated_options_source": (
                    "project_constructor_shim"
                    if config.grpo.use_vllm and config.grpo.vllm_mode == "colocate"
                    else None
                ),
                "cuda_graphs": (
                    not config.grpo.vllm_enforce_eager if config.grpo.use_vllm else False
                ),
                "engine_seed": (
                    0
                    if config.grpo.use_vllm and config.grpo.vllm_mode == "server"
                    else "process_index//tensor_parallel_size"
                    if config.grpo.use_vllm
                    else None
                ),
                "request_seed": None,
                "importance_sampling_correction": (
                    config.grpo.vllm_importance_sampling_correction
                    if config.grpo.use_vllm else False
                ),
                "importance_sampling_mode": (
                    config.grpo.vllm_importance_sampling_mode
                    if config.grpo.use_vllm else None
                ),
                "model_impl": config.grpo.vllm_model_impl if config.grpo.use_vllm else None,
                "vllm_root_sync_patch": _serializable_patch(vllm_root_sync_patch),
            },
            "train_metrics": result.metrics,
            "prompt_length_stats": prompt_stats,
            "weights": {file.name: file_sha256(file) for file in weight_files},
            "optimizer_state_saved": False,
            "activation_checkpointing": {"enabled": True, "mechanism": "fsdp"},
            "optimizer_update": update_stats,
            "displacement_from_input": displacement_from_input,
            "displacement_from_theta0": displacement_from_theta0,
            "repair_to_input_noise_norm_ratio": (
                displacement_from_input["displacement_norm"] / input_noise_norm
                if input_noise_norm else None
            ),
            "environment": environment_metadata(
                ("torch", "transformers", "accelerate", "trl", "vllm")
                if config.grpo.use_vllm
                else ("torch", "transformers", "accelerate", "trl")
            ),
        }
        write_json_atomic(output_dir / "checkpoint_manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    train_cycle(
        load_config(args.config),
        ModelState.from_dict(json.loads(Path(args.state).read_text())),
        args.output,
        args.seed,
    )


if __name__ == "__main__":
    main()
