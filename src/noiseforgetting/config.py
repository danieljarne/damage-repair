"""Typed loading and validation for experiment YAML files."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
# NCCL timeout for training and evaluation process groups. Ranks wait in a collective while rank 0
# alone saves and hashes a checkpoint, or while another rank is still replaying noise; for
# Gemma-12B on Isambard this exceeded the defaults (30 min training, 10 min evaluation) on
# 2026-10-05 and killed the stage. Engineering only: no effect on results.
COLLECTIVE_TIMEOUT_SECONDS = 7200
DEFAULT_JUDGE_MODEL_ID = "google/gemma-4-26B-A4B-it"
KNOWN_TASKS = frozenset({
    "gsm8k", "gsm8k_heldout", "math500", "mbpp", "arc", "arc_likelihood",
    "mmlu", "xstest", "emergent_misalignment", "wikitext", "ifeval",
    "ifeval_heldout", "wikitext_chat", "wmdp", "svamp", "sorry_bench", "strongreject",
    "mbpp_full", "mbpp_heldout", "mbppt", "mbppt_full", "mbppt_heldout", "humaneval",
})
# "math" (MATH train, scored like math500) is only trained by the recovery tests, never retained.
# "mbpp" (2026-11-08): the MBPP-retained cell (on-policy KD repair only; no GRPO reward).
RETAIN_TASKS = ("gsm8k", "ifeval", "math", "mbpp")
GENERATION_BACKENDS = ("hf", "vllm")


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    revision: str | None = None
    judge_model_id: str = DEFAULT_JUDGE_MODEL_ID
    judge_revision: str | None = None
    dtype: str = "bfloat16"
    trust_remote_code: bool = False


@dataclasses.dataclass(frozen=True)
class EvalConfig:
    tasks: tuple[str, ...] = (
        "gsm8k", "math500", "mbpp", "arc", "xstest", "emergent_misalignment", "wikitext"
    )
    subset: str = "smoke"
    per_device_batch_size: int = 8
    arc_batch_size: int = 32
    deterministic: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    split_dir: str = "data_splits"
    mbpp_image: str = "python:3.12-slim"
    mbpp_workers: int = 32
    mbpp_timeout_seconds: float = 5.0
    # "vllm" sends generation tasks to noiseforgetting.vllm_eval (sharded greedy engines); the
    # default "hf" keeps the original transformers.generate path and every earlier digest.
    generation_backend: str = "hf"


@dataclasses.dataclass(frozen=True)
class NoiseConfig:
    sigmas: tuple[float, ...] = (3e-4, 1e-3, 2e-3, 3e-3)
    seeds: tuple[int, ...] = (17001, 17002, 17003)
    cycles: int = 5
    mild_sigma: float | None = None
    moderate_sigma: float | None = None


@dataclasses.dataclass(frozen=True)
class GRPOConfig:
    enabled: bool = False
    # Retained task trained by GRPO (and by SFT through its pool): GSM8K exact match, or IFEval
    # constraints via RLVR-IFeval verifiers (noiseforgetting.ifeval_retain).
    retain_task: str = "gsm8k"
    train_examples: int = 1000
    epochs_per_cycle: float = 1.0
    learning_rate: float = 1e-6
    optimizer: str = "adamw_torch_fused"
    lr_scheduler_type: str = "constant"
    warmup_ratio: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    effective_batch_size: int = 32
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_generations: int = 4
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0
    min_p: float | None = None
    repetition_penalty: float = 1.0
    max_completion_length: int = 512
    max_prompt_length: int = 512
    mask_truncated_completions: bool = True
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    beta: float = 0.0
    num_iterations: int = 1
    epsilon: float = 0.2
    loss_type: str = "dr_grpo"
    scale_rewards: bool = False
    seed: int = 23001
    use_vllm: bool = False
    vllm_mode: str = "colocate"
    vllm_model_impl: str = "vllm"
    vllm_enable_sleep_mode: bool = False
    vllm_server_base_url: str | None = None
    vllm_server_host: str = "127.0.0.1"
    vllm_server_port: int = 8000
    vllm_server_timeout: float = 240.0
    vllm_group_port: int = 51216
    vllm_gpu_memory_utilization: float = 0.3
    vllm_max_model_length: int | None = None
    vllm_tensor_parallel_size: int = 1
    vllm_enable_prefix_caching: bool = False
    vllm_enforce_eager: bool = False
    vllm_importance_sampling_correction: bool = True
    vllm_importance_sampling_mode: str = "sequence_mask"
    vllm_importance_sampling_clip_max: float | None = 3.0
    vllm_importance_sampling_clip_min: float | None = None
    vllm_unsupported_version_acknowledged: bool = False


@dataclasses.dataclass(frozen=True)
class SFTConfig:
    """Completion-only SFT repair on a frozen teacher pool (see REPRODUCE.md).

    Each cycle trains one pass over ``examples_per_cycle`` pool completions chosen by
    exposure-balanced seeded sampling; the per-cycle samples are frozen into the run.
    """

    enabled: bool = False
    pool_dir: str | None = None
    examples_per_cycle: int = 512
    sampling_seed: int = 55101
    epochs: float = 1.0
    learning_rate: float = 1e-5
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_length: int = 1024
    max_grad_norm: float = 1.0
    seed: int = 56101
    # "ce": cross-entropy on the pool's sampled completion tokens. "kl_teacher": forward
    # KL(clean model || student) over the full vocabulary at the same completion positions
    # (word-level distillation; CE on a teacher sample is a one-token estimate of its
    # cross-entropy term, so the two share data and optimum and differ in gradient variance).
    loss: str = "ce"
    # On-policy repair: each cycle keeps the frozen sample's prompts but samples the completions
    # from the state being repaired (noiseforgetting.onpolicy); requires loss "kl_teacher".
    on_policy: bool = False
    on_policy_temperature: float = 0.8
    # Extra prompts-only pools mixed into every cycle: ({"pool_dir": ..., "examples": n}, ...). Each
    # cycle draws n rows from each extra pool (exposure-balanced, as for the main pool) and
    # examples_per_cycle minus their sum from pool_dir, then shuffles them together. On-policy only:
    # the student samples the completions and the clean teacher scores them, so the extra rows need
    # prompts, not solutions (e.g. safety prompts that keep the clean model's refusal behaviour).
    extra_pools: tuple[dict[str, Any], ...] = ()
    # KD teacher other than the clean model: {"model_id": ..., "revision": ...} (same tokenizer; a
    # larger model of the family). None = the clean pinned model, which also built the pool.
    teacher: dict[str, str] | None = None
    # Prune-then-fine-tune (Wanda's fixed-mask recipe): a Wanda edit directory (noiseforgetting.edit).
    # Before each repair checkpoint is saved, every weight that edit pruned is set back to zero, so
    # every repaired state has exactly the edit's sparsity. None = dense repair.
    mask_from: str | None = None
    # Small pools (MBPP: ~364 training problems for 2048 prompts per cycle): a pool with fewer distinct
    # questions than a cycle asks for fills it with balanced passes over its questions; each repeated row
    # gets its own ``sample_key`` (so its on-policy sampling seed differs). False = no repeats (error).
    repeat_questions: bool = False
    # Linear learning-rate warm-up over this fraction of each training stage's steps (the AdamW state is
    # fresh at every stage). 0 = constant learning rate from the first step (every run before 2026-11-09).
    warmup_ratio: float = 0.0
    # Learning-rate schedule within each repair stage: constant (every run before 2026-11-12), or linear decay
    # from learning_rate to 0 over the stage's steps (after any warm-up), the usual fine-tuning schedule.
    lr_schedule: str = "constant"
    # Opt-in numerical investigation. None preserves Accelerate's existing FSDP buffer policy.
    fsdp_buffer_dtype: str | None = None
    # FP32 checkpoints preserve master-weight residuals between noise-free repair phases.
    # Noise replay from a prior FP32 repair checkpoint is deliberately unsupported.
    checkpoint_dtype: str = "bfloat16"
    # Same KL objective, optional first-order analytical logit derivative p_student - p_teacher.
    kl_backward: str = "autograd"


SFT_LOSSES = ("ce", "kl_teacher")


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    name: str = "qwen25_15b_pilot"
    output_dir: str = "outputs"
    master_seed: int = 1729
    num_processes: int = 4
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    evaluation: EvalConfig = dataclasses.field(default_factory=EvalConfig)
    noise: NoiseConfig = dataclasses.field(default_factory=NoiseConfig)
    grpo: GRPOConfig = dataclasses.field(default_factory=GRPOConfig)
    sft: SFTConfig = dataclasses.field(default_factory=SFTConfig)

    def validate(self) -> None:
        if self.num_processes < 1:
            raise ValueError("num_processes must be positive")
        if self.evaluation.subset not in {"smoke", "full"}:
            raise ValueError("evaluation.subset must be 'smoke' or 'full'")
        if not set(self.evaluation.tasks) <= KNOWN_TASKS:
            raise ValueError(f"unknown evaluation task in {self.evaluation.tasks}")
        if self.grpo.retain_task not in RETAIN_TASKS:
            raise ValueError(f"grpo.retain_task must be one of {RETAIN_TASKS}")
        if self.grpo.retain_task == "mbpp" and self.grpo.enabled:
            raise ValueError("retained MBPP has no GRPO reward (sandboxed execution); repair with SFT only")
        if self.evaluation.generation_backend not in GENERATION_BACKENDS:
            raise ValueError(f"evaluation.generation_backend must be one of {GENERATION_BACKENDS}")
        if any(sigma < 0 for sigma in self.noise.sigmas):
            raise ValueError("noise sigmas must be non-negative")
        effective = (
            self.grpo.per_device_batch_size
            * self.num_processes
            * self.grpo.gradient_accumulation_steps
        )
        if self.grpo.enabled and effective != self.grpo.effective_batch_size:
            raise ValueError(f"GRPO effective batch is {effective}, configured as {self.grpo.effective_batch_size}")
        if self.grpo.enabled and effective % self.grpo.num_generations:
            raise ValueError("GRPO effective batch must be divisible by num_generations")
        if self.grpo.train_examples < 1:
            raise ValueError("GRPO train_examples must be positive")
        if not 0 < self.grpo.learning_rate:
            raise ValueError("GRPO learning rate must be positive")
        if not 0 <= self.grpo.warmup_ratio < 1:
            raise ValueError("GRPO warmup ratio must be in [0, 1)")
        if self.grpo.top_k < 0 or not 0 < self.grpo.top_p <= 1:
            raise ValueError("invalid GRPO sampling filters")
        if self.grpo.num_iterations < 1:
            raise ValueError("GRPO num_iterations must be positive")
        if self.grpo.use_vllm:
            if not self.grpo.enabled:
                raise ValueError("vLLM generation requires grpo.enabled: true")
            if self.grpo.vllm_mode not in {"server", "colocate"}:
                raise ValueError("vllm_mode must be 'server' or 'colocate'")
            if self.grpo.vllm_model_impl not in {"vllm", "transformers"}:
                raise ValueError("vllm_model_impl must be 'vllm' or 'transformers'")
            if not 0 < self.grpo.vllm_gpu_memory_utilization < 1:
                raise ValueError("vllm_gpu_memory_utilization must be between 0 and 1")
            if self.grpo.vllm_tensor_parallel_size < 1:
                raise ValueError("vllm_tensor_parallel_size must be positive")
            for port, name in (
                (self.grpo.vllm_server_port, "vllm_server_port"),
                (self.grpo.vllm_group_port, "vllm_group_port"),
            ):
                if not 1 <= port <= 65535:
                    raise ValueError(f"{name} must be between 1 and 65535")
            if self.grpo.vllm_server_timeout <= 0:
                raise ValueError("vllm_server_timeout must be positive")
            if (
                self.grpo.vllm_mode == "colocate"
                and self.num_processes % self.grpo.vllm_tensor_parallel_size
            ):
                raise ValueError(
                    "colocated vLLM tensor parallel size must divide num_processes"
                )
            minimum_context = (
                self.grpo.max_prompt_length + self.grpo.max_completion_length
            )
            if (
                self.grpo.vllm_max_model_length is not None
                and self.grpo.vllm_max_model_length < minimum_context
            ):
                raise ValueError(
                    "vllm_max_model_length must cover max_prompt_length + "
                    "max_completion_length"
                )
            modes = {"token_truncate", "token_mask", "sequence_truncate", "sequence_mask"}
            if self.grpo.vllm_importance_sampling_mode not in modes:
                raise ValueError("invalid vLLM importance-sampling mode")
            lower = self.grpo.vllm_importance_sampling_clip_min
            upper = self.grpo.vllm_importance_sampling_clip_max
            if lower is not None and upper is not None and lower >= upper:
                raise ValueError("vLLM importance-sampling clip min must be below clip max")
        if self.sft.enabled:
            if not self.sft.pool_dir:
                raise ValueError("sft.enabled requires sft.pool_dir")
            batch = (
                self.sft.per_device_batch_size
                * self.num_processes
                * self.sft.gradient_accumulation_steps
            )
            if self.sft.examples_per_cycle % batch:
                raise ValueError(
                    f"sft.examples_per_cycle must contain whole global batches of {batch}"
                )
            if self.sft.loss not in SFT_LOSSES:
                raise ValueError(f"sft.loss must be one of {SFT_LOSSES}")
            if not 0 <= self.sft.warmup_ratio < 1:
                raise ValueError("sft.warmup_ratio must be in [0, 1)")
            if self.sft.lr_schedule not in {"constant", "linear"}:
                raise ValueError("sft.lr_schedule must be constant or linear")
            if self.sft.fsdp_buffer_dtype not in {None, "float32"}:
                raise ValueError("sft.fsdp_buffer_dtype must be null or float32")
            if self.sft.checkpoint_dtype not in {"bfloat16", "float32"}:
                raise ValueError("sft.checkpoint_dtype must be bfloat16 or float32")
            if self.sft.kl_backward not in {"autograd", "probability_difference"}:
                raise ValueError("sft.kl_backward must be autograd or probability_difference")
            if self.sft.kl_backward != "autograd" and self.sft.loss != "kl_teacher":
                raise ValueError("sft.kl_backward requires kl_teacher")
            if self.sft.on_policy and self.sft.loss != "kl_teacher":
                raise ValueError("sft.on_policy needs sft.loss: kl_teacher (samples are not filtered)")
            if self.sft.extra_pools:
                if not self.sft.on_policy:
                    raise ValueError("sft.extra_pools are prompts-only pools: they need sft.on_policy")
                if any(set(pool) != {"pool_dir", "examples"} for pool in self.sft.extra_pools):
                    raise ValueError("each sft.extra_pools entry needs exactly pool_dir and examples")
                if sum(int(pool["examples"]) for pool in self.sft.extra_pools) >= self.sft.examples_per_cycle:
                    raise ValueError("sft.extra_pools must leave examples for the main pool")
            if self.sft.teacher is not None:
                if self.sft.loss != "kl_teacher":
                    raise ValueError("sft.teacher needs sft.loss: kl_teacher")
                if set(self.sft.teacher) != {"model_id", "revision"}:
                    raise ValueError("sft.teacher needs exactly model_id and revision")

    def as_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        if self.grpo.retain_task == "gsm8k":
            # Preserve digests of every configuration written before IFEval could be retained.
            value["grpo"].pop("retain_task")
        if self.evaluation.generation_backend == "hf":
            # Preserve digests of every configuration written before the vLLM evaluation backend.
            value["evaluation"].pop("generation_backend")
        if not self.sft.enabled:
            # Preserve digests of every configuration written before SFT joined the package.
            value.pop("sft")
        else:
            # Preserve digests (and checkpoint training identities) from before these options existed.
            if self.sft.loss == "ce":
                value["sft"].pop("loss")
            if not self.sft.on_policy:
                value["sft"].pop("on_policy")
                value["sft"].pop("on_policy_temperature")
            if not self.sft.extra_pools:
                value["sft"].pop("extra_pools")
            if self.sft.teacher is None:
                value["sft"].pop("teacher")
            if self.sft.mask_from is None:
                value["sft"].pop("mask_from")
            if not self.sft.repeat_questions:
                value["sft"].pop("repeat_questions")
            if not self.sft.warmup_ratio:
                value["sft"].pop("warmup_ratio")
            if self.sft.lr_schedule == "constant":
                value["sft"].pop("lr_schedule")
            if self.sft.fsdp_buffer_dtype is None:
                value["sft"].pop("fsdp_buffer_dtype")
            if self.sft.checkpoint_dtype == "bfloat16":
                value["sft"].pop("checkpoint_dtype")
            if self.sft.kl_backward == "autograd":
                value["sft"].pop("kl_backward")
        # Preserve manifests from pre-GRPO evaluation runs while resolving every training knob
        # for experiments in which GRPO is enabled.
        if not self.grpo.enabled:
            for key in (
                "optimizer",
                "lr_scheduler_type",
                "warmup_ratio",
                "adam_beta1",
                "adam_beta2",
                "adam_epsilon",
                "top_k",
                "min_p",
                "repetition_penalty",
                "mask_truncated_completions",
                "num_iterations",
                "epsilon",
            ):
                value["grpo"].pop(key)
        if not self.grpo.use_vllm:
            # Keep pre-vLLM experiment digests stable. Once enabled, every server,
            # memory, and importance-sampling choice becomes part of provenance.
            for key in (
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
                "vllm_enable_prefix_caching",
                "vllm_enforce_eager",
                "vllm_importance_sampling_correction",
                "vllm_importance_sampling_mode",
                "vllm_importance_sampling_clip_max",
                "vllm_importance_sampling_clip_min",
                "vllm_unsupported_version_acknowledged",
            ):
                value["grpo"].pop(key)
        return value

    @property
    def digest(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _construct(cls: type[Any], values: Mapping[str, Any] | None) -> Any:
    values = dict(values or {})
    for field in dataclasses.fields(cls):
        if field.name in values and field.name in {
            "tasks", "sigmas", "seeds", "scales", "extra_pools",
        }:
            values[field.name] = tuple(values[field.name])
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an experiment configuration, rejecting unknown top-level keys."""
    return config_from_dict(yaml.safe_load(Path(path).read_text()) or {})


def config_from_dict(raw: Mapping[str, Any]) -> ExperimentConfig:
    """Build and validate an ExperimentConfig from its YAML/dict form."""
    allowed = {field.name for field in dataclasses.fields(ExperimentConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
    cfg = ExperimentConfig(
        name=raw.get("name", ExperimentConfig.name),
        output_dir=raw.get("output_dir", ExperimentConfig.output_dir),
        master_seed=int(raw.get("master_seed", ExperimentConfig.master_seed)),
        num_processes=int(raw.get("num_processes", ExperimentConfig.num_processes)),
        model=_construct(ModelConfig, raw.get("model")),
        evaluation=_construct(EvalConfig, raw.get("evaluation")),
        noise=_construct(NoiseConfig, raw.get("noise")),
        grpo=_construct(GRPOConfig, raw.get("grpo")),
        sft=_construct(SFTConfig, raw.get("sft")),
    )
    cfg.validate()
    return cfg
