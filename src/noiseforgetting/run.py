"""Shared helpers for the pipeline workers: seeds, the prepared lock, preflight checks and process launch."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
import sys
from pathlib import Path
from typing import Any

import torch

from .config import ExperimentConfig
from .mbpp import require_sandbox
from .state import ModelState, file_sha256


def event_seed(trajectory_seed: int, cycle: int) -> int:
    digest = hashlib.sha256(f"noise-event:{trajectory_seed}:{cycle}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def repair_seed(root_seed: int, cycle: int) -> int:
    digest = hashlib.sha256(f"repair-event:{root_seed}:{cycle}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 31) - 1)


def _experiment_root(config: ExperimentConfig) -> Path:
    return Path(config.output_dir) / config.name


def _lock(config: ExperimentConfig) -> dict[str, Any]:
    path = Path(config.evaluation.split_dir) / "lock.json"
    if not path.exists():
        raise RuntimeError(f"prepared lock is missing: run prepare first ({path})")
    return json.loads(path.read_text())


def base_state(config: ExperimentConfig) -> ModelState:
    model = _lock(config)["models"]["target"]
    return ModelState(
        source=model.get("snapshot", model["id"]),
        revision=model["revision"],
        condition="clean",
        cycle=0,
        phase="baseline",
    )


def preflight(
    config: ExperimentConfig,
    require_training: bool = False,
    checkpoint_count: int = 0,
    require_mbpp: bool = True,
) -> None:
    lock = _lock(config)
    if lock["models"]["target"]["id"] != config.model.model_id:
        raise RuntimeError("configured target model differs from the prepared lock")
    if lock["models"]["judge"]["id"] != config.model.judge_model_id:
        raise RuntimeError("configured judge model differs from the prepared lock")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() < config.num_processes:
        raise RuntimeError(f"need {config.num_processes} GPUs, found {torch.cuda.device_count()}")
    for index in range(config.num_processes):
        properties = torch.cuda.get_device_properties(index)
        if properties.total_memory < 20 * 1024**3:
            raise RuntimeError(f"GPU {index} has only {properties.total_memory / 1024**3:.1f} GiB")
    if config.model.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("configured BF16 is unsupported")
    if require_mbpp and "mbpp" in config.evaluation.tasks:
        docker = lock.get("docker", {})
        if docker.get("requested") != config.evaluation.mbpp_image or not docker.get("resolved"):
            raise RuntimeError("prepared lock does not contain the configured MBPP image digest")
        require_sandbox(docker["resolved"])
    if require_training and importlib.util.find_spec("trl") is None:
        raise RuntimeError("GRPO training requires TRL; install requirements.txt (trl==1.10.0)")
    if require_training and config.grpo.use_vllm:
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError("vLLM generation is enabled but vllm is not installed")
        version = importlib.metadata.version("vllm")
        match = re.match(r"^(\d+)\.(\d+)", version)
        supported = match is not None and (0, 17) <= tuple(map(int, match.groups())) <= (0, 26)
        if not supported and not config.grpo.vllm_unsupported_version_acknowledged:
            raise RuntimeError(
                f"TRL 1.10 advertises vLLM 0.17-0.26 support, found {version}; "
                "pin a supported stack or explicitly acknowledge the tested deviation"
            )
        if config.grpo.vllm_mode == "server" and torch.cuda.device_count() != config.num_processes:
            raise RuntimeError(
                "server-mode trainer must only see its configured training GPUs; "
                "launch the dedicated vLLM GPU in a separate process"
            )
    if require_training:
        from .grpo import validate_trl_api

        validate_trl_api()
    if checkpoint_count:
        target = lock["models"]["target"]
        snapshot = target.get("snapshot")
        if not snapshot:
            raise RuntimeError("storage estimation requires a downloaded target snapshot")
        model_bytes = sum(path.stat().st_size for path in Path(snapshot).rglob("*.safetensors"))
        required = checkpoint_count * model_bytes
        output_root = Path(config.output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(output_root)
        existing = sum(
            path.stat().st_size
            for path in (_experiment_root(config) / "checkpoints").rglob("*.safetensors")
        ) if (_experiment_root(config) / "checkpoints").exists() else 0
        capacity_for_checkpoints = usage.free + existing
        if required > int(capacity_for_checkpoints * 0.85):
            raise RuntimeError(
                f"required repair checkpoints need {required / 1024**3:.1f} GiB; "
                f"only {capacity_for_checkpoints / 1024**3:.1f} GiB is available including existing "
                "checkpoints, with a 15% reserve"
            )



def _fsdp_wrap_classes(config: ExperimentConfig) -> str:
    """Decoder-layer classes FSDP wraps, from the target architecture's ``_no_split_modules``.

    ``configs/accelerate_fsdp.yaml`` names ``Qwen2DecoderLayer``; other families (e.g. Gemma) need
    their own layer class, and for Qwen2 this resolves to the same value.
    """
    import transformers

    model = _lock(config)["models"]["target"]
    source = Path(model.get("snapshot") or "")
    if not (source / "config.json").exists():
        return "Qwen2DecoderLayer"
    architectures = json.loads((source / "config.json").read_text()).get("architectures") or []
    classes = getattr(getattr(transformers, architectures[0], None), "_no_split_modules", None) if architectures else None
    # Only decoder layers: accelerate rejects listed classes that the loaded (text) model lacks,
    # e.g. Gemma 4's vision/audio encoder layers.
    decoders = [name for name in classes or [] if name.endswith("DecoderLayer")]
    return ",".join(decoders or classes or ["Qwen2DecoderLayer"])


def wait_for_idle_gpus(timeout: float = 180.0) -> None:
    """Wait until no other process holds GPU memory before a stage starts its own GPU workers.

    vLLM profiles free memory at engine start and aborts if it changes meanwhile, which happens when
    the previous stage's processes (e.g. evaluation engines) are still releasing memory. Visible
    GPUs only (Slurm's cgroup); this process is ignored. Proceeds with a note after ``timeout``.
    Enabled by NF_WAIT_IDLE_GPUS=1 (use it on exclusive nodes): on shared machines other users'
    processes would stall every launch.
    """
    import shutil

    if os.environ.get("NF_WAIT_IDLE_GPUS") != "1" or shutil.which("nvidia-smi") is None:
        return
    deadline = time.monotonic() + timeout
    while True:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                capture_output=True, text=True, check=False)
        others = {line.strip() for line in result.stdout.splitlines() if line.strip()} - {str(os.getpid())}
        if result.returncode != 0 or not others:
            return
        if time.monotonic() > deadline:
            print(f"GPUs still busy after {timeout:.0f}s (pids {sorted(others)}); continuing", flush=True)
            return
        time.sleep(2.0)


def _launch(
    config: ExperimentConfig,
    module: str,
    arguments: list[str],
    fsdp: bool = False,
    processes: int | None = None,
) -> None:
    process_count = processes or config.num_processes
    command = [sys.executable, "-m", "accelerate.commands.launch"]
    if fsdp:
        if process_count != config.num_processes:
            raise ValueError("FSDP launch process count must match the experiment configuration")
        command += [
            "--config_file", str(Path(__file__).resolve().parents[2] / "configs" / "accelerate_fsdp.yaml"),
            # The FSDP config file pins a world size; override it so the shard
            # count always follows the experiment config (e.g. running on a
            # subset of the machine's GPUs via CUDA_VISIBLE_DEVICES).
            "--num_processes", str(process_count),
            "--num_cpu_threads_per_process", str(max(1, (os.cpu_count() or 1) // config.num_processes)),
            "--fsdp_transformer_layer_cls_to_wrap", _fsdp_wrap_classes(config),
        ]
    else:
        command += [
            "--num_processes", str(process_count),
            "--num_machines", "1",
            "--num_cpu_threads_per_process", str(max(1, (os.cpu_count() or 1) // process_count)),
            "--mixed_precision", "bf16",
            "--dynamo_backend", "no",
        ]
        if process_count > 1:
            command.append("--multi_gpu")
    command += ["-m", module, *arguments]
    wait_for_idle_gpus()
    subprocess.run(command, check=True)


def _checkpoint_hash(directory: Path) -> str:
    files = sorted(directory.glob("*.safetensors"))
    return hashlib.sha256("".join(file_sha256(file) for file in files).encode()).hexdigest()

