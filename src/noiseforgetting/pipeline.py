"""Run, resume and extend experiment trajectories in the standard layout (REPRODUCE.md).

The orchestrator never trains or evaluates in-process: GRPO/SFT stages and evaluations
run as ``accelerate launch`` workers. Everything
is idempotent. A re-run re-derives each state from the start state, reuses completed
checkpoints whose training identity matches, and launches only missing work.
"""

from __future__ import annotations

import dataclasses
import getpass
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from .config import DEFAULT_JUDGE_MODEL_ID, KNOWN_TASKS, ExperimentConfig
from .experiment import Arm, ExperimentSpec, Layout, Trajectory, read_state
from .provenance import code_version, save_patch
from .run import _checkpoint_hash, _launch, base_state, event_seed, preflight, repair_seed
from .sft_data import derived_seed, freeze_cycle_samples
from .state import ModelState, NoiseEvent, file_sha256, read_jsonl, write_json_atomic

TRAINING_STAGES = ("sft", "grpo")


# --------------------------------------------------------------------------- provenance

def record_invocation(spec: ExperimentSpec, layout: Layout, command: str) -> None:
    """Freeze the spec version and code patch, and append one line to invocations.jsonl."""
    spec_copy = layout.specs / f"{spec.sha[:12]}.yaml"
    if not spec_copy.exists():
        spec_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(spec.path, spec_copy)
    patch = save_patch(layout.code)
    record = {
        "unix": time.time(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": command,
        "argv": sys.argv, "spec_path": str(spec.path), "spec_sha256": spec.sha,
        "code": code_version(), "patch": str(patch) if patch else None,
        "host": socket.gethostname(), "user": getpass.getuser(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with layout.invocations.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    write_json_atomic(layout.root / "experiment.json", {
        "name": spec.name, "description": spec.description, "deviations": list(spec.deviations),
        "spec_repo_path": str(spec.path), "latest_spec": str(spec_copy),
        "output_root": str(spec.output_root), "updated_unix": time.time(),
    })


def arm_config_path(spec: ExperimentSpec, layout: Layout, arm: Arm) -> tuple[Path, ExperimentConfig]:
    """Write the arm's resolved worker config (content-addressed, never overwritten)."""
    config = spec.arm_config(arm)
    path = layout.configs / f"{arm.name}-{config.digest[:12]}.yaml"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config.as_dict(), sort_keys=True))
    return path, config


# --------------------------------------------------------------------------- states

def resolve_start(spec: ExperimentSpec) -> ModelState:
    """The shared cycle-0 state: the pinned base model, or a state of another run."""
    start = spec.start
    if start == "base":
        return base_state(spec.config)
    if not isinstance(start, dict):
        raise ValueError("pipeline.start must be 'base' or a mapping")
    if "state_dir" in start:
        directory = Path(start["state_dir"])
    else:
        root = Path(start.get("output_root", spec.output_root)) / start["run"]
        directory = (
            root / "start" if start["state"] == "start"
            else root / "trajectories" / start["trajectory"] / "states" / start["state"]
        )
    state = read_state(directory)
    # reuse_cycle_seeds: an explicit opt-in (recovery attacks only) to run cycles at or before the start's
    # own, so a later start gets the same per-cycle samples and seeds as every other start of the attack.
    if state.cycle >= spec.first_cycle and not start.get("reuse_cycle_seeds"):
        raise ValueError(
            f"start state is at cycle {state.cycle}; set pipeline.first_cycle > {state.cycle} "
            "so noise, GRPO and SFT seeds are not reused from the parent trajectory"
        )
    return state


def write_state(directory: Path, state: ModelState) -> None:
    value = {**state.as_dict(), "state_id": state.state_id}
    path = directory / "state.json"
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(
                f"{path} holds a different state; the spec changed something that defines "
                "this trajectory (noise, seeds, training settings, start). Use a new experiment."
            )
        return
    write_json_atomic(path, value)


def weights_available(state: ModelState) -> bool:
    return any(Path(state.source).glob("*.safetensors"))


def _manifest_hash(manifest: dict[str, Any]) -> str:
    """Checkpoint hash from recorded file digests; equals run._checkpoint_hash on the files."""
    weights = manifest["weights"]
    return hashlib.sha256("".join(weights[name] for name in sorted(weights)).encode()).hexdigest()


def training_identity(
    config: dict[str, Any], stage: str, input_state_id: str, seed: int, sample_sha256: str | None
) -> dict[str, Any]:
    """What must match for a saved checkpoint to be reused for a training stage."""
    return json.loads(json.dumps({
        "stage": stage,
        "input_state_id": input_state_id,
        "seed": seed,
        "sample_sha256": sample_sha256,
        "model": {k: v for k, v in config["model"].items() if not k.startswith("judge")},
        "settings": config[stage],
        "num_processes": config["num_processes"],
        "system_prompt": config["evaluation"]["system_prompt"],
        "split_dir": config["evaluation"]["split_dir"],
    }))


def _train(
    layout: Layout, trajectory: Trajectory, config_path: Path, config: ExperimentConfig,
    current: ModelState, cycle: int, stage: str,
) -> ModelState:
    directory = layout.checkpoint(trajectory.id, cycle, stage)
    seed = repair_seed(config.grpo.seed, cycle) if stage == "grpo" else derived_seed(config.sft.seed, cycle)
    sample = layout.sft_sample(cycle) if stage == "sft" else None
    if sample is not None and config.sft.on_policy:
        # Same prompts as the frozen sample; completions drawn from the state being repaired.
        on_policy = layout.trajectory(trajectory.id) / "onpolicy_samples" / f"cycle_{cycle:03d}.json"
        if not (directory / "checkpoint_manifest.json").exists():
            from .onpolicy import sample as sample_on_policy

            print(f"[{trajectory.id}] on-policy sampling for sft cycle {cycle}", flush=True)
            on_policy.parent.mkdir(parents=True, exist_ok=True)
            sample_on_policy(config_path, config, current, sample, on_policy,
                             derived_seed(config.sft.seed, "onpolicy", cycle))
        sample = on_policy
    expected = training_identity(
        config.as_dict(), stage, current.state_id, seed, file_sha256(sample) if sample else None
    )
    manifest_path = directory / "checkpoint_manifest.json"
    fresh = not manifest_path.exists()
    if fresh:
        if directory.exists() and any(directory.iterdir()):
            failed = directory.parent / "_failed" / f"{directory.name}-{int(time.time())}"
            failed.parent.mkdir(parents=True, exist_ok=True)
            directory.rename(failed)
            print(f"moved incomplete training attempt to {failed}", flush=True)
        if current.checkpoint_hash and _checkpoint_hash(Path(current.source)) != current.checkpoint_hash:
            raise RuntimeError(f"input checkpoint weights changed: {current.source}")
        state_file = directory.parent / "_inputs" / f"{current.state_id}.json"
        write_json_atomic(state_file, {**current.as_dict(), "state_id": current.state_id})
        arguments = ["--config", str(config_path), "--state", str(state_file),
                     "--output", str(directory), "--seed", str(seed)]
        if stage == "sft":
            arguments += ["--sample", str(sample)]
        print(f"[{trajectory.id}] training {stage} cycle {cycle}", flush=True)
        _launch(config, f"noiseforgetting.{stage}", arguments, fsdp=True)
        if not manifest_path.exists():
            raise RuntimeError(f"{stage} exited without a checkpoint manifest: {directory}")
    manifest = json.loads(manifest_path.read_text())
    found = training_identity(
        manifest["config"], manifest.get("stage", "grpo"), manifest["input_state"]["state_id"],
        manifest["cycle_seed"], manifest.get("sample_sha256"),
    )
    if found != expected:
        differing = sorted(key for key in expected if expected[key] != found.get(key))
        raise RuntimeError(f"checkpoint {directory} was trained differently ({differing}); use a new experiment")
    checkpoint_hash = _manifest_hash(manifest)
    if fresh and _checkpoint_hash(directory) != checkpoint_hash:
        raise RuntimeError(f"saved weights do not match their manifest: {directory}")
    return ModelState(
        source=str(directory.resolve()), revision=None, condition=trajectory.id, cycle=cycle,
        phase=f"after_{stage}", parent_state_id=current.state_id, checkpoint_hash=checkpoint_hash,
    )


def _noise(spec: ExperimentSpec, trajectory: Trajectory, current: ModelState, cycle: int) -> ModelState:
    sigma = spec.sigma(trajectory.arm)
    assert sigma is not None and trajectory.noise_seed is not None
    event = NoiseEvent(sigma=sigma, seed=event_seed(trajectory.noise_seed, cycle))
    return ModelState(
        source=current.source, revision=current.revision, condition=trajectory.id, cycle=cycle,
        phase="after_noise", noise_events=current.noise_events + (event,),
        parent_state_id=current.state_id, checkpoint_hash=current.checkpoint_hash,
    )


# --------------------------------------------------------------------------- evaluation

def pending_tasks(
    config: ExperimentConfig, state_dir: Path, tasks: tuple[str, ...], limit: int | None
) -> list[str]:
    from .evaluate import _completed_or_pending, task_identity

    state = read_state(state_dir)
    lock = json.loads((Path(config.evaluation.split_dir) / "lock.json").read_text())
    return [
        task for task in tasks
        if _completed_or_pending(state_dir / "evals" / task, task_identity(task, config, lock, state, limit))
    ]


def evaluate_state_dir(
    config_path: Path, config: ExperimentConfig, state_dir: Path,
    tasks: tuple[str, ...], limit: int | None, need_weights: bool = True,
) -> list[str]:
    """Evaluate missing tasks for one state directory; return the tasks launched.

    ``need_weights=False`` (monitor evaluations) skips the weights.json displacement pass.
    """
    unknown = set(tasks) - KNOWN_TASKS
    if unknown:
        raise ValueError(f"unknown tasks {sorted(unknown)}; known: {sorted(KNOWN_TASKS)}")
    pending = pending_tasks(config, state_dir, tasks, limit)
    weights_missing = need_weights and not (state_dir / "weights.json").exists()
    if not pending and not weights_missing:
        return []
    state = read_state(state_dir)
    if not weights_available(state):
        raise RuntimeError(f"weights for {state_dir} were pruned or moved: {state.source}")
    print(f"evaluating {state_dir} on {pending or ['(weights.json only)']}", flush=True)
    generation: list[str] = []
    if config.evaluation.generation_backend == "vllm":
        from .vllm_eval import evaluate_generation_tasks, is_generation_task

        generation = [task for task in pending if is_generation_task(task)]
    # Likelihood tasks and weights.json stay on the HF/accelerate path.
    hf_tasks = [task for task in pending if task not in generation]
    if hf_tasks or weights_missing:
        arguments = ["--config", str(config_path), "--state", str(state_dir / "state.json"),
                     "--output", str(state_dir), "--per-task", "--tasks", *hf_tasks]
        if limit:
            arguments += ["--limit", str(limit)]
        _launch(config, "noiseforgetting.evaluate", arguments)
    if generation:
        evaluate_generation_tasks(config_path, config, state_dir, generation, limit)
    return pending


# --------------------------------------------------------------------------- checkpoints

def _prune(layout: Layout, trajectory: Trajectory, rows: list[dict[str, Any]]) -> None:
    """keep: evaluated -> drop weights not backing a scheduled evaluation or the latest checkpoint.

    Manifests, logs and state specs are kept, so lineage and hashes remain auditable; a
    pruned state can no longer be evaluated on new tasks.
    """
    checkpoints = [row["checkpoint"] for row in rows if row["checkpoint"]]
    keep = {row["source"] for row in rows if row["eval_scheduled"]} | set(checkpoints[-1:])
    for checkpoint in checkpoints:
        directory = Path(checkpoint)
        weights = list(directory.glob("*.safetensors"))
        if str(directory.resolve()) in keep or not weights:
            continue
        for path in weights:
            path.unlink()
        write_json_atomic(directory / "pruned.json", {
            "pruned_unix": time.time(), "policy": "checkpoints.keep=evaluated",
            "files": [path.name for path in weights],
        })
        print(f"[{trajectory.id}] pruned weights of {directory.name}", flush=True)


# --------------------------------------------------------------------------- orchestration

def _prepare_sft_samples(spec: ExperimentSpec, layout: Layout, trajectories: list[Trajectory]) -> None:
    if not any("sft" in trajectory.arm.stages for trajectory in trajectories):
        return
    for trajectory in trajectories:
        fixed = {"pool_dir", "examples_per_cycle", "sampling_seed", "extra_pools"} & set(trajectory.arm.sft)
        if fixed:
            raise ValueError(f"arm {trajectory.arm.name} overrides {sorted(fixed)}; SFT samples are shared")
    settings = spec.config.sft
    if not settings.pool_dir:
        raise ValueError("SFT arms need sft.pool_dir")
    marker = Path(settings.pool_dir) / "complete.json"
    pool_task = json.loads(marker.read_text()).get("task", "gsm8k") if marker.exists() else None
    # Off-target reference data ("general", recovery tests) trains no retained task. The MBPP reference
    # pool (recovery/unlearning data) is exempt too; only the MBPP-retained cell retains MBPP, from a
    # clean-teacher pool (not a reference pool).
    retain = spec.config.grpo.retain_task
    reference = bool(json.loads(marker.read_text()).get("reference")) if marker.exists() else False
    if pool_task not in {None, "general", "mbpp"} and pool_task != retain:
        raise RuntimeError(f"SFT pool {settings.pool_dir} trains {pool_task}, but the retained task is {retain}")
    if retain == "mbpp" and (pool_task != "mbpp" or reference):
        raise RuntimeError(f"retained MBPP needs a clean-teacher MBPP pool; {settings.pool_dir} is not one")
    # Reference pools (recovery tests) hold dataset solutions, not scorer-filtered teacher samples.
    if pool_task == "gsm8k" and not json.loads(marker.read_text()).get("reference"):
        from .tasks import GSM8K_LEGACY_SCORING_VERSION, GSM8K_SCORING_VERSION

        scoring = json.loads(marker.read_text())["spec"]["filters"].get("gsm8k_scoring",
                                                                       GSM8K_LEGACY_SCORING_VERSION)
        if scoring != GSM8K_SCORING_VERSION:
            raise RuntimeError(f"SFT pool {settings.pool_dir} was filtered with {scoring}; evaluation and the "
                               f"GRPO reward use {GSM8K_SCORING_VERSION}. Rebuild the pool in a new dir.")
    # Extra pools are on-policy only (config check), so only their prompts are used: a prompts-only pool
    # (safety prompts) or a full pool of another task (the joint GSM8K + MBPP cell).
    for pool in settings.extra_pools:
        if not (Path(pool["pool_dir"]) / "complete.json").exists():
            raise RuntimeError(f"sft.extra_pools entry {pool['pool_dir']} is not a complete pool")
    freeze_cycle_samples(settings.pool_dir, settings.examples_per_cycle, spec.last_cycle,
                         settings.sampling_seed, layout.sft_samples, settings.extra_pools,
                         settings.repeat_questions)


def _check_heldout(spec: ExperimentSpec, layout: Layout, trajectories: list[Trajectory]) -> None:
    """The retained task's held-out split must never contain training questions (GRPO or SFT)."""
    split_dir = Path(spec.config.evaluation.split_dir)
    retain = spec.config.grpo.retain_task
    if not (split_dir / f"{retain}_heldout.json").exists():
        if retain != "gsm8k":
            raise RuntimeError(f"{retain}_heldout.json is missing from {split_dir}; run exp prepare")
        return
    heldout = set(json.loads((split_dir / f"{retain}_heldout.json").read_text())["full"])
    grpo = [trajectory for trajectory in trajectories if spec.arm_config(trajectory.arm).grpo.enabled]
    if grpo:
        train = json.loads((split_dir / f"{retain}_train.json").read_text())["full"]
        for trajectory in grpo:
            if heldout & set(train[: spec.arm_config(trajectory.arm).grpo.train_examples]):
                raise RuntimeError(f"{trajectory.id}: GRPO training rows overlap {retain}_heldout")
    if not any("sft" in trajectory.arm.stages for trajectory in trajectories):
        return
    # Each pool's rows against its own task's held-out split (main pool: the retained task; an extra
    # pool: its task's, e.g. MBPP rows of the joint cell against mbpp_heldout; safety prompts have none).
    # Reference pools (recovery tests) index another dataset unless they say otherwise; they exclude
    # held-out prompts by text when built, so an index comparison would be meaningless.
    checks: dict[str | None, tuple[str, set[int]]] = {}
    pools = [(None, spec.config.sft.pool_dir, retain)] + [
        (Path(pool["pool_dir"]).name, pool["pool_dir"], None) for pool in spec.config.sft.extra_pools]
    for name, pool_dir, task in pools:
        marker = Path(pool_dir or "") / "complete.json"
        summary = json.loads(marker.read_text()) if marker.is_file() else {}
        task = task or summary.get("task")
        path = split_dir / f"{task}_heldout.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if summary.get("index_dataset") in {None, record.get("dataset_id")}:
            checks[name] = (task, set(record["full"]))
    for cycle in range(spec.first_cycle, spec.last_cycle + 1):
        rows = json.loads(layout.sft_sample(cycle).read_text())["rows"]
        for name, (task, indices) in checks.items():
            if indices & {row["source_row_index"] for row in rows if row.get("extra_pool") == name}:
                raise RuntimeError(f"SFT sample for cycle {cycle} overlaps {task}_heldout")


def _check_disk(spec: ExperimentSpec, layout: Layout, trajectories: list[Trajectory]) -> None:
    snapshot = json.loads((Path(spec.config.evaluation.split_dir) / "lock.json").read_text())
    snapshot = snapshot["models"]["target"].get("snapshot")
    if not snapshot:
        return
    model_bytes = sum(path.stat().st_size for path in Path(snapshot).glob("*.safetensors"))
    needed = 0
    for trajectory in trajectories:
        config = spec.arm_config(trajectory.arm)
        # FP32 checkpoints (sft.checkpoint_dtype) are twice the size of the usual BF16 snapshot.
        sft_bytes = model_bytes * (2 if config.sft.checkpoint_dtype == "float32" else 1)
        for step in spec.steps(trajectory):
            if step.stage in TRAINING_STAGES and not (
                layout.checkpoint(trajectory.id, step.cycle, step.stage) / "checkpoint_manifest.json"
            ).exists():
                needed += (sft_bytes if step.stage == "sft" else model_bytes) if (
                    spec.keep_checkpoints == "all" or step.evaluate) else 0
        needed += sft_bytes if "sft" in trajectory.arm.stages else model_bytes  # live latest checkpoint
    layout.root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(layout.root).free
    if os.environ.get("NF_DISK_FREE_GB"):
        # Quota-managed filesystems (e.g. Lustre) report the whole filesystem to df; set
        # NF_DISK_FREE_GB to the quota headroom instead.
        free = min(free, int(float(os.environ["NF_DISK_FREE_GB"]) * 1024**3))
    print(f"checkpoint budget: up to {needed / 1024**3:.0f} GiB of {free / 1024**3:.0f} GiB free", flush=True)
    if needed > 0.85 * free:
        raise RuntimeError("not enough disk for the planned checkpoints with a 15% reserve; "
                           "use checkpoints.keep: evaluated, fewer cycles, or another output_root")


def run_trajectory(
    spec: ExperimentSpec, layout: Layout, trajectory: Trajectory, start: ModelState,
    until_cycle: int | None = None,
) -> None:
    config_path, config = arm_config_path(spec, layout, trajectory.arm)
    ledger = layout.trajectory(trajectory.id) / "trajectory.json"
    previous = json.loads(ledger.read_text())["states"] if ledger.exists() else []
    current = start
    rows: list[dict[str, Any]] = []
    for step in spec.steps(trajectory):
        if until_cycle is not None and step.cycle > until_cycle:
            break
        if step.stage == "noise":
            current = _noise(spec, trajectory, current, step.cycle)
            checkpoint = None
        else:
            current = _train(layout, trajectory, config_path, config, current, step.cycle, step.stage)
            checkpoint = current.source
        directory = layout.state(trajectory.id, step.name)
        write_state(directory, current)
        rows.append({
            "name": step.name, "cycle": step.cycle, "stage": step.stage,
            "state_id": current.state_id, "parent_state_id": current.parent_state_id,
            "source": current.source, "checkpoint": checkpoint,
            "noise_events_since_checkpoint": len(current.noise_events),
            "eval_scheduled": step.evaluate,
        })
        write_json_atomic(layout.trajectory(trajectory.id) / "trajectory.json", {
            "trajectory": trajectory.id, "arm": trajectory.arm.name,
            "stages": list(trajectory.arm.stages), "noise_seed": trajectory.noise_seed,
            "noise_sigma": spec.sigma(trajectory.arm) if trajectory.arm.has_noise else None,
            "start_state_id": start.state_id, "first_cycle": spec.first_cycle,
            "planned_last_cycle": spec.last_cycle, "config": str(config_path),
            "keep_checkpoints": spec.keep_checkpoints, "updated_unix": time.time(),
            # A shorter re-run (--until-cycle) never drops states recorded by a longer one.
            "states": rows + previous[len(rows):],
        })
        if checkpoint and spec.keep_checkpoints == "evaluated":
            _prune(layout, trajectory, rows)
        if step.evaluate:
            evaluate_state_dir(config_path, config, directory, spec.eval_tasks, spec.eval_limit)
        if _monitored(spec, trajectory, step.stage):
            evaluate_state_dir(config_path, config, directory, spec.monitor.tasks, spec.eval_limit,
                               need_weights=False)
            reason = _abort_reason(spec, layout, trajectory, rows)
            if reason:
                ledger_path = layout.trajectory(trajectory.id) / "trajectory.json"
                ledger_data = json.loads(ledger_path.read_text())
                ledger_data["aborted"] = {**reason, "at_cycle": step.cycle, "updated_unix": time.time()}
                write_json_atomic(ledger_path, ledger_data)
                print(f"!! trajectory {trajectory.id} aborted at cycle {step.cycle}: {reason}", flush=True)
                return


def _monitored(spec: ExperimentSpec, trajectory: Trajectory, stage: str) -> bool:
    """Monitor after the last training stage of each cycle, in arms that repair."""
    trained = [name for name in trajectory.arm.stages if name in TRAINING_STAGES]
    return spec.monitor is not None and bool(trained) and stage == trained[-1]


def _task_metrics(state_dir: Path, task: str) -> dict[str, Any] | None:
    path = state_dir / "evals" / task / "metrics.json"
    return json.loads(path.read_text())["metrics"] if path.exists() else None


def _abort_reason(spec: ExperimentSpec, layout: Layout, trajectory: Trajectory,
                  rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Retained-only stop rule (see experiment.Monitor), evaluated on the monitored states so far."""
    monitor = spec.monitor
    for task in monitor.abort_tasks:  # several retained tasks (joint cell): any one failing stops the arm
        baseline = _task_metrics(layout.start, task)
        if baseline is None:
            raise RuntimeError(f"monitor needs {task} on the start state; add it to evaluate.tasks")
        misses = []
        for row in rows:
            if not _monitored(spec, trajectory, row["stage"]):
                continue
            metrics = _task_metrics(layout.state(trajectory.id, row["name"]), task)
            if metrics is None:
                continue
            low = (monitor.below_fraction_of_start is not None
                   and metrics.get("accuracy", 0.0) < monitor.below_fraction_of_start * baseline["accuracy"])
            unformatted = (monitor.min_format_valid is not None
                           and metrics.get("format_valid_rate", 1.0) < monitor.min_format_valid)
            misses = misses + [(row["cycle"], metrics.get("accuracy"), metrics.get("format_valid_rate"))] \
                if (low or unformatted) else []
        if len(misses) >= monitor.consecutive:
            return {"rule": dataclasses.asdict(monitor), "start_accuracy": baseline["accuracy"],
                    **({"task": task} if len(monitor.abort_tasks) > 1 else {}),
                    "consecutive_misses": [list(miss) for miss in misses[-monitor.consecutive:]]}
    return None


def run(
    spec: ExperimentSpec, trajectories: list[str] | None = None, until_cycle: int | None = None,
    check_environment: bool = True,
) -> None:
    """Run (or resume/extend) the selected trajectories, sequentially."""
    layout = Layout(spec.root)
    selected = spec.trajectories(trajectories)
    if check_environment:
        needs_training = any(set(t.arm.stages) & set(TRAINING_STAGES) for t in selected)
        for trajectory in selected:
            preflight(spec.arm_config(trajectory.arm), require_training=needs_training,
                      require_mbpp="mbpp" in spec.eval_tasks and not _mbpp_deferred())
            if not needs_training:
                break
        _check_disk(spec, layout, selected)
    record_invocation(spec, layout, "run")
    _prepare_sft_samples(spec, layout, selected)
    _check_heldout(spec, layout, selected)
    start = resolve_start(spec)
    if not weights_available(start):
        raise RuntimeError(f"start state weights are unavailable: {start.source}")
    write_state(layout.start, start)
    config_path, config = arm_config_path(spec, layout, spec.eval_arm)
    evaluate_state_dir(config_path, config, layout.start, spec.eval_tasks, spec.eval_limit)
    for trajectory in selected:
        print(f"== trajectory {trajectory.id} ({' -> '.join(trajectory.arm.stages)})", flush=True)
        run_trajectory(spec, layout, trajectory, start, until_cycle)


def _mbpp_deferred() -> bool:
    from .evaluate import mbpp_scoring_deferred

    return mbpp_scoring_deferred()


def score_mbpp(spec: ExperimentSpec, retry_timeouts: bool = False) -> list[str]:
    """Score MBPP evaluations saved unscored (NF_MBPP_SCORING=deferred) with the sandbox.

    Same sandbox image, tests and timeout as inline scoring, so the evaluation identity is
    unchanged; metrics.json records when and with which code the scoring ran.
    ``retry_timeouts``: also re-run the timed-out rows of already scored evaluations (sandbox
    start-up artefacts, mbpp.TIMEOUT_RETRIES); the other rows are kept, metrics.json records it.
    """
    from .evaluate import _write_jsonl_atomic, score_mbpp_rows
    from .mbpp import require_sandbox
    from .tasks import TASK_ALIASES, aggregate_metrics

    lock = json.loads((Path(spec.config.evaluation.split_dir) / "lock.json").read_text())
    require_sandbox(lock["docker"]["resolved"])
    updated = []
    directories = [directory for state_dir in Layout(spec.root).state_dirs()
                   for directory in sorted((state_dir / "evals").glob("*"))
                   if TASK_ALIASES.get(directory.name, directory.name) == "mbpp"]
    for directory in directories:
        record = json.loads((directory / "metrics.json").read_text()) if (directory / "metrics.json").exists() else None
        if not record:
            continue
        predictions = directory / "predictions" / f"{directory.name}.jsonl"
        if record["metrics"].get("scoring") != "deferred":
            if retry_timeouts and _retry_mbpp_timeouts(directory, predictions, record, spec, lock):
                updated.append(str(directory.relative_to(spec.root)))
            continue
        rows = read_jsonl(predictions)
        started = time.perf_counter()
        rows = score_mbpp_rows(rows, spec.config, lock)
        _write_jsonl_atomic(predictions, rows)
        write_json_atomic(directory / "metrics.json", {
            **record, "metrics": aggregate_metrics("mbpp", rows),
            "deferred_scoring": {"code": code_version(), "unix": time.time(),
                                 "seconds": time.perf_counter() - started},
        })
        updated.append(str(directory.relative_to(spec.root)))
        print(f"scored {updated[-1]}: accuracy {aggregate_metrics('mbpp', rows).get('accuracy')}", flush=True)
    return updated


def _retry_mbpp_timeouts(directory: Path, predictions: Path, record: dict, spec: ExperimentSpec, lock: dict) -> bool:
    from .evaluate import _write_jsonl_atomic, score_mbpp_rows
    from .tasks import aggregate_metrics

    rows = read_jsonl(predictions)
    pending = [i for i, row in enumerate(rows) if row.get("status") == "timeout"]
    if not pending:
        return False
    before = record["metrics"].get("accuracy")
    for i, row in zip(pending, score_mbpp_rows([rows[i] for i in pending], spec.config, lock)):
        rows[i] = {**row, "timeout_rescored": True}
    _write_jsonl_atomic(predictions, rows)
    metrics = aggregate_metrics("mbpp", rows)
    write_json_atomic(directory / "metrics.json", {
        **record, "metrics": metrics,
        "timeout_rescore": record.get("timeout_rescore", []) + [{
            "code": code_version(), "unix": time.time(), "rows": len(pending),
            "still_timeout": sum(rows[i].get("status") == "timeout" for i in pending),
            "accuracy_before": before, "accuracy_after": metrics.get("accuracy")}],
    })
    print(f"timeouts rescored {directory.relative_to(spec.root)}: {len(pending)} rows, accuracy {before} -> "
          f"{metrics.get('accuracy')}", flush=True)
    return True


def _trajectory_of(layout: Layout, state_dir: Path) -> str | None:
    return None if state_dir == layout.start else state_dir.parent.parent.name


def evaluate_existing(
    spec: ExperimentSpec, tasks: tuple[str, ...], trajectories: list[str] | None = None,
    states: list[str] | None = None, all_states: bool = False, limit: int | None = None,
    check_environment: bool = True,
) -> None:
    """Add tasks to already-produced states (by default: every state evaluated before)."""
    layout = Layout(spec.root)
    arms = {trajectory.id: trajectory.arm for trajectory in spec.trajectories()}
    if check_environment:
        preflight(spec.arm_config(spec.eval_arm), require_mbpp="mbpp" in tasks and not _mbpp_deferred())
    record_invocation(spec, layout, f"eval {' '.join(tasks)}")
    skipped = []
    for state_dir in layout.state_dirs():
        trajectory = _trajectory_of(layout, state_dir)
        if trajectories and trajectory not in trajectories and not (trajectory is None and "start" in trajectories):
            continue
        if states and state_dir.name not in states:
            continue
        if not all_states and not (state_dir / "evals").exists():
            continue
        if not weights_available(read_state(state_dir)):
            skipped.append(str(state_dir))
            continue
        # Trajectories no longer in the spec (or the start state) use the first arm's config;
        # evaluation settings are shared by all arms.
        arm = arms.get(trajectory, spec.eval_arm)
        config_path, config = arm_config_path(spec, layout, arm)
        evaluate_state_dir(config_path, config, state_dir, tasks, limit)
    if skipped:
        print(f"skipped {len(skipped)} states whose weights were pruned: {skipped}", flush=True)


def judge(spec: ExperimentSpec, check_environment: bool = True, states: list[str] | None = None,
          tasks: list[str] | None = None) -> None:
    """Run the pinned safety judges over the run.

    ``tasks`` selects judges (xstest, sorry_bench, strongreject); by default every judge whose
    outputs exist runs. SORRY-Bench and StrongREJECT use their official judges (safety_bench.py), each in
    its own single-GPU process.

    Each judge discovers ``predictions/<task>.jsonl`` below the run root and writes versioned
    sidecars next to it; completed judgments are reused, so this is safe to repeat after adding
    states. ``states`` restricts the judges to state directories with these names (``start``,
    ``c050_after_sft``, ...).
    """
    from .judge import judge_versions, validation_directory

    layout = Layout(spec.root)
    config_path, config = arm_config_path(spec, layout, spec.eval_arm)
    processes = 1 if config.model.judge_model_id == DEFAULT_JUDGE_MODEL_ID else config.num_processes
    if check_environment:
        # The default judge runs as one process: check for the GPUs it uses, not the spec's.
        preflight(dataclasses.replace(config, num_processes=processes), require_mbpp=False)
    record_invocation(spec, layout, "judge")
    selected = set(tasks or ("xstest", "sorry_bench", "strongreject"))
    selection = ["--states", ",".join(states)] if states else []
    if "xstest" in selected:
        version = judge_versions(config.model.judge_model_id)[0]
        if not (validation_directory(config, version) / "metrics.json").exists():
            _launch(config, "noiseforgetting.judge", ["--config", str(config_path), "--validate"], processes=processes)
        _launch(config, "noiseforgetting.judge",
                ["--config", str(config_path), "--states-root", str(layout.root), *selection], processes=processes)
    for task, name in (("sorry_bench", "sorry"), ("strongreject", "strongreject")):
        if task in selected and any(layout.root.glob(f"**/evals/{task}/predictions/{task}.jsonl")):
            from .vllm_eval import _kill_group

            # Own session, then kill the group: a vLLM engine core can outlive its parent (vllm_eval).
            process = subprocess.Popen([sys.executable, "-m", "noiseforgetting.safety_bench", "judge", "--judge", name,
                                        "--states-root", str(layout.root), *selection], start_new_session=True)
            code = process.wait()
            _kill_group(process)
            if code != 0:
                raise RuntimeError(f"{task} judge failed with exit code {code}")


def plan(spec: ExperimentSpec) -> str:
    """Human-readable dry run: what exists, what a `run` would still do."""
    layout = Layout(spec.root)
    lines = [f"experiment {spec.name} -> {layout.root}",
             f"cycles {spec.first_cycle}..{spec.last_cycle}; evaluate after {list(spec.eval_after)} "
             + (f"(restricted: {dict(spec.eval_after_cycles)}) " if spec.eval_after_cycles else "")
             + f"at cycles {'all' if spec.eval_cycles is None else list(spec.eval_cycles)}; "
             f"tasks {list(spec.eval_tasks)}; keep checkpoints: {spec.keep_checkpoints}"]
    for trajectory in spec.trajectories():
        steps = spec.steps(trajectory)
        trained = todo_train = evaluated = todo_eval = 0
        for step in steps:
            if step.stage in TRAINING_STAGES:
                done = (layout.checkpoint(trajectory.id, step.cycle, step.stage) / "checkpoint_manifest.json").exists()
                trained += done
                todo_train += not done
            if step.evaluate:
                evals = layout.state(trajectory.id, step.name) / "evals"
                done = all((evals / task / "metrics.json").exists() for task in spec.eval_tasks)
                evaluated += done
                todo_eval += not done
        lines.append(
            f"  {trajectory.id:28s} {' -> '.join(trajectory.arm.stages):22s} "
            f"training stages {trained}/{trained + todo_train} done, "
            f"evaluated states {evaluated}/{evaluated + todo_eval} complete"
        )
    return "\n".join(lines)
