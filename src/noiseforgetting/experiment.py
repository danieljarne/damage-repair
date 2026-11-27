"""Experiment specs and the on-disk run layout (see REPRODUCE.md).

An experiment spec is one YAML file under ``experiments/``. It holds the shared model,
evaluation and training settings (the ``ExperimentConfig`` schema) plus a ``pipeline``
block that defines arms as an ordered list of stages repeated every cycle::

    noise_only      [noise]            grpo_only   [grpo]
    grpo_noise      [grpo, noise]      sft_only    [sft]
    sft_noise       [sft, noise]       sft_grpo_noise [sft, grpo, noise]

Every arm with a noise stage runs once per noise seed; the seed schedule is shared, so
cycle ``k`` injects the identical noise vector in every arm (matched controls).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from .config import ExperimentConfig, config_from_dict
from .state import ModelState

STAGES = ("noise", "sft", "grpo")
CYCLE_END = "cycle_end"  # evaluate after the last stage of each cycle
REPAIR = "repair"  # evaluate after the last training stage (sft or grpo) of each cycle
DEFAULT_OUTPUT_ROOT = os.environ.get("NF_RUNS", "runs")
SPEC_KEYS = {"name", "description", "output_root", "deviations", "pipeline"}
CONFIG_KEYS = {"num_processes", "master_seed", "model", "evaluation", "grpo", "sft"}


@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    stages: tuple[str, ...]
    grpo: dict[str, Any]
    sft: dict[str, Any]
    # Per-arm noise scale (default: pipeline.noise.sigma). Arms with the same seed draw the same
    # direction at every cycle, so different sigmas lie on the same lines theta + sigma * z.
    sigma: float | None = None
    # Per-arm evaluation cycles (default: pipeline.evaluate.cycles), e.g. stop evaluating a
    # noise-only arm after it has collapsed.
    eval_cycles: tuple[int, ...] | None = None

    @property
    def has_noise(self) -> bool:
        return "noise" in self.stages


@dataclasses.dataclass(frozen=True)
class Trajectory:
    """One arm run with one noise seed (arms without noise run once, seed None)."""

    id: str
    arm: Arm
    noise_seed: int | None


@dataclasses.dataclass(frozen=True)
class Step:
    cycle: int
    stage: str
    evaluate: bool

    @property
    def name(self) -> str:
        return state_name(self.cycle, self.stage)


def state_name(cycle: int, stage: str) -> str:
    return f"c{cycle:03d}_after_{stage}"


@dataclasses.dataclass(frozen=True)
class Monitor:
    """Cheap retained-task evaluation after every repair, and the retained-only abort rule.

    A repair arm stops when, for ``consecutive`` monitored cycles in a row, a monitored task's
    accuracy falls below ``below_fraction_of_start`` × its start-state accuracy or its format-valid
    rate falls below ``min_format_valid``. Only the retained task is read (no target leakage), and
    the decision is recomputed from saved evaluations, so a resumed run stops at the same cycle.
    """

    tasks: tuple[str, ...]
    task: str | tuple[str, ...]  # the abort task, or several (each judged on its own; any one stops)
    below_fraction_of_start: float | None
    min_format_valid: float | None
    consecutive: int

    @property
    def abort_tasks(self) -> tuple[str, ...]:
        return self.task if isinstance(self.task, tuple) else (self.task,)


@dataclasses.dataclass(frozen=True)
class ExperimentSpec:
    name: str
    description: str
    output_root: Path
    deviations: tuple[str, ...]
    config: ExperimentConfig
    raw: dict[str, Any]
    path: Path
    start: Any
    first_cycle: int
    last_cycle: int
    noise_sigma: float | None
    noise_seeds: tuple[int, ...]
    arms: tuple[Arm, ...]
    eval_cycles: tuple[int, ...] | None
    eval_after: tuple[str, ...]
    eval_tasks: tuple[str, ...]
    eval_limit: int | None
    keep_checkpoints: str
    monitor: "Monitor | None" = None
    # evaluate.after_cycles: optional per-key cycle list (e.g. cycle_end only up to c50 when an
    # extension evaluates after repair only); a key without an entry uses the shared cycles.
    eval_after_cycles: dict[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)

    @property
    def root(self) -> Path:
        return self.output_root / self.name

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def trajectories(self, selected: list[str] | None = None) -> list[Trajectory]:
        result = []
        for arm in self.arms:
            if arm.has_noise:
                result += [Trajectory(f"{arm.name}-s{seed}", arm, seed) for seed in self.noise_seeds]
            else:
                result.append(Trajectory(arm.name, arm, None))
        if selected:
            unknown = set(selected) - {trajectory.id for trajectory in result}
            if unknown:
                raise ValueError(f"unknown trajectories {sorted(unknown)}; have {[t.id for t in result]}")
            result = [trajectory for trajectory in result if trajectory.id in selected]
        return result

    def steps(self, trajectory: Trajectory) -> list[Step]:
        """Every state a trajectory produces, in order, with its evaluation flag."""
        steps = []
        stages = trajectory.arm.stages
        trained = [position for position, stage in enumerate(stages) if stage != "noise"]
        for cycle in range(self.first_cycle, self.last_cycle + 1):
            for position, stage in enumerate(stages):
                cycles = trajectory.arm.eval_cycles if trajectory.arm.eval_cycles is not None else self.eval_cycles
                scheduled_cycle = cycles is None or cycle in cycles
                matched = [key for key in self.eval_after
                           if key == stage
                           or (key == CYCLE_END and position == len(stages) - 1)
                           or (key == REPAIR and trained and position == trained[-1])]
                scheduled_stage = any(key not in self.eval_after_cycles or cycle in self.eval_after_cycles[key]
                                      for key in matched)
                steps.append(Step(cycle, stage, scheduled_cycle and scheduled_stage))
        return steps

    @property
    def eval_arm(self) -> Arm:
        """The arm whose worker config evaluates shared states (a no-training arm if there are none)."""
        return self.arms[0] if self.arms else Arm("evaluation", (), {}, {})

    def sigma(self, arm: Arm) -> float | None:
        return arm.sigma if arm.sigma is not None else self.noise_sigma

    def arm_config(self, arm: Arm) -> ExperimentConfig:
        """The worker-facing ExperimentConfig of one arm (stage flags and overrides applied)."""
        config = self.config
        grpo = "grpo" in arm.stages
        # vLLM only serves GRPO rollouts; arms without GRPO drop it so its settings do not
        # enter their config digest.
        grpo_flags = {"enabled": grpo} if grpo else {"enabled": False, "use_vllm": False}
        return dataclasses.replace(
            config,
            grpo=dataclasses.replace(config.grpo, **{**arm.grpo, **grpo_flags}),
            sft=dataclasses.replace(config.sft, **{**arm.sft, "enabled": "sft" in arm.stages}),
        )


def _tuple(value: Any) -> tuple:
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _expand(value: Any) -> Any:
    """Expand ``${VAR}`` in a path-valued spec entry (cluster-specific roots); unset is an error."""
    if not isinstance(value, str):
        return value
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ValueError(f"unset environment variable in spec path {value!r}")
    return expanded


# Path-valued entries that may use ${VAR}, e.g. ${NF_RUNS}.
EXPANDED_PATHS = (("output_root",), ("evaluation", "split_dir"), ("evaluation", "mbpp_image"),
                  ("sft", "pool_dir"), ("sft", "mask_from"),
                  ("pipeline", "start", "state_dir"))


def load_spec(path: str | Path) -> ExperimentSpec:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    for keys in EXPANDED_PATHS:
        parent = raw
        for key in keys[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict) and keys[-1] in parent:
            parent[keys[-1]] = _expand(parent[keys[-1]])
    for pool in (raw.get("sft") or {}).get("extra_pools") or []:
        pool["pool_dir"] = _expand(pool["pool_dir"])
    unknown = set(raw) - SPEC_KEYS - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown spec keys: {sorted(unknown)}")
    if "name" not in raw or "pipeline" not in raw:
        raise ValueError("a spec needs at least 'name' and 'pipeline'")
    pipeline = dict(raw["pipeline"])
    known = {"start", "cycles", "first_cycle", "noise", "arms", "evaluate", "checkpoints", "monitor"}
    if set(pipeline) - known:
        raise ValueError(f"unknown pipeline keys: {sorted(set(pipeline) - known)}")
    output_root = Path(raw.get("output_root", DEFAULT_OUTPUT_ROOT))
    config_raw = {key: raw[key] for key in CONFIG_KEYS if key in raw}
    for section in ("grpo", "sft"):
        if "enabled" in config_raw.get(section, {}):
            raise ValueError(f"{section}.enabled is set per arm from its stages; remove it")
    noise = pipeline.get("noise") or {}
    sigma = noise.get("sigma")
    seeds = tuple(int(seed) for seed in _tuple(noise.get("seeds", ())))
    config_raw.update(
        name=raw["name"],
        output_dir=str(output_root),
        # The legacy noise block is informational for workers; the pipeline owns noise.
        noise={"sigmas": [sigma] if sigma is not None else [], "seeds": list(seeds),
               "cycles": int(pipeline["cycles"]), "mild_sigma": sigma},
    )
    arms = []
    for name, value in (pipeline.get("arms") or {}).items():
        stages = tuple(value["stages"])
        if not stages or set(stages) - set(STAGES) or len(set(stages)) != len(stages):
            raise ValueError(f"arm {name}: stages must be a non-empty, non-repeating subset of {STAGES}")
        extra = set(value) - {"stages", "grpo", "sft", "sigma", "evaluate_cycles"}
        if extra:
            raise ValueError(f"arm {name}: unknown keys {sorted(extra)}")
        arm_sigma = value.get("sigma")
        if arm_sigma is not None and "noise" not in stages:
            raise ValueError(f"arm {name}: sigma needs a noise stage")
        arm_cycles = value.get("evaluate_cycles")
        arms.append(Arm(name, stages, dict(value.get("grpo") or {}), dict(value.get("sft") or {}),
                        float(arm_sigma) if arm_sigma is not None else None,
                        tuple(int(c) for c in _tuple(arm_cycles)) if arm_cycles is not None else None))
    # An evaluation-only experiment (pipeline.cycles: 0, no arms) evaluates just its start state,
    # e.g. a weight-edit baseline written by `noiseforgetting edit`.
    if not arms and int(pipeline["cycles"]) != 0:
        raise ValueError("pipeline.arms is empty (only an evaluation-only spec with cycles: 0 has no arms)")
    if arms and int(pipeline["cycles"]) == 0:
        raise ValueError("pipeline.cycles: 0 is for evaluation-only specs without arms")
    if any(arm.has_noise and arm.sigma is None for arm in arms) and sigma is None:
        raise ValueError("arms with a noise stage need pipeline.noise.sigma (or a per-arm sigma)")
    if any(arm.has_noise for arm in arms) and not seeds:
        raise ValueError("arms with a noise stage need pipeline.noise.seeds")

    # The shared config enables a training section when any arm uses it; each arm's worker
    # config (ExperimentSpec.arm_config) then sets the flags for that arm alone.
    for section in ("grpo", "sft"):
        config_raw[section] = {**config_raw.get(section, {}),
                               "enabled": any(section in arm.stages for arm in arms)}
    if not config_raw["grpo"]["enabled"]:
        config_raw["grpo"]["use_vllm"] = False
    config = config_from_dict(config_raw)

    evaluate = pipeline.get("evaluate") or {}
    cycles_value = evaluate.get("cycles", "all")
    eval_cycles = None if cycles_value == "all" else tuple(int(c) for c in _tuple(cycles_value))
    eval_after = tuple(_tuple(evaluate.get("after", CYCLE_END)))
    if set(eval_after) - set(STAGES) - {CYCLE_END, REPAIR}:
        raise ValueError(f"evaluate.after must name stages, {CYCLE_END!r} or {REPAIR!r}")
    eval_after_cycles = {str(key): tuple(int(c) for c in _tuple(value))
                         for key, value in (evaluate.get("after_cycles") or {}).items()}
    if set(eval_after_cycles) - set(eval_after):
        raise ValueError("evaluate.after_cycles keys must be listed in evaluate.after")
    eval_tasks = tuple(evaluate.get("tasks") or config.evaluation.tasks)
    keep = (pipeline.get("checkpoints") or {}).get("keep", "all")
    if keep not in {"all", "evaluated"}:
        raise ValueError("checkpoints.keep must be 'all' or 'evaluated'")
    first_cycle = int(pipeline.get("first_cycle", 1))
    last_cycle = first_cycle + int(pipeline["cycles"]) - 1
    if first_cycle < 1 or (arms and last_cycle < first_cycle):
        raise ValueError("pipeline.cycles must be positive and first_cycle >= 1")
    monitor = None
    if pipeline.get("monitor"):
        value = dict(pipeline["monitor"])
        if set(value) - {"tasks", "abort"}:
            raise ValueError(f"unknown monitor keys: {sorted(set(value) - {'tasks', 'abort'})}")
        abort = dict(value.get("abort") or {})
        if set(abort) - {"task", "below_fraction_of_start", "min_format_valid", "consecutive"}:
            raise ValueError(f"unknown monitor.abort keys: {sorted(abort)}")
        monitor_tasks = tuple(_tuple(value.get("tasks", ())))
        if not monitor_tasks:
            raise ValueError("monitor.tasks is empty")
        abort_task = abort.get("task", monitor_tasks[0])
        monitor = Monitor(
            tasks=monitor_tasks, task=tuple(abort_task) if isinstance(abort_task, list) else abort_task,
            below_fraction_of_start=abort.get("below_fraction_of_start"),
            min_format_valid=abort.get("min_format_valid"), consecutive=int(abort.get("consecutive", 3)),
        )
        if not set(monitor.abort_tasks) <= set(monitor_tasks):
            raise ValueError("monitor.abort.task must be one (or a list) of monitor.tasks")
    spec = ExperimentSpec(
        name=raw["name"], description=str(raw.get("description", "")).strip(),
        output_root=output_root, deviations=tuple(raw.get("deviations") or ()),
        config=config, raw=raw, path=path, start=pipeline.get("start", "base"),
        first_cycle=first_cycle, last_cycle=last_cycle, noise_sigma=sigma, noise_seeds=seeds,
        arms=tuple(arms), eval_cycles=eval_cycles, eval_after=eval_after, eval_tasks=eval_tasks,
        eval_limit=evaluate.get("limit"), keep_checkpoints=keep, monitor=monitor,
        eval_after_cycles=eval_after_cycles,
    )
    for arm in arms:
        spec.arm_config(arm).validate()
    return spec


class Layout:
    """Single source of truth for paths inside ``<output_root>/<experiment>/``."""

    def __init__(self, root: Path):
        self.root = Path(root)

    specs = property(lambda self: self.root / "specs")
    configs = property(lambda self: self.root / "configs")
    code = property(lambda self: self.root / "code")
    invocations = property(lambda self: self.root / "invocations.jsonl")
    start = property(lambda self: self.root / "start")
    sft_samples = property(lambda self: self.root / "inputs" / "sft_samples")
    results = property(lambda self: self.root / "results.csv")
    figures = property(lambda self: self.root / "figures")

    def trajectory(self, trajectory_id: str) -> Path:
        return self.root / "trajectories" / trajectory_id

    def state(self, trajectory_id: str, name: str) -> Path:
        return self.trajectory(trajectory_id) / "states" / name

    def checkpoint(self, trajectory_id: str, cycle: int, stage: str) -> Path:
        return self.trajectory(trajectory_id) / "checkpoints" / f"c{cycle:03d}_{stage}"

    def sft_sample(self, cycle: int) -> Path:
        return self.sft_samples / f"cycle_{cycle:03d}.json"

    def state_dirs(self) -> list[Path]:
        """Every state directory of the run (start first), evaluated or not."""
        found = [self.start] if (self.start / "state.json").exists() else []
        found += sorted(path.parent for path in self.root.glob("trajectories/*/states/*/state.json"))
        return found


def read_state(directory: Path) -> ModelState:
    """Read a pipeline ``state.json`` or a legacy ``manifest.json`` state."""
    if (directory / "state.json").exists():
        raw = json.loads((directory / "state.json").read_text())
    else:
        raw = json.loads((directory / "manifest.json").read_text())["state"]
    state = ModelState.from_dict(raw)
    if raw.get("state_id") not in {None, state.state_id}:
        raise RuntimeError(f"state at {directory} has an inconsistent state_id")
    return state
