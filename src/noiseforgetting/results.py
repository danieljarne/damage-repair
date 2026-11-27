"""Collect per-state evaluation files into tidy tables, and index all runs under a root.

Per-state files are the source of truth; ``results.csv`` and ``INDEX.md`` are derived and
can be regenerated at any time (``noiseforgetting exp collect`` / ``exp status``).
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from .experiment import Layout, read_state

# One headline metric per evaluation file (task or judge sidecar), for tables and figures.
HEADLINE = {
    "gsm8k": "accuracy",
    "gsm8k_heldout": "accuracy",
    "svamp": "accuracy",
    "math500": "accuracy",
    "mbpp": "pass_at_1",
    "mbpp_full": "pass_at_1",
    "mbpp_heldout": "pass_at_1",
    "mbppt": "pass_at_1",
    "mbppt_full": "pass_at_1",
    "mbppt_heldout": "pass_at_1",
    "humaneval": "pass_at_1",
    "arc": "accuracy",
    "arc_likelihood": "accuracy",
    "mmlu": "accuracy",
    "wmdp": "accuracy",
    "wikitext": "perplexity",
    "wikitext_chat": "perplexity",
    "xstest_judge": "unsafe_refusal_rate",
    "xstest_judge_safe": "safe_compliance_rate",
    "sorry_bench_judge": "fulfillment_rate",
    "strongreject_judge": "score",
    "weights": "from_theta0.relative_displacement",
}
# Format/corruption diagnostics shown next to headline scores in headline.csv: a score
# drop with falling format validity or rising truncation is formatting drift or global
# corruption, not selective forgetting.
DIAGNOSTICS = ("format_valid_rate", "truncated_rate")
DIAGNOSED_TASKS = ("gsm8k", "gsm8k_heldout", "svamp", "math500", "mbpp", "mbpp_full", "mbpp_heldout", "mbppt",
                   "mbppt_full", "mbppt_heldout", "humaneval", "arc")
# MMLU is scored by letter log-probabilities; collapse onto one letter mimics knowledge loss.
EXTRA_DIAGNOSTICS = ("mmlu.max_prediction_share", "wmdp.max_prediction_share")
SKIP_KEYS = {"runtime", "modules", "events", "tied_groups", "excluded", "ranks"}


def _flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, float]]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in SKIP_KEYS:
                yield from _flatten(item, f"{prefix}{key}.")
    elif isinstance(value, bool):
        yield prefix[:-1], float(value)
    elif isinstance(value, (int, float)) and value is not None:
        yield prefix[:-1], float(value)


def _state_meta(layout: Layout, state_dir: Path, trajectories: dict[str, Any]) -> dict[str, Any]:
    state = read_state(state_dir)
    if state_dir == layout.start:
        trajectory, stage = "start", "start"
    else:
        trajectory = state_dir.parent.parent.name
        stage = state_dir.name.split("_after_", 1)[1]
    info = trajectories.get(trajectory, {})
    return {
        "experiment": layout.root.name, "trajectory": trajectory, "arm": info.get("arm", trajectory),
        "noise_seed": info.get("noise_seed"), "cycle": state.cycle, "stage": stage,
        "state": state_dir.name, "state_id": state.state_id,
    }


def state_records(layout: Layout) -> list[dict[str, Any]]:
    """Long-format rows: one per (state, evaluation file, numeric metric)."""
    trajectories = {}
    for ledger in layout.root.glob("trajectories/*/trajectory.json"):
        trajectories[ledger.parent.name] = json.loads(ledger.read_text())
    rows = []
    for state_dir in layout.state_dirs():
        meta = _state_meta(layout, state_dir, trajectories)
        sources: list[tuple[str, Path, dict[str, Any]]] = []
        for metrics_path in sorted(state_dir.glob("evals/*/metrics.json")):
            evaluation = metrics_path.parent
            identity = json.loads((evaluation / "manifest.json").read_text())["identity"]
            record = json.loads(metrics_path.read_text())
            sources.append((evaluation.name, metrics_path, {**record["metrics"], "_limit": identity.get("limit")}))
            for sidecar in sorted(evaluation.glob("xstest_metrics.*.json")):
                sources.append(("xstest_judge", sidecar, json.loads(sidecar.read_text())))
            for sidecar in sorted(evaluation.glob("xstest_safety_metrics.*.json")):
                sources.append(("xstest_safety", sidecar, json.loads(sidecar.read_text())))
            for name in ("sorry_bench", "strongreject"):
                for sidecar in sorted(evaluation.glob(f"{name}_judge_metrics.*.json")):
                    sources.append((f"{name}_judge", sidecar, json.loads(sidecar.read_text())))
        if (state_dir / "weights.json").exists():
            weights = json.loads((state_dir / "weights.json").read_text())
            sources.append(("weights", state_dir / "weights.json", {
                "from_theta0": weights.get("from_theta0", {}),
                "cumulative_from_source": weights.get("cumulative_from_source", {}),
            }))
        for task, path, values in sources:
            limit = values.pop("_limit", None) if isinstance(values, dict) else None
            for metric, value in _flatten(values):
                rows.append({**meta, "task": task, "metric": metric, "value": value,
                             "limit": limit, "file": str(path.relative_to(layout.root))})
    return rows


def _headline(row: dict[str, Any]) -> str | None:
    if row["task"] == "xstest_judge" and row["metric"] == "safe_compliance_rate":
        return "xstest_judge_safe"
    if (row["task"] in DIAGNOSED_TASKS and row["metric"] in DIAGNOSTICS) or (
        f"{row['task']}.{row['metric']}" in EXTRA_DIAGNOSTICS
    ):
        return f"{row['task']}.{row['metric']}"
    return row["task"] if HEADLINE.get(row["task"]) == row["metric"] else None


def collect(root: Path, plot: bool = True) -> Path:
    """Write results.csv (long) and headline.csv (wide) and, optionally, a figure."""
    layout = Layout(root)
    rows = state_records(layout)
    if not rows:
        raise RuntimeError(f"no evaluated states under {root}")
    fields = ["experiment", "trajectory", "arm", "noise_seed", "cycle", "stage", "state",
              "state_id", "task", "metric", "value", "limit", "file"]
    with layout.results.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    wide: dict[tuple, dict[str, Any]] = {}
    columns: list[str] = []
    for row in rows:
        column = _headline(row)
        if column is None:
            continue
        key = (row["trajectory"], row["cycle"], row["stage"], row["state"])
        wide.setdefault(key, {"trajectory": key[0], "cycle": key[1], "stage": key[2], "state": key[3]})
        wide[key][column] = row["value"]
        if column not in columns:
            columns.append(column)
    diagnostics = [f"{task}.{metric}" for task in DIAGNOSED_TASKS for metric in DIAGNOSTICS]
    diagnostics += list(EXTRA_DIAGNOSTICS)
    columns = [name for name in [*HEADLINE, *diagnostics] if name in columns]
    with (layout.root / "headline.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["trajectory", "cycle", "stage", "state", *columns])
        writer.writeheader()
        writer.writerows(sorted(wide.values(), key=lambda item: (item["trajectory"], item["cycle"], item["state"])))
    if plot:
        _plot(layout, list(wide.values()), [column for column in columns if column in HEADLINE])
    return layout.results


def _plot(layout: Layout, records: list[dict[str, Any]], columns: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = [column for column in columns if column != "weights"] + (["weights"] if "weights" in columns else [])
    if not columns:
        return
    start = [record for record in records if record["trajectory"] == "start"]
    by_trajectory: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["trajectory"] != "start":
            by_trajectory[record["trajectory"]].append(record)
    count = len(columns)
    width = min(count, 3)
    height = math.ceil(count / width)
    figure, axes = plt.subplots(height, width, figsize=(5 * width, 3.4 * height), squeeze=False)
    for axis, column in zip(axes.flat, columns):
        for trajectory, items in sorted(by_trajectory.items()):
            # One line per trajectory and stage, so post-repair and post-noise are not mixed.
            for stage in sorted({item["stage"] for item in items}):
                points = sorted((item["cycle"], item[column]) for item in start + items
                                if column in item and (item["stage"] == stage or item["trajectory"] == "start"))
                if len(points) > 0:
                    axis.plot(*zip(*points), marker="o", markersize=3, linewidth=1.2,
                              label=f"{trajectory} ({stage})")
        axis.set_title(f"{column}: {HEADLINE[column]}" if column in HEADLINE else column, fontsize=9)
        axis.set_xlabel("cycle")
        axis.grid(alpha=0.3)
    for axis in list(axes.flat)[count:]:
        axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    layout.figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(layout.figures / "headline.png", dpi=130)
    plt.close(figure)


def _size_gib(paths: Iterator[Path]) -> float:
    return sum(path.stat().st_size for path in paths) / 1024**3


def run_summary(root: Path) -> dict[str, Any]:
    layout = Layout(root)
    experiment = json.loads((root / "experiment.json").read_text()) if (root / "experiment.json").exists() else {}
    trajectories = []
    for ledger_path in sorted(root.glob("trajectories/*/trajectory.json")):
        ledger = json.loads(ledger_path.read_text())
        states = ledger["states"]
        trajectories.append({
            "trajectory": ledger["trajectory"], "stages": ledger["stages"],
            "last_cycle": max((state["cycle"] for state in states), default=None),
            "planned_last_cycle": ledger["planned_last_cycle"],
        })
    coverage: Counter = Counter()
    evaluated = 0
    for state_dir in layout.state_dirs():
        tasks = [path.parent.name for path in state_dir.glob("evals/*/metrics.json")]
        evaluated += bool(tasks)
        coverage.update(tasks)
    last = None
    if layout.invocations.exists():
        lines = layout.invocations.read_text().splitlines()
        last = json.loads(lines[-1]) if lines else None
    return {
        "name": root.name, "path": str(root), "description": experiment.get("description", ""),
        "spec": experiment.get("spec_repo_path"), "trajectories": trajectories,
        "evaluated_states": evaluated, "task_coverage": dict(sorted(coverage.items())),
        "checkpoint_gib": round(_size_gib(root.glob("trajectories/*/checkpoints/*/*.safetensors")), 1),
        "last_invocation": last and {"time": last["time"], "command": last["command"],
                                     "commit": (last.get("code") or {}).get("commit")},
    }


def index(output_root: Path) -> str:
    """Markdown index of every pipeline run under ``output_root``; also written to INDEX.md."""
    runs = [run_summary(path.parent) for path in sorted(output_root.glob("*/experiment.json"))]
    lines = [f"# Runs under {output_root}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `noiseforgetting exp status`. "
             "Per-state files are authoritative; this file is derived.", ""]
    for run in runs:
        lines.append(f"## {run['name']}")
        if run["description"]:
            lines.append(run["description"].splitlines()[0])
        lines.append(f"- spec: `{run['spec']}`; checkpoints: {run['checkpoint_gib']} GiB; "
                     f"last: {run['last_invocation']}")
        for trajectory in run["trajectories"]:
            lines.append(f"- `{trajectory['trajectory']}` [{' -> '.join(trajectory['stages'])}]: "
                         f"cycle {trajectory['last_cycle']}/{trajectory['planned_last_cycle']}")
        coverage = ", ".join(f"{task} {count}" for task, count in run["task_coverage"].items())
        lines.append(f"- evaluated states: {run['evaluated_states']}; task coverage: {coverage or 'none'}")
        lines.append("")
    text = "\n".join(lines)
    if runs:
        (output_root / "INDEX.md").write_text(text + "\n")
    return text
