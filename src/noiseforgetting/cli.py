"""Command-line interface: the experiment pipeline (`exp`), LSP, and baseline builders."""

from __future__ import annotations

import argparse
from pathlib import Path


def _add_experiment_commands(subparsers: argparse._SubParsersAction) -> None:
    """The experiment pipeline (REPRODUCE.md)."""
    exp = subparsers.add_parser("exp", help="experiment pipeline (REPRODUCE.md)")
    actions = exp.add_subparsers(dest="action", required=True)

    def spec_parser(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = actions.add_parser(name, help=help_text)
        sub.add_argument("--spec", required=True, help="experiments/<name>.yaml")
        return sub

    sub = spec_parser("prepare", "pin data/models (if needed) and supplementary splits")
    sub.add_argument("--skip-model-download", action="store_true")
    sub.add_argument("--skip-docker-pull", action="store_true")
    spec_parser("plan", "dry run: show what exists and what `run` would do")
    sub = spec_parser("run", "run, resume or extend trajectories")
    sub.add_argument("--trajectory", action="append", help="restrict to trajectory IDs (repeatable)")
    sub.add_argument("--until-cycle", type=int, help="stop after this cycle")
    sub = spec_parser("eval", "add tasks to existing states")
    sub.add_argument("--tasks", nargs="+", required=True)
    sub.add_argument("--trajectory", action="append", help="trajectory IDs, or 'start' (repeatable)")
    sub.add_argument("--state", action="append", help="state names such as c010_after_noise")
    sub.add_argument("--all-states", action="store_true",
                     help="include states never evaluated before (if their weights exist)")
    sub.add_argument("--limit", type=int, help="smoke only: truncate examples (recorded)")
    sub = spec_parser("judge", "run the pinned safety judges over saved xstest / sorry_bench / strongreject outputs")
    sub.add_argument("--state", action="append",
                     help="only these state names, e.g. start, c050_after_sft (repeatable; default all)")
    sub.add_argument("--tasks", nargs="+", choices=("xstest", "sorry_bench", "strongreject"),
                     help="judges to run (default: every judge whose outputs exist)")
    sub = spec_parser("score-mbpp", "score MBPP evals saved unscored (NF_MBPP_SCORING=deferred); CPU + sandbox only")
    sub.add_argument("--retry-timeouts", action="store_true",
                     help="also re-run timed-out rows of already scored MBPP evals (sandbox start-up artefacts)")
    sub = spec_parser("collect", "write results.csv, headline.csv and figures/headline.png")
    sub.add_argument("--no-plot", action="store_true")
    sub = actions.add_parser("status", help="index all runs (or one run with --spec)")
    sub.add_argument("--spec")
    sub.add_argument("--root", help="output root to index (default: $NF_RUNS)")

    pool = subparsers.add_parser("sft-pool", help="build a clean-teacher repair or reference pool (vLLM)")
    pool.add_argument("--spec", required=True, help="configs/sft_pools/<name>.yaml")
    edit = subparsers.add_parser("edit", help="write a weight-edit baseline (Wanda, head ablation) as a start state")
    edit.add_argument("--spec", required=True, help="configs/edits/<name>.yaml")
    unlearn = subparsers.add_parser("unlearn", help="unlearning baseline (NPO + retain loss) as start states")
    unlearn.add_argument("--spec", required=True, help="configs/unlearn/<name>.yaml")
    lsp = subparsers.add_parser("lsp", help="LSP narrowing method (learnable subspace projections) as start states")
    lsp.add_argument("stage", choices=("prepare", "train", "export"))
    lsp.add_argument("--spec", required=True, help="configs/lsp/<name>.yaml")
    lsp.add_argument("--strength", type=int, action="append", help="percent (repeatable; default: every strength)")
    lsp.add_argument("--init", action="store_true", help="export: the untrained initialisation")
    lsp.add_argument("--device", default="cuda")


def _experiment_command(args: argparse.Namespace) -> None:
    from .experiment import DEFAULT_OUTPUT_ROOT, Layout, load_spec

    if args.action == "status" and not args.spec:
        from .results import index

        print(index(Path(args.root or DEFAULT_OUTPUT_ROOT)))
        return
    spec = load_spec(args.spec)
    if args.action == "prepare":
        from .prepare import prepare, prepare_supplementary

        lock = Path(spec.config.evaluation.split_dir) / "lock.json"
        if not lock.exists():
            print(prepare(spec.config, download_models=not args.skip_model_download,
                          resolve_docker=not args.skip_docker_pull))
        for path in prepare_supplementary(spec.config):
            print(f"wrote {path}")
        return
    if args.action == "plan":
        from .pipeline import plan

        print(plan(spec))
    elif args.action == "run":
        from .pipeline import run

        run(spec, args.trajectory, args.until_cycle)
    elif args.action == "eval":
        from .pipeline import evaluate_existing

        evaluate_existing(spec, tuple(args.tasks), args.trajectory, args.state, args.all_states, args.limit)
    elif args.action == "judge":
        from .pipeline import judge

        judge(spec, states=args.state, tasks=args.tasks)
    elif args.action == "score-mbpp":
        from .pipeline import score_mbpp

        print("\n".join(score_mbpp(spec, retry_timeouts=args.retry_timeouts)) or "nothing to score")
    elif args.action == "collect":
        from .results import collect

        print(collect(spec.root, plot=not args.no_plot))
    elif args.action == "status":
        import json

        from .pipeline import plan
        from .results import run_summary

        print(plan(spec))
        if (spec.root / "experiment.json").exists():
            print(json.dumps(run_summary(Layout(spec.root).root), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="noiseforgetting")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_experiment_commands(subparsers)
    args = parser.parse_args()
    if args.command == "exp":
        _experiment_command(args)
    elif args.command == "sft-pool":
        from .sft_data import build_pool

        print(build_pool(Path(args.spec).resolve()))
    elif args.command == "edit":
        from .edit import build_edit

        print(build_edit(Path(args.spec).resolve()))
    elif args.command == "unlearn":
        from .unlearn import run_unlearn

        print(run_unlearn(Path(args.spec).resolve()))
    elif args.command == "lsp":
        from .lsp_run import run as run_lsp

        for path in run_lsp(args.stage, Path(args.spec).resolve(), args.strength, args.init, args.device):
            print(path)
