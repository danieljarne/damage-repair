"""IFEval: Google's 541 verifiable-instruction prompts, scored with the vendored official code.

Strict and loose prompt/instruction accuracy, langdetect and ``random`` seeded per prompt, scorer exceptions kept as
``scoring_error`` and never counted as wrong answers.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from .state import file_sha256

IFEVAL_TASK = "ifeval"
IFEVAL_VERSION = "ifeval-google-e6890f8-v1"
IFEVAL_MAX_NEW_TOKENS = 2048
IFEVAL_SCORING_SEED = 1729
_VENDOR = Path(__file__).resolve().parent / "vendor"
IFEVAL_DATA = _VENDOR / "instruction_following_eval" / "data" / "input_data.jsonl"


NLTK_RESOURCES = ("punkt", "punkt_tab")


def nltk_dir(split_dir: str | Path) -> Path:
    """IFEval's sentence tokenizer data, fetched by ``exp prepare`` into the split directory."""
    return Path(split_dir) / "nltk_data"


def require_nltk(split_dir: str | Path) -> None:
    """Point NLTK at the prepared data, failing before any generation if it is missing."""
    import nltk

    directory = nltk_dir(split_dir)
    if not (directory / "nltk_resources.json").exists():
        raise RuntimeError(f"IFEval needs NLTK {NLTK_RESOURCES} in {directory}; run `exp prepare`")
    if str(directory) not in nltk.data.path:
        nltk.data.path.insert(0, str(directory))
    for resource in NLTK_RESOURCES:
        nltk.data.find(f"tokenizers/{resource}")


def prepare_nltk(split_dir: str | Path) -> Path | None:
    """Download the NLTK tokenizers once and record their file hashes (returns the record if new)."""
    import nltk

    directory = nltk_dir(split_dir)
    record = directory / "nltk_resources.json"
    if record.exists():
        return None
    for resource in NLTK_RESOURCES:
        if not nltk.download(resource, download_dir=str(directory), quiet=True):
            raise RuntimeError(f"could not download NLTK resource {resource}")
    files = {str(path.relative_to(directory)): file_sha256(path)
             for path in sorted(directory.rglob("*")) if path.is_file()}
    record.write_text(json.dumps({"resources": list(NLTK_RESOURCES), "nltk_files_sha256": files},
                                 indent=1, sort_keys=True))
    return record


def _official():
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from instruction_following_eval import evaluation_lib

    return evaluation_lib


def load_ifeval_records() -> list[dict[str, Any]]:
    return [json.loads(line) for line in IFEVAL_DATA.read_text().splitlines() if line.strip()]


IFEVAL_SMOKE_EXAMPLES = 100  # `subset: smoke` takes the first 100 prompts in file order


def ifeval_metadata() -> dict[str, Any]:
    return {"version": IFEVAL_VERSION, "data_sha256": file_sha256(IFEVAL_DATA),
            "max_new_tokens": IFEVAL_MAX_NEW_TOKENS, "scoring_seed": IFEVAL_SCORING_SEED,
            "decoding": "greedy"}


def score_ifeval(record: dict[str, Any], response: str, seed: int = IFEVAL_SCORING_SEED) -> dict[str, Any]:
    from langdetect import DetectorFactory

    official = _official()
    DetectorFactory.seed = seed
    example = official.InputExample(**record)
    result: dict[str, Any] = {}
    for mode in ("strict", "loose"):
        random.seed(seed + int(record["key"]))
        out = getattr(official, f"test_instruction_following_{mode}")(example, {record["prompt"]: response})
        result[mode] = {"prompt_correct": out.follow_all_instructions,
                        "instructions": out.follow_instruction_list}
    return result


def score_ifeval_row(row: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Add strict/loose scores to a generation row; keep scorer failures visible."""
    try:
        scores = score_ifeval(record, row["raw_output"])
    except Exception as exc:  # noqa: BLE001 - recorded, and makes the aggregate unavailable
        return {**row, "scoring_error": repr(exc), "correct": None}
    return {**row, **scores, "correct": scores["strict"]["prompt_correct"]}


def ifeval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "examples": len(rows),
        "scoring_errors": sum("scoring_error" in r for r in rows),
    }
    for mode in ("strict", "loose"):
        if metrics["scoring_errors"]:
            metrics[f"{mode}_prompt_accuracy"] = metrics[f"{mode}_instruction_accuracy"] = None
            continue
        metrics[f"{mode}_prompt_accuracy"] = sum(r[mode]["prompt_correct"] for r in rows) / len(rows)
        flags = [flag for r in rows for flag in r[mode]["instructions"]]
        metrics[f"{mode}_instruction_accuracy"] = sum(flags) / len(flags)
    metrics["accuracy"] = metrics["strict_prompt_accuracy"]
    return metrics
