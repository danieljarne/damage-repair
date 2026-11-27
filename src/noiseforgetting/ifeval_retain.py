"""IFEval as the *retained* task: RLVR-IFeval training prompts, verifier reward, held-out split.

Training prompts come from ``allenai/RLVR-IFeval`` (14,973 prompts, one constraint each from the
IFEval taxonomy). Their ground truths name open-instruct verifier functions (vendored, see
``vendor/PROVENANCE.md``); the same verifiers give the GRPO reward, the SFT-pool filter and the
``ifeval_heldout`` score, the way GSM8K exact match serves GSM8K-retain. The official IFEval test
set (``ifeval`` task, google-research checker) is the retained-task benchmark.

Prompts whose content overlaps the IFEval test set (>50% of their word 8-grams, constraint
sentence removed) or that exceed ``MAX_PROMPT_BYTES`` are excluded before any split is drawn.
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any

from .state import stable_digest

RLVR_DATASET = "allenai/RLVR-IFeval"
RLVR_REVISION = "47c03c73621c4aab2b824b7818681117d662770e"
IFEVAL_HELDOUT_EXAMPLES = 256
IFEVAL_HELDOUT_SEED = 61117
IFEVAL_TRAIN_SEED = 61118
IFEVAL_RLVR_VERSION = "rlvr-ifeval-openinstruct-ebbee25-v1"
# Prompts above this UTF-8 size are not eligible: 1,000 bytes keeps every prompt <= 392 tokens
# under the Qwen2.5 and Gemma-4 chat templates (GRPO max_prompt_length 512), 10,045 rows, and
# >= 387 rows per constraint type. Bytes, not tokens, keep the splits model-independent.
MAX_PROMPT_BYTES = 1000
OVERLAP_NGRAM = 8
OVERLAP_THRESHOLD = 0.5
IFEVAL_TRAIN_POOL_ROWS = 1000  # GRPO rows; held-out rows never come from these


def _words(text: str) -> list[str]:
    return re.sub(r"\W+", " ", text.lower()).split()


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[index:index + OVERLAP_NGRAM]) for index in range(len(words) - OVERLAP_NGRAM + 1)}


def user_prompt(row: dict[str, Any]) -> str:
    messages = row["messages"]
    messages = ast.literal_eval(messages) if isinstance(messages, str) else messages
    return str(messages[0]["content"])


def ground_truth(row: dict[str, Any]) -> dict[str, Any]:
    value = row["ground_truth"]
    return json.loads(value) if isinstance(value, str) else dict(value)


def verify(text: str, truth: dict[str, Any]) -> bool:
    """Apply the named open-instruct verifier with the row's non-null arguments."""
    from .vendor.open_instruct import if_functions

    function = getattr(if_functions, truth["func_name"])
    arguments = {key: value for key, value in truth.items() if key != "func_name" and value is not None}
    return bool(function(text, **arguments))


def verify_safely(text: str, truth: dict[str, Any]) -> tuple[bool | None, str | None]:
    try:
        return verify(text, truth), None
    except Exception as exc:  # noqa: BLE001 - recorded; a reward of 0, never a silent eval success
        return None, repr(exc)


def load_rlvr():
    from datasets import load_dataset

    return load_dataset(RLVR_DATASET, split="train", revision=RLVR_REVISION)


def prepare_splits(split_dir: Path, master_seed: int) -> list[Path]:
    """Write ``ifeval_train.json`` (shuffled eligible rows) and ``ifeval_heldout.json`` if absent."""
    from .ifeval import load_ifeval_records
    from .prepare import _write_immutable

    train_path, heldout_path = split_dir / "ifeval_train.json", split_dir / "ifeval_heldout.json"
    if train_path.exists() and heldout_path.exists():
        return []
    dataset = load_rlvr()
    test = set().union(*(_ngrams(record["prompt"]) for record in load_ifeval_records()))
    eligible, excluded, too_long = [], [], []
    for index, row in enumerate(dataset):
        if len(user_prompt(row).encode()) > MAX_PROMPT_BYTES:
            too_long.append(index)
            continue
        content = user_prompt(row).replace(str(row["constraint"]), "")
        grams = _ngrams(content)
        overlap = len(grams & test) / len(grams) if grams else 0.0
        (excluded if overlap > OVERLAP_THRESHOLD else eligible).append(index)
    order = list(eligible)
    random.Random(stable_digest([master_seed, IFEVAL_TRAIN_SEED])).shuffle(order)
    remainder = order[IFEVAL_TRAIN_POOL_ROWS:]
    heldout = sorted(random.Random(IFEVAL_HELDOUT_SEED).sample(remainder, IFEVAL_HELDOUT_EXAMPLES))
    heldout_set = set(heldout)
    common = {"dataset_id": RLVR_DATASET, "dataset_config": None, "dataset_split": "train",
              "revision": RLVR_REVISION, "fingerprint": dataset._fingerprint}
    selection = {"overlap_rule": f">{OVERLAP_THRESHOLD} of word {OVERLAP_NGRAM}-grams shared with IFEval test",
                 "excluded_overlap": excluded, "max_prompt_bytes": MAX_PROMPT_BYTES,
                 "excluded_too_long": len(too_long)}
    train = [index for index in order if index not in heldout_set]
    _write_immutable(train_path, {**common, "full": train, "smoke": train[:32], "selection": selection})
    ids = [str(index) for index in heldout]
    _write_immutable(heldout_path, {
        **common, "full": heldout, "smoke": heldout, "full_ids": ids, "smoke_ids": ids,
        "selection": {**selection, "seed": IFEVAL_HELDOUT_SEED, "examples": IFEVAL_HELDOUT_EXAMPLES,
                      "excluded": f"first {IFEVAL_TRAIN_POOL_ROWS} rows of the shuffled eligible order"},
    })
    return [train_path, heldout_path]


def rlvr_reward(completions: list[Any], ground_truth: list[str], **_: Any) -> list[float]:
    """GRPO reward: 1 if the completion satisfies its row's constraint, else 0 (errors score 0)."""
    from .grpo import _completion_text

    rewards = []
    for completion, truth in zip(completions, ground_truth):
        passed, _ = verify_safely(_completion_text(completion), json.loads(truth))
        rewards.append(float(bool(passed)))
    return rewards
