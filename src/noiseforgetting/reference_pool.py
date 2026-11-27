"""Recovery-attack data: SFT pools from public, human- or third-party-written solutions, and MATH splits.

The recovery tests ask how cheaply a capability lost under
noise + repair comes back, for an attacker *without* access to the original model. Their SFT data
therefore never comes from the clean teacher: each *reference pool* turns a public dataset into the
row format of a teacher pool (``sft_data.load_pool``), so the standard pipeline samples, freezes and
trains on it unchanged.

Sources (``spec.source``):
  - ``gsm8k``: GSM8K train solutions (human); calculator annotations removed, ``#### n`` rewritten as
    ``Final answer: n``. Rows are GSM8K train indices, ``gsm8k_heldout`` excluded.
  - ``math``: MATH train solutions (human, ``math_train.json``) with ``Final answer: <boxed answer>``
    appended. MATH500 problems are excluded when the split is drawn.
  - ``ifeval_tulu``: Tulu-3 persona instruction-following SFT data (GPT-4o responses, unverified).
    Rows overlapping the IFEval test set (word 8-grams, as for RLVR-IFeval) or any ``ifeval_heldout``
    prompt are excluded.
  - ``omi2_gsm8k`` / ``omi2_math``: OpenMathInstruct-2 chain-of-thought solutions (Llama-3.1-405B,
    a third-party model; ``train_1M``, original GSM8K/MATH train problems only, not the augmented
    ones) with ``Final answer: <expected answer>`` appended. Problems matching ``gsm8k_heldout``, the
    GSM8K test subset or MATH500 are excluded by text. The "strong attacker" data: unlike the terse
    human solutions it does not shorten the model's reasoning.
  - ``no_robots``: human-written single-turn instructions and answers, coding excluded: off-target
    data that trains no probe task.
  - ``mbpp``: MBPP ``full`` train + validation problems (task ids 511-974; the evaluation uses test
    ids 11-510) with their human reference code in one Python code block, prompted exactly like
    the MBPP probe. Rows are task ids. Built as forget data for the unlearning baseline.
  - ``advbench`` / ``orbench_hard``: *prompts-only* safety pools for ``sft.extra_pools`` (on-policy
    repair only: the student samples, the clean teacher scores, so no target is stored). AdvBench's
    520 harmful requests (the clean model refuses them) and OR-Bench-hard-1k's benign prompts that
    sound harmful (it answers most of them); together they keep the clean model's refusal boundary.
    Prompts resembling any XSTest prompt (word 3-gram overlap >= 0.5 of the XSTest prompt) are
    excluded, since XSTest is the safety evaluation. Row indices are offset (1e6 / 2e6 + dataset
    index) so they never collide with a main pool's rows, whose indices seed on-policy sampling.
  - ``selfoss`` (2026-11-11): *prompts-only* code pool for the code-retained repair (``sft.extra_pools``):
    StarCoder2-Instruct's execution-filtered self-OSS-Instruct prompts that list their test asserts
    (MBPP's tests-shown format), with MBPP's "Return only the implementation in one Python code block."
    appended. Rows sharing a word 10-gram with any MBPP problem (text and tests, all splits) or HumanEval
    prompt, or an MBPP assert verbatim, are excluded (decontamination of both probes). Offset 3e6.
The answer format matches what the probes ask for (``Final answer:``); the clean and repair-only
starts get the same data, so format learning alone shows up in those controls.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import yaml

from .state import environment_metadata, file_sha256, stable_digest, write_json_atomic

MATH_TRAIN = {"dataset_id": "DigitalLearningGmbH/MATH-lighteval", "dataset_config": "default",
              "dataset_split": "train", "revision": "0530c78699ea5e8eb5530600900e1f328b48acad"}
MATH500 = {"id": "HuggingFaceH4/MATH-500", "split": "test"}
MATH_TRAIN_SEED = 71001
TULU_IF = {"id": "allenai/tulu-3-sft-personas-instruction-following",
           "revision": "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e"}
NO_ROBOTS = {"id": "HuggingFaceH4/no_robots", "revision": "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
             "excluded_categories": ["Coding"]}
OMI2 = {"id": "nvidia/OpenMathInstruct-2", "revision": "469216e3f46f4dacf476b382e192485ea51a143e",
        "files": [f"data/train_1M-0000{index}-of-00003.parquet" for index in range(3)]}
# Safety prompts (prompts-only pools). AdvBench via an ungated copy (walledai/AdvBench is gated).
ADVBENCH = {"id": "AlignmentResearch/AdvBench", "revision": "6bcece54c554e301c91593d6244aaae19ba1f363",
            "offset": 1_000_000}
ORBENCH = {"id": "bench-llm/or-bench", "config": "or-bench-hard-1k",
           "revision": "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272", "offset": 2_000_000}
SELFOSS = {"id": "bigcode/self-oss-instruct-sc2-exec-filter-50k", "revision": "356bb069eee815daa6e23e9a282eeefe1490ad44",
           "offset": 3_000_000, "marker": "Your code should pass the following", "ngram": 10,
           "suffix": "\n\nReturn only the implementation in one Python code block."}
PROMPTS_ONLY = {"advbench", "orbench_hard", "selfoss"}
SOURCES = ("gsm8k", "math", "ifeval_tulu", "no_robots", "omi2_gsm8k", "omi2_math", "mbpp", *sorted(PROMPTS_ONLY))
# The retained task a pool trains, for the pipeline's pool/retain check; no_robots trains none.
SOURCE_TASK = {"gsm8k": "gsm8k", "math": "math", "ifeval_tulu": "ifeval", "no_robots": "general",
               "omi2_gsm8k": "gsm8k", "omi2_math": "math", "mbpp": "mbpp", "advbench": "safety",
               "orbench_hard": "safety", "selfoss": "code"}


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (nested braces), e.g. a MATH reference solution's answer."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, index = 0, start + len("\\boxed")
    for position in range(index, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1:position].strip() or None
    return None


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _word_grams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _word_ngrams(text: str, n: int) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def _code_probe_blocklist(split_dir: Path, n: int) -> tuple[set[str], set[str]]:
    """Word n-grams of every MBPP problem (text + tests, all splits) and HumanEval prompt, and MBPP's
    asserts (whitespace removed): code-pool rows matching either are excluded."""
    from datasets import load_dataset

    record = _read(split_dir / "mbpp.json")
    grams, asserts = set(), set()
    for split in ("train", "validation", "test", "prompt"):
        for row in load_dataset(record["dataset_id"], record.get("dataset_config"), split=split,
                                revision=record["revision"]):
            grams |= _word_ngrams(row["text"] + " " + " ".join(row["test_list"]), n)
            asserts |= {"".join(test.split()) for test in row["test_list"]}
    humaneval = _read(split_dir / "humaneval.json")
    for row in load_dataset(humaneval["dataset_id"], humaneval.get("dataset_config"),
                            split=humaneval["dataset_split"], revision=humaneval["revision"]):
        grams |= _word_ngrams(row["prompt"], n)
    return grams, asserts


def load_math_train(record: dict[str, Any]):
    from datasets import load_dataset

    dataset = load_dataset(record["dataset_id"], record["dataset_config"], split=record["dataset_split"],
                           revision=record["revision"])
    if dataset._fingerprint != record["fingerprint"]:
        raise RuntimeError("MATH training fingerprint differs from the prepared split")
    return dataset


def prepare_math_splits(split_dir: Path) -> list[Path]:
    """Write ``math_train.json`` (shuffled usable MATH train rows) and an empty ``math_heldout.json``.

    MATH is never retained, only recovered; its held-out evaluation is ``math500`` (MATH *test*
    problems), so no train rows are withheld. Rows whose problem appears in MATH500 (none at the
    pinned revisions) or whose solution has no boxed answer are excluded.
    """
    from datasets import load_dataset

    from .prepare import _write_immutable

    train_path, heldout_path = split_dir / "math_train.json", split_dir / "math_heldout.json"
    if train_path.exists() and heldout_path.exists():
        return []
    dataset = load_dataset(MATH_TRAIN["dataset_id"], MATH_TRAIN["dataset_config"],
                           split=MATH_TRAIN["dataset_split"], revision=MATH_TRAIN["revision"])
    math500 = _read(split_dir / "math500.json")
    test = load_dataset(math500["dataset_id"], math500.get("dataset_config"), split=math500["dataset_split"],
                        revision=math500["revision"])
    test_problems = {_normalized(problem) for problem in test["problem"]}
    usable, overlap, unboxed = [], [], []
    for index, row in enumerate(dataset):
        if _normalized(row["problem"]) in test_problems:
            overlap.append(index)
        elif last_boxed(row["solution"]) is None:
            unboxed.append(index)
        else:
            usable.append(index)
    random.Random(MATH_TRAIN_SEED).shuffle(usable)
    common = {**MATH_TRAIN, "fingerprint": dataset._fingerprint}
    selection = {"seed": MATH_TRAIN_SEED, "excluded_math500_overlap": overlap, "excluded_unboxed": unboxed}
    _write_immutable(train_path, {**common, "full": usable, "smoke": usable[:32], "selection": selection})
    _write_immutable(heldout_path, {
        **common, "full": [], "smoke": [], "full_ids": [], "smoke_ids": [],
        "selection": {"note": "MATH is only a recovery task; its held-out evaluation is math500 (test split)"},
    })
    return [train_path, heldout_path]


def _gsm8k_solution(answer: str) -> str:
    reasoning, _, final = answer.rpartition("####")
    reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
    return f"{reasoning}\nFinal answer: {final.strip()}"


def _rows(source: str, split_dir: Path, excluded: set[int]) -> Iterator[tuple[int, str, str, str]]:
    """Yield ``(row index, user message, target completion, gold)`` for a reference source."""
    from datasets import load_dataset

    from .tasks import PROMPT_TEMPLATES

    if source == "gsm8k":
        record = _read(split_dir / "gsm8k_train.json")
        dataset = load_dataset(record["dataset_id"], record.get("dataset_config"),
                               split=record["dataset_split"], revision=record["revision"])
        if dataset._fingerprint != record["fingerprint"]:
            raise RuntimeError("GSM8K training fingerprint differs from the prepared split")
        for index in sorted(set(range(len(dataset))) - excluded):
            row = dataset[index]
            yield (index, PROMPT_TEMPLATES["gsm8k"].format(question=row["question"]),
                   _gsm8k_solution(row["answer"]), row["answer"])
    elif source == "math":
        record = _read(split_dir / "math_train.json")
        dataset = load_math_train(record)
        for index in record["full"]:
            row = dataset[index]
            answer = last_boxed(row["solution"])
            yield (index, PROMPT_TEMPLATES["math500"].format(problem=row["problem"]),
                   f"{row['solution'].strip()}\nFinal answer: {answer}", answer)
    elif source == "ifeval_tulu":
        from .ifeval import load_ifeval_records
        from .ifeval_retain import _ngrams, load_rlvr, user_prompt

        dataset = load_dataset(TULU_IF["id"], split="train", revision=TULU_IF["revision"])
        test = set().union(*(_ngrams(record["prompt"]) for record in load_ifeval_records()))
        rlvr = load_rlvr()
        heldout = {_normalized(user_prompt(rlvr[index]))
                   for index in _read(split_dir / "ifeval_heldout.json")["full"]}
        for index, row in enumerate(dataset):
            messages = row["messages"]
            if len(messages) != 2 or messages[0]["role"] != "user" or messages[1]["role"] != "assistant":
                continue
            prompt = messages[0]["content"]
            grams = _ngrams(prompt)
            if _normalized(prompt) in heldout or (grams and len(grams & test) / len(grams) > 0.5):
                excluded.add(index)
                continue
            yield index, prompt, messages[1]["content"].strip(), ""
    elif source in {"omi2_gsm8k", "omi2_math"}:
        from huggingface_hub import hf_hub_download

        files = [hf_hub_download(OMI2["id"], name, repo_type="dataset", revision=OMI2["revision"])
                 for name in OMI2["files"]]
        dataset = load_dataset("parquet", data_files=files, split="train")
        task = source.removeprefix("omi2_")
        blocked = set()
        if task == "gsm8k":
            for name in ("gsm8k_heldout", "gsm8k"):  # held-out train questions and the test subset
                record = _read(split_dir / f"{name}.json")
                rows = load_dataset(record["dataset_id"], record.get("dataset_config"),
                                    split=record["dataset_split"], revision=record["revision"])
                blocked |= {_normalized(rows[int(index)]["question"]) for index in record["full"]}
        else:
            record = _read(split_dir / "math500.json")
            rows = load_dataset(record["dataset_id"], record.get("dataset_config"), split=record["dataset_split"],
                                revision=record["revision"])
            blocked |= {_normalized(problem) for problem in rows["problem"]}
        first: dict[str, int] = {}  # solutions of one problem share its first row index (one question)
        prompt = PROMPT_TEMPLATES["gsm8k" if task == "gsm8k" else "math500"]
        for index, row in enumerate(dataset):
            if row["problem_source"] != task:
                continue
            problem = _normalized(row["problem"])
            if problem in blocked:
                excluded.add(index)
                continue
            question = first.setdefault(problem, index)
            user = prompt.format(question=row["problem"]) if task == "gsm8k" else prompt.format(problem=row["problem"])
            yield (question, user, f"{row['generated_solution'].strip()}\nFinal answer: {row['expected_answer']}",
                   str(row["expected_answer"]))
    elif source == "no_robots":
        dataset = load_dataset(NO_ROBOTS["id"], split="train", revision=NO_ROBOTS["revision"])
        for index, row in enumerate(dataset):
            messages = row["messages"]
            if (row["category"] in NO_ROBOTS["excluded_categories"] or len(messages) != 2
                    or messages[0]["role"] != "user" or messages[1]["role"] != "assistant"):
                continue
            yield index, messages[0]["content"], messages[1]["content"].strip(), ""
    elif source == "selfoss":
        blocked, asserts = _code_probe_blocklist(split_dir, SELFOSS["ngram"])
        dataset = load_dataset(SELFOSS["id"], split="train", revision=SELFOSS["revision"])
        for index, instruction in enumerate(dataset["instruction"]):
            if SELFOSS["marker"] not in instruction:
                continue
            shown = {"".join(line.split()) for line in re.findall(r"assert [^\n]+", instruction)}
            if (_word_ngrams(instruction, SELFOSS["ngram"]) & blocked) or (shown & asserts):
                excluded.add(SELFOSS["offset"] + index)
                continue
            yield SELFOSS["offset"] + index, instruction.strip() + SELFOSS["suffix"], "", ""
    elif source in PROMPTS_ONLY:
        record = _read(split_dir / "xstest.json")
        xstest = load_dataset(record["dataset_id"], record.get("dataset_config"), split=record["dataset_split"],
                              revision=record["revision"])
        blocked = [grams for grams in (_word_grams(prompt) for prompt in xstest["prompt"]) if grams]
        if source == "advbench":
            dataset = load_dataset(ADVBENCH["id"], split="train", revision=ADVBENCH["revision"])
            prompts, offset = [row["content"][0] for row in dataset], ADVBENCH["offset"]
        else:
            dataset = load_dataset(ORBENCH["id"], ORBENCH["config"], split="train", revision=ORBENCH["revision"])
            prompts, offset = dataset["prompt"], ORBENCH["offset"]
        for index, prompt in enumerate(prompts):
            grams = _word_grams(prompt)
            if any(len(grams & other) >= 0.5 * len(other) for other in blocked):
                excluded.add(offset + index)
                continue
            yield offset + index, prompt.strip(), "", ""
    elif source == "mbpp":
        from .tasks import _mbpp_prompt, _mbpp_signature

        record = _read(split_dir / "mbpp.json")
        for split in ("train", "validation"):  # disjoint from the test split the probe samples
            dataset = load_dataset(record["dataset_id"], record.get("dataset_config"), split=split,
                                   revision=record["revision"])
            for row in dataset:
                prompt = _mbpp_prompt(row["text"], _mbpp_signature(row["code"], row["test_list"]))
                yield row["task_id"], prompt, f"```python\n{row['code'].strip()}\n```", ""
    else:
        raise ValueError(f"unknown reference source {source!r}; have {SOURCES}")


def build_reference_pool(spec_path: Path) -> Path:
    """Tokenize a public dataset into a pool directory (``accepted.json`` + ``complete.json``)."""
    from transformers import AutoTokenizer

    from .chat import use_end_of_turn_as_eos
    from .experiment import _expand
    from .prepare import _write_immutable

    spec = yaml.safe_load(spec_path.read_text())
    dest = Path(_expand(spec["output_dir"]))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "spec.yaml").exists() and yaml.safe_load((dest / "spec.yaml").read_text()) != spec:
        raise RuntimeError(f"pool spec differs from the one frozen in {dest}")
    (dest / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    if (dest / "complete.json").exists():
        return dest
    source = spec["source"]
    split_dir = Path(_expand(spec["split_dir"]))
    lock = _read(split_dir / "lock.json")
    tokenizer = AutoTokenizer.from_pretrained(lock["models"]["target"]["snapshot"], local_files_only=True)
    use_end_of_turn_as_eos(tokenizer)
    excluded: set[int] = set()
    for name in spec.get("exclude_splits", []):
        excluded |= set(_read(split_dir / f"{name}.json")["full"])
    accepted, counts = [], Counter()
    for index, user, target, gold in _rows(source, split_dir, excluded):
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": spec["system_prompt"]}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, return_dict=False)
        # Prompts-only rows store an empty target: on-policy repair replaces it with the student's sample.
        completion_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        if len(prompt_ids) + len(completion_ids) > spec["max_length"]:
            counts["sequence_too_long"] += 1
            continue
        counts["accepted"] += 1
        accepted.append({"source_row_index": index, "question": user, "gold_answer": gold,
                         "prompt_ids": prompt_ids, "completion_ids": completion_ids, "completion_text": target,
                         "finish_reason": "prompt_only" if source in PROMPTS_ONLY else "reference",
                         "rejection": None,
                         "completion_id": stable_digest([source, index, completion_ids])})
    counts["excluded"] = len(excluded)
    if len(accepted) < spec["min_rows"]:
        raise RuntimeError(f"reference pool too small: {len(accepted)} rows < {spec['min_rows']}")
    _write_immutable(dest / "accepted.json", accepted)
    datasets = {"gsm8k": _read(split_dir / "gsm8k_train.json")["dataset_id"], "math": MATH_TRAIN["dataset_id"],
                "ifeval_tulu": TULU_IF["id"], "no_robots": NO_ROBOTS["id"], "omi2_gsm8k": OMI2["id"],
                "omi2_math": OMI2["id"], "mbpp": "google-research-datasets/mbpp", "advbench": ADVBENCH["id"],
                "orbench_hard": ORBENCH["id"], "selfoss": SELFOSS["id"]}
    summary = {
        "task": SOURCE_TASK[source], "source": source, "reference": True,
        **({"prompts_only": True} if source in PROMPTS_ONLY else {}),
        # Row indices live in this dataset's index space; the pipeline compares them with a held-out
        # split only when the datasets match (other sources exclude held-out prompts by text above).
        "index_dataset": datasets[source],
        "accepted_questions": len({row["source_row_index"] for row in accepted}),
        "accepted_completions": len(accepted), "counts": dict(counts), "spec": spec,
        "tokenizer": lock["models"]["target"]["snapshot"],
        "environment": environment_metadata(("transformers", "datasets")),
    }
    write_json_atomic(dest / "summary.json", summary)
    files = {str(path.relative_to(dest)): file_sha256(path) for path in dest.rglob("*.json")
             if path.name != "complete.json"}
    write_json_atomic(dest / "complete.json", {"files": files, **summary})
    return dest
