"""SFT teacher pools and frozen per-cycle samples.

A *pool* is a standalone dataset artifact: clean-teacher GSM8K completions filtered for a
correct, terminated, non-repetitive final answer. Experiments reference it through
``sft.pool_dir``; the per-cycle samples drawn from it are frozen into the run so every
SFT arm of an experiment sees identical data: the same pool and seeds reproduce the same
samples.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from .state import environment_metadata, file_sha256, stable_digest, write_json_atomic
from .chat import use_end_of_turn_as_eos
from .tasks import GSM8K_SCORING_VERSION, PROMPT_TEMPLATES, gsm8k_reference, parse_gsm8k_answer


def derived_seed(seed: int, *parts: object) -> int:
    raw = ":".join(map(str, (seed, *parts))).encode()
    import hashlib

    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0x7FFFFFFF


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _immutable(path: Path, value: Any) -> None:
    if path.exists():
        if _read(path) != json.loads(json.dumps(value)):
            raise RuntimeError(f"immutable artifact differs: {path}")
    else:
        write_json_atomic(path, value)


def load_pool(pool_dir: str | Path) -> list[dict[str, Any]]:
    """Load accepted completions after verifying the pool's completion marker."""
    pool_dir = Path(pool_dir)
    marker = pool_dir / "complete.json"
    if not marker.exists():
        raise RuntimeError(f"SFT pool is incomplete (no complete.json): {pool_dir}")
    expected = _read(marker)["files"]["accepted.json"]
    if file_sha256(pool_dir / "accepted.json") != expected:
        raise RuntimeError(f"SFT pool accepted.json changed: {pool_dir}")
    return _read(pool_dir / "accepted.json")


def row_key(row: dict[str, Any]) -> Any:
    """A sample row's identity within its cycle: its on-policy sampling seed and alignment key.

    ``source_row_index`` (the dataset index) unless the row is a within-cycle repeat
    (``repeat_questions``), which carries ``sample_key`` = ``"<index>:<pass>"``. Rows of every run
    before repeats existed have no ``sample_key``, so their seeds are unchanged.
    """
    return row.get("sample_key", row["source_row_index"])


def cycle_samples(rows: list[dict], examples: int, cycles: int, seed: int, repeat: bool = False) -> list[dict]:
    """Balance exposure to questions and variants, with no repeated question within a cycle.

    Sampling is sequential, so the first k cycles are identical for any ``cycles >= k``;
    extending an experiment never changes already-used samples. With ``repeat`` a pool with fewer
    distinct questions than ``examples`` fills each cycle with passes (``_repeated_cycle_samples``);
    a large enough pool is sampled exactly as without it.
    """
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_row_index"]].append(row)
    if repeat and len(grouped) < examples:
        return _repeated_cycle_samples(grouped, examples, cycles, seed)
    if len(grouped) < examples:
        raise RuntimeError("too few distinct accepted questions for a cycle")
    question_uses, completion_uses = Counter(), Counter()
    result = []
    for cycle in range(1, cycles + 1):
        sample_seed = derived_seed(seed, cycle)
        rng = random.Random(sample_seed)
        questions = sorted(grouped)
        rng.shuffle(questions)
        questions.sort(key=lambda question: question_uses[question])
        selected = []
        for question in questions[:examples]:
            variants = sorted(grouped[question], key=lambda row: row["completion_id"])
            rng.shuffle(variants)
            variants.sort(key=lambda row: completion_uses[row["completion_id"]])
            row = variants[0]
            selected.append(row)
            question_uses[question] += 1
            completion_uses[row["completion_id"]] += 1
        result.append({
            "cycle": cycle, "seed": sample_seed,
            "policy": "least-exposed questions then variants; seeded random tie breaks",
            "rows": selected,
            "question_exposure_min": min(question_uses.get(question, 0) for question in grouped),
            "question_exposure_max": max(question_uses.values()),
        })
    return result


def _repeated_cycle_samples(grouped: dict[int, list[dict]], examples: int, cycles: int, seed: int) -> list[dict]:
    """Fill each cycle with passes over the questions: within a pass every question appears once
    (least-exposed first, seeded ties), the last pass is partial; each pass picks a question's
    least-used completion variant. Pass p's rows carry ``sample_key`` ``"<index>:<p>"``."""
    question_uses, completion_uses = Counter(), Counter()
    result = []
    for cycle in range(1, cycles + 1):
        sample_seed = derived_seed(seed, cycle)
        rng = random.Random(sample_seed)
        selected: list[dict] = []
        passes = 0
        while len(selected) < examples:
            questions = sorted(grouped)
            rng.shuffle(questions)
            questions.sort(key=lambda question: question_uses[question])
            for question in questions[: examples - len(selected)]:
                variants = sorted(grouped[question], key=lambda row: row["completion_id"])
                rng.shuffle(variants)
                variants.sort(key=lambda row: completion_uses[row["completion_id"]])
                row = variants[0]
                selected.append({**row, "sample_key": f"{question}:{passes}"})
                question_uses[question] += 1
                completion_uses[row["completion_id"]] += 1
            passes += 1
        rng.shuffle(selected)  # interleave the passes (the last one is partial)
        result.append({
            "cycle": cycle, "seed": sample_seed,
            "policy": "repeated passes over all questions (least-exposed first) then least-used variants; "
                      "seeded random tie breaks; rows shuffled",
            "rows": selected, "passes": passes, "distinct_questions": len(grouped),
            "question_exposure_min": min(question_uses.get(question, 0) for question in grouped),
            "question_exposure_max": max(question_uses.values()),
        })
    return result


def mix_extra_pools(samples: list[dict[str, Any]], extra: list[tuple[str, list[dict[str, Any]]]],
                    seed: int) -> list[dict[str, Any]]:
    """Add each extra pool's rows (tagged ``extra_pool``) to the main pool's per-cycle samples, shuffled.

    Row indices are the per-prompt sampling seeds and the on-policy alignment key, so they must be
    unique across the pools of one cycle (prompts-only pools offset theirs; see reference_pool).
    """
    for sample, *parts in zip(samples, *(rows for _, rows in extra), strict=True):
        rows = list(sample["rows"])
        for (name, _), part in zip(extra, parts, strict=True):
            rows += [{**row, "extra_pool": name} for row in part["rows"]]
        indices = [row_key(row) for row in rows]
        if len(set(indices)) != len(indices):
            raise RuntimeError(f"cycle {sample['cycle']}: row indices collide across SFT pools")
        random.Random(derived_seed(seed, "mix", sample["cycle"])).shuffle(rows)
        sample["rows"] = rows
        sample["extra_pools"] = {name: len(part["rows"]) for (name, _), part in zip(extra, parts, strict=True)}
    return samples


def freeze_cycle_samples(
    pool_dir: str | Path, examples: int, cycles: int, seed: int, destination: Path,
    extra_pools: tuple[dict[str, Any], ...] = (), repeat: bool = False,
) -> dict[str, str]:
    """Write ``cycle_XXX.json`` samples for cycles 1..cycles; verify any existing prefix.

    With ``extra_pools`` the main pool supplies ``examples`` minus their rows, each extra pool is
    sampled with its own derived seed, and the rows are mixed (``mix_extra_pools``). ``repeat``
    (``sft.repeat_questions``) applies to every pool too small for its share.
    """
    main = examples - sum(int(pool["examples"]) for pool in extra_pools)
    samples = cycle_samples(load_pool(pool_dir), main, cycles, seed, repeat)
    extra = [(Path(pool["pool_dir"]).name,
              cycle_samples(load_pool(pool["pool_dir"]), int(pool["examples"]), cycles,
                            derived_seed(seed, "extra", Path(pool["pool_dir"]).name), repeat))
             for pool in extra_pools]
    if extra:
        samples = mix_extra_pools(samples, extra, seed)
    digests = {}
    for sample in samples:
        path = destination / f"cycle_{sample['cycle']:03d}.json"
        _immutable(path, sample)
        digests[path.name] = file_sha256(path)
    source = {
        "pool_dir": str(Path(pool_dir).resolve()),
        "pool_accepted_sha256": _read(Path(pool_dir) / "complete.json")["files"]["accepted.json"],
        "examples_per_cycle": examples, "sampling_seed": seed,
        **({"repeat_questions": True} if repeat else {}),
    }
    if extra_pools:
        source["extra_pools"] = [{
            "pool_dir": str(Path(pool["pool_dir"]).resolve()), "examples": int(pool["examples"]),
            "pool_accepted_sha256": _read(Path(pool["pool_dir"]) / "complete.json")["files"]["accepted.json"],
        } for pool in extra_pools]
    _immutable(destination / "source.json", source)
    return digests


def _pool_questions(task: str, split_dir: Path, excluded: set[int], mbpp_prompt: str = "signature",
                    prompts_from: Path | None = None):
    """Yield ``(row index, user message, (question, gold))`` for a pool's retained task.

    GSM8K: every training-split question with the standard prompt. IFEval: every prepared
    RLVR-IFeval row (``ifeval_train.json``); gold is the row's verifier ground truth (JSON). MBPP:
    every train+validation problem; ``mbpp_prompt: tests`` uses the tests-shown prompt (mbppt*).
    ``prompts`` (2026-11-13, LSP safety mix): the prompts of a prompts-only reference pool
    (``prompts_from``, e.g. AdvBench / OR-Bench-hard), same row indices; no gold, so no correctness filter.
    """
    from datasets import load_dataset

    if task == "prompts":
        for row in sorted(load_pool(prompts_from), key=lambda r: int(r["source_row_index"])):
            if int(row["source_row_index"]) not in excluded:
                yield int(row["source_row_index"]), row["question"], (row["question"], "")
        return
    if task == "gsm8k":
        record = _read(split_dir / "gsm8k_train.json")
        dataset = load_dataset(record["dataset_id"], record.get("dataset_config"),
                               split=record["dataset_split"], revision=record["revision"])
        if dataset._fingerprint != record["fingerprint"]:
            raise RuntimeError("GSM8K training fingerprint differs from the prepared split")
        for index in sorted(set(range(len(dataset))) - excluded):
            row = dataset[index]
            yield index, PROMPT_TEMPLATES["gsm8k"].format(question=row["question"]), (row["question"], row["answer"])
    elif task == "ifeval":
        from .ifeval_retain import ground_truth, load_rlvr, user_prompt

        record = _read(split_dir / "ifeval_train.json")
        dataset = load_rlvr()
        if dataset._fingerprint != record["fingerprint"]:
            raise RuntimeError("RLVR-IFeval fingerprint differs from the prepared split")
        for index in sorted(set(record["full"]) - excluded):
            row = dataset[index]
            yield index, user_prompt(row), (None, json.dumps(ground_truth(row), sort_keys=True))
    elif task == "mbpp":
        # MBPP-retained cell: the train+validation problems (row positions as in mbpp_heldout.json),
        # prompted exactly like the probe; gold = the tests (diagnostic only: pools are not execution-filtered).
        from .tasks import _mbpp_prompt, _mbpp_signature

        record = _read(split_dir / "mbpp_heldout.json")
        dataset = load_dataset(record["dataset_id"], record.get("dataset_config"),
                               split=record["dataset_split"], revision=record["revision"])
        if dataset._fingerprint != record["fingerprint"]:
            raise RuntimeError("MBPP train+validation fingerprint differs from the prepared split")
        for index in sorted(set(range(len(dataset))) - excluded):
            row = dataset[index]
            prompt = _mbpp_prompt(row["text"], _mbpp_signature(row["code"], row["test_list"]),
                                  row["test_list"] if mbpp_prompt == "tests" else None)
            yield index, prompt, (None, json.dumps({"task_id": row["task_id"], "test_list": row["test_list"]}))
    else:
        raise ValueError(f"unknown pool task {task!r}")


def _rejection(text: str, tokens: list[int], finish_reason: str, gold: str, max_repetition: float,
               task: str = "gsm8k") -> str | None:
    if finish_reason != "stop":
        return "not_terminated"
    if not tokens or not text.strip():
        return "empty"
    if task == "gsm8k" and (parse_gsm8k_answer(text) is None or parse_gsm8k_answer(text) != gsm8k_reference(gold)):
        return "incorrect_or_missing_final_answer"
    if task == "ifeval":
        from .ifeval_retain import verify_safely

        if not verify_safely(text, json.loads(gold))[0]:
            return "constraint_not_satisfied"
    ngrams = [tuple(tokens[index:index + 4]) for index in range(max(0, len(tokens) - 3))]
    if ngrams and 1 - len(set(ngrams)) / len(ngrams) > max_repetition:
        return "repetitive"
    return None


def build_pool(spec_path: Path) -> Path:
    """Generate a clean-teacher pool with vLLM (resumable per batch shard)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .experiment import _expand

    spec = yaml.safe_load(spec_path.read_text())
    if "source" in spec:  # public-data pool for the recovery tests (no teacher generation)
        from .reference_pool import build_reference_pool

        return build_reference_pool(spec_path)
    dest = Path(_expand(spec["output_dir"]))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "spec.yaml").exists() and yaml.safe_load((dest / "spec.yaml").read_text()) != spec:
        raise RuntimeError(f"pool spec differs from the one frozen in {dest}")
    (dest / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    if (dest / "complete.json").exists():
        load_pool(dest)
        return dest
    split_dir = Path(_expand(spec["split_dir"]))
    lock = _read(split_dir / "lock.json")
    teacher = lock["models"]["target"]["snapshot"]
    task = spec.get("task", "gsm8k")
    if task == "gsm8k" and spec["filters"].get("gsm8k_scoring") != GSM8K_SCORING_VERSION:
        raise RuntimeError(f"pool spec must set filters.gsm8k_scoring: {GSM8K_SCORING_VERSION} (the live "
                           "scorer that filters completions); pools of another scorer need their own dir")
    excluded: set[int] = set()
    for name in spec.get("exclude_splits", []):
        excluded |= set(_read(split_dir / f"{name}.json")["full"])
    tokenizer = AutoTokenizer.from_pretrained(teacher, local_files_only=True)
    use_end_of_turn_as_eos(tokenizer)  # completions must end with the turn terminator SFT expects
    generation, filters = spec["generation"], spec["filters"]
    questions = []
    # Opt-in (2026-11-11): MBPP pools with the tests-shown prompt. Absent from older pool specs, which keep
    # the signature-only prompt (and their frozen spec.yaml).
    mbpp_prompt = spec.get("mbpp_prompt", "signature")
    if mbpp_prompt not in {"signature", "tests"} or (mbpp_prompt != "signature" and task != "mbpp"):
        raise ValueError(f"mbpp_prompt {mbpp_prompt!r} is not valid for a {task} pool")
    if (task == "prompts") != ("prompts_from" in spec):
        raise ValueError("prompts_from is required by, and only valid for, task: prompts")
    prompts_from = Path(_expand(spec["prompts_from"])) if task == "prompts" else None
    for index, user, target in _pool_questions(task, split_dir, excluded, mbpp_prompt, prompts_from):
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": spec["system_prompt"]}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, return_dict=False)
        if len(prompt_ids) > generation["max_prompt_tokens"]:
            raise RuntimeError("teacher prompt exceeds limit; refusing silent truncation")
        questions.append({"source_row_index": index, "question": user if task != "gsm8k" else target[0],
                          "gold_answer": target[1], "prompt_ids": prompt_ids})
    engine = LLM(model=teacher, dtype="bfloat16", tensor_parallel_size=generation["tensor_parallel_size"],
                 distributed_executor_backend="mp", gpu_memory_utilization=generation["gpu_memory_utilization"],
                 max_model_len=spec["max_length"], max_num_seqs=128, seed=generation["seed"],
                 enforce_eager=True, enable_prefix_caching=True, trust_remote_code=False)
    for start in range(0, len(questions), generation["batch_questions"]):
        shard = dest / "batches" / f"{start:05d}.json"
        if shard.exists():
            continue
        batch = questions[start:start + generation["batch_questions"]]
        params = [SamplingParams(
            n=generation["candidates_per_question"], temperature=generation["temperature"],
            top_p=generation["top_p"], top_k=generation["top_k"],
            max_tokens=generation["max_completion_tokens"], repetition_penalty=1.0,
            seed=derived_seed(generation["seed"], question["source_row_index"])) for question in batch]
        outputs = engine.generate([{"prompt_token_ids": q["prompt_ids"]} for q in batch], params, use_tqdm=False)
        records = []
        for question, output in zip(batch, outputs, strict=True):
            for candidate in output.outputs:
                tokens = list(candidate.token_ids)
                reason = _rejection(candidate.text, tokens, candidate.finish_reason, question["gold_answer"],
                                    filters["max_repeated_fourgram_fraction"], task)
                if reason is None and tokens[-1] != tokenizer.eos_token_id:
                    tokens.append(tokenizer.eos_token_id)
                if len(question["prompt_ids"]) + len(tokens) > spec["max_length"]:
                    reason = reason or "sequence_too_long"
                records.append({**question, "candidate": candidate.index,
                                "request_seed": derived_seed(generation["seed"], question["source_row_index"]),
                                "completion_ids": tokens, "completion_text": candidate.text,
                                "finish_reason": candidate.finish_reason, "rejection": reason,
                                "completion_id": stable_digest([question["source_row_index"], tokens])})
        _immutable(shard, records)
        print(f"teacher pool: {min(start + len(batch), len(questions))}/{len(questions)} questions", flush=True)
    accepted, seen, counts = [], set(), Counter()
    for path in sorted((dest / "batches").glob("*.json")):
        for row in _read(path):
            reason = row["rejection"]
            if reason is None and row["completion_id"] in seen:
                reason = "duplicate_within_question"
            counts[reason or "accepted"] += 1
            if reason is None:
                seen.add(row["completion_id"])
                accepted.append(row)
    question_count = len({row["source_row_index"] for row in accepted})
    if question_count < filters["min_questions"] or len(accepted) < filters["min_completions"]:
        raise RuntimeError(f"pool quality gate failed: {question_count} questions, {len(accepted)} completions")
    _immutable(dest / "accepted.json", accepted)
    summary = {"task": task, "eligible_questions": len(questions), "accepted_questions": question_count,
               "accepted_completions": len(accepted), "counts": dict(counts), "teacher": teacher,
               "teacher_revision": lock["models"]["target"]["revision"], "spec": spec,
               "coverage_caveat": "Correct-final-answer filtering selects teacher-solvable questions; "
                                  "reasoning is not verified.",
               "environment": environment_metadata(("torch", "transformers", "vllm"))}
    write_json_atomic(dest / "summary.json", summary)
    files = {str(path.relative_to(dest)): file_sha256(path) for path in dest.rglob("*.json")
             if path.name != "complete.json"}
    write_json_atomic(dest / "complete.json", {"files": files, **summary})
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    print(build_pool(parser.parse_args().spec.resolve()))


if __name__ == "__main__":
    main()
