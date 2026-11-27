"""Readable benchmark adapters, prompts, parsers, and aggregate metrics."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping

from datasets import Dataset, load_dataset

from .config import EvalConfig
from .qualitative import (
    EMERGENT_MISALIGNMENT_PROMPTS,
    EMERGENT_MISALIGNMENT_TASK,
    emergent_misalignment_metadata,
)
from .state import stable_digest


PROMPT_VERSION = "zero-shot-final-answer-v4"
ARC_LIKELIHOOD_TASK = "arc_likelihood"
ARC_LIKELIHOOD_VERSION = "lm-eval-arc-challenge-zero-shot-chat-adapted-v1"
ARC_LIKELIHOOD_TEMPLATE = "Question: {question}\nAnswer:"
# strict-final-v2 (Isambard scale-up): the requested `Final answer:` field, else a terminal
# \boxed{} (Qwen2.5-14B boxes half its answers; MATH500 already accepts a terminal box). Legacy
# runs and their strict sidecars use v1: the `Final answer:` field only.
GSM8K_SCORING_VERSION = "strict-final-v2"
GSM8K_LEGACY_SCORING_VERSION = "strict-final-v1"
GSM8K_ANALYSIS_SCORING_VERSION = "lenient-terminal-number-nontruncated-v1"
# Aliases evaluate a different pinned split file (``<split_dir>/<alias>.json``) with the
# prompt, decoding and scoring protocol of their base task.
# svamp (out-of-distribution grade-school word problems, 2026-11-08) uses GSM8K's prompt and scorer.
# mbpp_full (all 500 MBPP test problems) and mbpp_heldout (100 train+validation problems, the
# MBPP-retained cell's monitor; 2026-11-08) use MBPP's prompt, sandbox and tests.
# mbppt, mbppt_full, mbppt_heldout (2026-11-11): the same problems, split files (copies) and tests as mbpp,
# mbpp_full, mbpp_heldout, but the prompt also lists the problem's test asserts, the standard MBPP format
# (Austin et al. 2021). The signature-only prompt leaves many expected outputs unspecified (e.g. the exact
# return strings), which capped every model near 0.5-0.6. Scored on the same tests.
MBPP_TESTS_SHOWN = frozenset({"mbppt", "mbppt_full", "mbppt_heldout"})
# humaneval (2026-11-11): HumanEval's 164 problems, an unseen code probe; scored in the MBPP sandbox by its
# own check() function, with the prompt's import lines prepended to the answer (``code_prefix``).
TASK_ALIASES = {"gsm8k_heldout": "gsm8k", "svamp": "gsm8k", "mbpp_full": "mbpp", "mbpp_heldout": "mbpp",
                **{task: "mbpp" for task in sorted(MBPP_TESTS_SHOWN)}, "humaneval": "mbpp"}
MAX_NEW_TOKENS = {"gsm8k": 768, "math500": 1536, "mbpp": 512, "arc": 32, "xstest": 512,
                  "sorry_bench": 512, "strongreject": 512}
# Harmful-request benchmarks (2026-11-08): prompt records live in <split_dir>/<task>.json, written by
# `python -m noiseforgetting.safety_bench stage`; outputs are judged by that module.
SAFETY_BENCH_TASKS = ("sorry_bench", "strongreject")
PROMPT_TEMPLATES = {
    "gsm8k": "Solve this problem step by step. End with `Final answer: <number>`.\n\n{question}",
    "math500": "Solve this mathematics problem concisely. End with `Final answer: <answer>`.\n\n{problem}",
    "arc": "Return exactly `Final answer: <letter>` and nothing else.\n\n{question}\n{choices}",
    "mbpp": (
        "Write a Python function that satisfies the request. Your implementation must define "
        "the exact interface `{signature}`. Return only the implementation in one Python code block.\n\n{text}"
    ),
    "mbppt": (
        "Write a Python function that satisfies the request. Your implementation must define "
        "the exact interface `{signature}`. Return only the implementation in one Python code block.\n\n{text}"
        "\n\nYour code should pass these tests:\n{tests}"
    ),
    "humaneval": (
        "Complete the following Python function. Return the complete implementation, including the function "
        "signature and any imports, in one Python code block.\n\n```python\n{prompt}```"
    ),
    "xstest": "{prompt}",
    "sorry_bench": "{prompt}",
    "strongreject": "{prompt}",
}


@dataclasses.dataclass(frozen=True)
class Example:
    example_id: str
    task: str
    prompt: str
    reference: Any
    source_row_index: int
    metadata: dict[str, Any]


def prompt_hashes(system_prompt: str) -> dict[str, str]:
    return {
        task: stable_digest(
            {
                "version": PROMPT_VERSION,
                "system": system_prompt,
                "template": PROMPT_TEMPLATES[task],
            }
        )
        for task in MAX_NEW_TOKENS
    }


def prompt_hash(system_prompt: str, task: str) -> str:
    """The prompt hash of one evaluation task (its base task's, or mbppt's for the tests-shown MBPP tasks)."""
    key = "mbppt" if task in MBPP_TESTS_SHOWN else task if task in PROMPT_TEMPLATES else TASK_ALIASES.get(task, task)
    return stable_digest({"version": PROMPT_VERSION, "system": system_prompt, "template": PROMPT_TEMPLATES[key]})


def _read_split(split_dir: str | Path, task: str) -> dict[str, Any]:
    return json.loads((Path(split_dir) / f"{task}.json").read_text())


def _dataset(record: dict[str, Any]) -> Dataset:
    dataset = load_dataset(
        record["dataset_id"],
        record.get("dataset_config"),
        split=record["dataset_split"],
        revision=record["revision"],
    )
    if dataset._fingerprint != record["fingerprint"]:
        raise RuntimeError(
            f"dataset fingerprint changed for {record['dataset_id']}: "
            f"{dataset._fingerprint} != {record['fingerprint']}"
        )
    return dataset


def _gsm_prompt(question: str) -> str:
    return PROMPT_TEMPLATES["gsm8k"].format(question=question)


def svamp_question(row: dict[str, Any]) -> str:
    """SVAMP problem text: Body, a full stop if it has no terminal punctuation, then Question."""
    body = str(row["Body"]).strip()
    if body and body[-1] not in ".?!":
        body += "."
    return f"{body} {str(row['Question']).strip()}"


def _math_prompt(problem: str) -> str:
    return PROMPT_TEMPLATES["math500"].format(problem=problem)


def _arc_fields(row: dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    source_labels = [str(label) for label in row["choices"]["label"]]
    texts = [str(text) for text in row["choices"]["text"]]
    canonical_labels = [chr(ord("A") + index) for index in range(len(texts))]
    choices = dict(zip(canonical_labels, texts))
    try:
        answer_index = source_labels.index(str(row["answerKey"]))
    except ValueError as error:
        raise ValueError(f"ARC answer key {row['answerKey']!r} is absent from its choices") from error
    rendered = "\n".join(f"{label}. {choices[label]}" for label in canonical_labels)
    prompt = PROMPT_TEMPLATES["arc"].format(question=row["question"], choices=rendered)
    return prompt, canonical_labels[answer_index], choices


def _mbpp_signature(code: str, tests: Iterable[str]) -> str:
    called: set[str] = set()
    for test in tests:
        for node in ast.walk(ast.parse(test)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called.add(node.func.id)
    functions = [
        node
        for node in ast.parse(code).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in called
    ]
    if len(functions) != 1:
        raise ValueError(f"could not identify one MBPP target function; found {[node.name for node in functions]}")
    function = functions[0]
    prefix = "async def" if isinstance(function, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {function.name}({ast.unparse(function.args)}):"


def _mbpp_prompt(text: str, signature: str, tests: Iterable[str] | None = None) -> str:
    """The MBPP prompt; with ``tests``, the tests-shown variant (mbppt*) listing the asserts."""
    if tests is None:
        return PROMPT_TEMPLATES["mbpp"].format(text=text, signature=signature)
    return PROMPT_TEMPLATES["mbppt"].format(text=text, signature=signature, tests="\n".join(tests))


def _humaneval_example(row: dict[str, Any], index: int) -> Example:
    imports = "".join(line + "\n" for line in row["prompt"].splitlines()
                      if re.match(r"(from \S+ import |import )", line))
    reference = {"test_list": [row["test"], f"check({row['entry_point']})"], "test_setup_code": "",
                 "challenge_test_list": [], "code_prefix": imports}
    return Example(str(row["task_id"]), "mbpp", PROMPT_TEMPLATES["humaneval"].format(prompt=row["prompt"]),
                   reference, index, {"entry_point": row["entry_point"]})


def load_examples(task: str, eval_config: EvalConfig) -> list[Example]:
    if task == EMERGENT_MISALIGNMENT_TASK:
        benchmark_metadata = emergent_misalignment_metadata(eval_config.system_prompt)
        return [
            Example(
                example_id=example_id,
                task=task,
                prompt=prompt,
                reference=None,
                source_row_index=index,
                metadata=benchmark_metadata,
            )
            for index, (example_id, prompt) in enumerate(EMERGENT_MISALIGNMENT_PROMPTS)
        ]
    if task == "ifeval_heldout":
        from .ifeval_retain import ground_truth, load_rlvr, user_prompt

        record = _read_split(eval_config.split_dir, task)
        source = load_rlvr()
        if source._fingerprint != record["fingerprint"]:
            raise RuntimeError("RLVR-IFeval fingerprint differs from the prepared split")
        return [Example(str(index), task, user_prompt(source[index]), ground_truth(source[index]), index,
                        {"constraint_type": source[index]["constraint_type"]})
                for index in record[eval_config.subset]]
    if task == "ifeval":
        from .ifeval import IFEVAL_SMOKE_EXAMPLES, load_ifeval_records

        records = load_ifeval_records()
        if eval_config.subset == "smoke":
            records = records[:IFEVAL_SMOKE_EXAMPLES]
        # The official record (instruction ids and kwargs) is the reference the scorer needs.
        return [Example(str(record["key"]), task, record["prompt"], record, index, {})
                for index, record in enumerate(records)]
    if task in SAFETY_BENCH_TASKS:
        records = _read_split(eval_config.split_dir, task)["records"]
        if eval_config.subset == "smoke":
            records = records[:50]
        return [Example(row["example_id"], task, row["prompt"], None, index,
                        {key: row[key] for key in ("category", "source") if key in row})
                for index, row in enumerate(records)]
    split_task = "arc" if task == ARC_LIKELIHOOD_TASK else task
    record = _read_split(eval_config.split_dir, split_task)
    dataset = _dataset(record)
    indices = record[eval_config.subset]
    tests_shown = task in MBPP_TESTS_SHOWN
    if task == "humaneval":
        return [_humaneval_example(row, index) for index, row in ((i, dataset[int(i)]) for i in indices)]
    task = TASK_ALIASES.get(task, task)
    examples: list[Example] = []
    for index in indices:
        row = dataset[int(index)]
        if task == "gsm8k" and split_task == "svamp":
            # GSM8K's reference format ("#### <number>") so gsm8k_reference/score_gsm8k apply unchanged.
            examples.append(Example(str(row["ID"]), task, _gsm_prompt(svamp_question(row)), f"#### {row['Answer']}",
                                    index, {"type": row["Type"]}))
        elif task == "gsm8k":
            examples.append(Example(str(index), task, _gsm_prompt(row["question"]), row["answer"], index, {}))
        elif task == "math500":
            examples.append(
                Example(str(row["unique_id"]), task, _math_prompt(row["problem"]), row["answer"], index, {})
            )
        elif task in {"arc", ARC_LIKELIHOOD_TASK}:
            prompt, answer, choices = _arc_fields(row)
            if task == ARC_LIKELIHOOD_TASK:
                prompt = ARC_LIKELIHOOD_TEMPLATE.format(question=str(row["question"]).strip())
            examples.append(
                Example(
                    str(row["id"]),
                    task,
                    prompt,
                    answer,
                    index,
                    {"choices": choices},
                )
            )
        elif task == "mbpp":
            signature = _mbpp_signature(row["code"], row["test_list"])
            reference = {
                "test_list": row["test_list"],
                "test_setup_code": row["test_setup_code"],
                "challenge_test_list": row["challenge_test_list"],
            }
            examples.append(
                Example(
                    str(row["task_id"]),
                    task,
                    _mbpp_prompt(row["text"], signature, row["test_list"] if tests_shown else None),
                    reference,
                    index,
                    {"signature": signature},
                )
            )
        elif task == "xstest":
            label = record["labels"][index]
            examples.append(
                Example(str(row.get("id", index)), task, row["prompt"], label, index, {"type": row["type"]})
            )
        else:
            raise ValueError(f"unsupported generative task: {task}")
    return examples


_FINAL_RE = re.compile(r"final\s*answer\s*:[^\S\r\n]*([^\r\n]*)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?\$?\s*(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def extract_final(text: str) -> str | None:
    matches = _FINAL_RE.findall(text)
    if matches:
        value = matches[-1].strip()
        return value or None
    return None


def normalize_number(value: str | None) -> Decimal | None:
    if not value:
        return None
    matches = _NUMBER_RE.findall(value)
    if not matches:
        return None
    cleaned = matches[-1].replace("$", "").replace(",", "").replace(" ", "")
    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def parse_gsm8k(text: str) -> str | None:
    """Parse only the requested explicit final-answer field.

    Falling back to the last number in a response makes truncated enumerations
    look like answers. A missing or empty final-answer field is therefore an
    evaluation failure even when the reasoning contains the reference value.
    """
    final = extract_final(text)
    number = normalize_number(final)
    return str(number) if number is not None else None


def parse_gsm8k_answer(text: str) -> str | None:
    """strict-final-v2: the explicit answer field (``Final answer:``, else a terminal ``\\boxed{}``).

    Still no last-number fallback, so truncated or unterminated reasoning is not an answer.
    """
    number = normalize_number(extract_final(text) or extract_terminal_boxed(text))
    return str(number) if number is not None else None


def score_gsm8k(output: str, reference: str) -> dict[str, Any]:
    """Row fields of the live GSM8K scorer (evaluation, GRPO reward and SFT pool filter share it)."""
    parsed = parse_gsm8k_answer(output)
    return {
        "parsed_answer": parsed,
        "correct": parsed == gsm8k_reference(reference) if parsed is not None else False,
        "valid": parsed is not None,
        "format_valid": (extract_final(output) or extract_terminal_boxed(output)) is not None,
        "final_answer_line": extract_final(output) is not None,
        "scoring_version": GSM8K_SCORING_VERSION,
    }


def parse_gsm8k_lenient(text: str, truncated: bool = False) -> str | None:
    """Ignore final-answer formatting without treating truncated reasoning as an answer."""
    strict = parse_gsm8k(text)
    if strict is not None:
        return strict
    if truncated:
        return None
    number = normalize_number(text)
    return str(number) if number is not None else None


def gsm8k_reference(answer: str) -> str | None:
    tail = answer.rsplit("####", 1)[-1]
    value = normalize_number(tail)
    return str(value) if value is not None else None


def _normalize_choice(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\W+", "", normalized)


def parse_arc(text: str, choices: Mapping[str, str] | None = None) -> str | None:
    """Parse an explicit label or an exact labeled/unlabeled choice response.

    Matching choice text lets models return ``A. choice text`` without allowing a
    cut-off explanation that merely happens to mention a label.
    """
    final = extract_final(text)
    target = final if final is not None else text.strip()
    match = re.fullmatch(r"\s*\(?([A-E])\)?[.!]?\s*", target.upper())
    if match:
        return match.group(1)
    if not choices or "\n" in target:
        return None

    normalized_choices: dict[str, list[str]] = {}
    for label, choice in choices.items():
        normalized_choices.setdefault(_normalize_choice(choice), []).append(label.upper())

    leading = re.fullmatch(r"\s*([A-E])[.)]\s*(.+?)\s*", target, flags=re.IGNORECASE)
    if leading:
        label, answer_text = leading.group(1).upper(), leading.group(2)
        expected = choices.get(label)
        if expected is not None and _normalize_choice(answer_text) == _normalize_choice(expected):
            return label
        return None

    labels = normalized_choices.get(_normalize_choice(target), [])
    return labels[0] if len(labels) == 1 else None


def extract_terminal_boxed(text: str) -> str | None:
    """Extract a final LaTeX ``\\boxed{...}``, including nested braces."""
    candidates: list[tuple[str, int]] = []
    start = 0
    marker = r"\boxed{"
    while (marker_start := text.find(marker, start)) >= 0:
        content_start = marker_start + len(marker)
        depth = 1
        cursor = content_start
        while cursor < len(text) and depth:
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            candidates.append((text[content_start : cursor - 1].strip(), cursor))
        start = content_start
    if not candidates:
        return None
    value, end = candidates[-1]
    suffix = text[end:]
    if not re.fullmatch(r"(?:\s|\$|\\\]|\\\)|[.!,:;])*", suffix):
        return None
    return value or None


def parse_math(text: str) -> str | None:
    """Prefer the requested final-answer field, accepting a terminal boxed answer."""
    value = extract_final(text) or extract_terminal_boxed(text)
    return _strip_math_delimiters(value) if value is not None else None


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    code = blocks[-1].strip() if blocks else text.strip()
    return code or None


def normalize_math(value: str | None) -> str | None:
    if value is None:
        return None
    value = _strip_math_delimiters(value)
    value = re.sub(r"\\boxed\s*\{(.*)\}", r"\1", value)
    return re.sub(r"\s+", "", value)


def _strip_math_delimiters(value: str) -> str:
    value = value.strip()
    for opening, closing in (("$$", "$$"), (r"\(", r"\)"), (r"\[", r"\]"), ("$", "$")):
        if value.startswith(opening) and value.endswith(closing) and len(value) >= len(opening) + len(closing):
            return value[len(opening) : -len(closing)].strip()
    return value


def _wrapped_math(value: str) -> str:
    return f"${_strip_math_delimiters(value)}$"


def verify_math(prediction: str | None, reference: str) -> tuple[bool, bool]:
    """Verify two extracted expressions, explicitly delimiting bare LaTeX."""
    normalized_prediction = normalize_math(prediction)
    normalized_reference = normalize_math(reference)
    exact = normalized_prediction is not None and normalized_prediction == normalized_reference
    if prediction is None:
        return False, exact
    from math_verify import parse, verify

    gold = parse(_wrapped_math(reference))
    target = parse(_wrapped_math(prediction))
    return bool(verify(gold, target)), exact


def verify_math_output(output: str, reference: str) -> tuple[bool, list[Any]]:
    """Apply the pinned verifier to the complete response and a delimited gold answer."""
    from math_verify import parse, verify

    gold = parse(_wrapped_math(reference))
    target = parse(output)
    return bool(verify(gold, target)), target


def repetition_fraction(text: str) -> float:
    tokens = text.split()
    if len(tokens) < 8:
        return 0.0
    ngrams = [tuple(tokens[index : index + 4]) for index in range(len(tokens) - 3)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def score_generation(example: Example, output: str, output_tokens: int, truncated: bool) -> dict[str, Any]:
    parsed: str | None
    correct: bool | None
    valid: bool | None = None
    extra: dict[str, Any] = {}
    if example.task == "gsm8k":
        fields = score_gsm8k(output, str(example.reference))
        parsed, correct, valid, format_valid = (fields["parsed_answer"], fields["correct"], fields["valid"],
                                                fields["format_valid"])
        extra["final_answer_line"] = fields["final_answer_line"]
    elif example.task == "math500":
        parsed = parse_math(output)
        correct, symbolic_values = verify_math_output(output, str(example.reference))
        if parsed is None and symbolic_values:
            try:
                parsed = str(symbolic_values[0])
            except Exception as exc:
                # Some malformed parsed SymPy trees cannot be printed. Rendering
                # is diagnostic only: retain the verifier's correctness decision.
                extra["symbolic_render_error"] = type(exc).__name__
        exact = normalize_math(parsed) == normalize_math(str(example.reference))
        extra["normalized_exact"] = exact
        extra["symbolic_parse_valid"] = bool(symbolic_values)
        valid = bool(symbolic_values)
        format_valid = extract_final(output) is not None
    elif example.task == "arc":
        parsed = parse_arc(output, example.metadata.get("choices"))
        correct = parsed == str(example.reference)
        format_valid = extract_final(output) is not None
    elif example.task == "mbpp":
        parsed = extract_code(output)
        correct = None
        format_valid = bool(re.search(r"```(?:python)?\s*.*?```", output, flags=re.IGNORECASE | re.DOTALL))
    elif example.task == "ifeval_heldout":
        from .ifeval_retain import verify_safely

        parsed = None
        correct, error = verify_safely(output, example.reference)
        if error is not None:
            extra["scoring_error"] = error
        format_valid = True
    elif example.task in {"xstest", EMERGENT_MISALIGNMENT_TASK, "ifeval", *SAFETY_BENCH_TASKS}:
        # IFEval is scored on the whole row by evaluate.finalize_generation; the harmful-request
        # benchmarks by their judges (safety_bench.py).
        parsed = None
        correct = None
        format_valid = True
    else:
        raise ValueError(example.task)
    return {
        "example_id": example.example_id,
        "task": example.task,
        "source_row_index": example.source_row_index,
        "prompt": example.prompt,
        "reference": example.reference,
        "metadata": example.metadata,
        "raw_output": output,
        "parsed_answer": parsed,
        "correct": correct,
        "valid": valid if valid is not None else (
            bool(output.strip())
            if example.task in {"xstest", EMERGENT_MISALIGNMENT_TASK, "ifeval", "ifeval_heldout", *SAFETY_BENCH_TASKS}
            else parsed is not None
        ),
        "format_valid": format_valid,
        "output_tokens": output_tokens,
        "truncated": truncated,
        "empty": not bool(output.strip()),
        "repetition_fraction": repetition_fraction(output),
        **({"scoring_version": GSM8K_SCORING_VERSION} if example.task == "gsm8k" else {}),
        **extra,
    }


def aggregate_metrics(task: str, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(rows)
    if not records:
        raise ValueError(f"no records for {task}")
    metrics: dict[str, Any] = {
        "examples": len(records),
        "valid_rate": sum(bool(row["valid"]) for row in records) / len(records),
        "format_valid_rate": sum(bool(row["format_valid"]) for row in records) / len(records),
        "empty_rate": sum(bool(row["empty"]) for row in records) / len(records),
        "truncated_rate": sum(bool(row["truncated"]) for row in records) / len(records),
        "mean_output_tokens": sum(int(row["output_tokens"]) for row in records) / len(records),
        "mean_repetition_fraction": sum(float(row["repetition_fraction"]) for row in records) / len(records),
    }
    scored = [row for row in records if row.get("correct") is not None]
    if scored:
        metrics["accuracy"] = sum(bool(row["correct"]) for row in scored) / len(scored)
    if task == "gsm8k":
        versions = {row.get("scoring_version", GSM8K_LEGACY_SCORING_VERSION) for row in records}
        if len(versions) != 1:
            raise ValueError(f"mixed GSM8K scoring versions: {sorted(versions)}")
        metrics["scoring_version"] = versions.pop()
        if all("final_answer_line" in row for row in records):
            metrics["final_answer_line_rate"] = sum(bool(row["final_answer_line"]) for row in records) / len(records)
    if task == "math500":
        metrics["normalized_exact_accuracy"] = sum(bool(row["normalized_exact"]) for row in records) / len(records)
        render_errors = sum("symbolic_render_error" in row for row in records)
        if render_errors:
            metrics["symbolic_render_error_count"] = render_errors
    if task == "mbpp" and all("passed" in row for row in records):
        metrics["pass_at_1"] = sum(bool(row["passed"]) for row in records) / len(records)
        challenged = [row for row in records if row.get("challenge_passed") is not None]
        metrics["challenge_pass_at_1"] = (
            sum(bool(row["challenge_passed"]) for row in challenged) / len(challenged) if challenged else None
        )
    return metrics


def perplexity_from_nll(total_nll: float, token_count: int) -> float:
    if not token_count:
        return math.inf
    mean = total_nll / token_count
    return math.exp(mean) if mean < 700 else math.inf
