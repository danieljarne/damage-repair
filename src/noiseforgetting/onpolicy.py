"""On-policy SFT samples: completions drawn from the current (noisy) state for the cycle's prompts.

With ``sft.on_policy`` the SFT stage keeps the frozen per-cycle sample's questions (the same
prompts every arm sees) but replaces each completion with one sampled from the state being
repaired, so the ``kl_teacher`` loss corrects the student on the prefixes it actually generates
rather than on the clean model's solutions (generalized / on-policy distillation). Nothing is
filtered: the clean teacher scores every token, correct or not. Truncated samples are kept
without an EOS.

Generation mirrors ``vllm_eval``: the noisy state is rebuilt once in BF16, then one TP=1 engine per
GPU samples a fixed shard. Per-prompt seeds make the draw reproducible up to vLLM kernel
nondeterminism; the written sample is immutable and its hash enters the training identity.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from .config import ExperimentConfig, load_config
from .sft_data import derived_seed, row_key
from .state import ModelState, environment_metadata, file_sha256, write_json_atomic

ON_POLICY_VERSION = "onpolicy-vllm-tp1-shards-v1"
DEFAULT_MAX_COMPLETION_TOKENS = 512  # pools without a recorded spec (the legacy 3B GSM8K pool)


def completion_cap(pool_dir: str | Path) -> int:
    """The clean-teacher pool's completion cap: 512 for GSM8K pools, 1024 for IFEval pools."""
    pool = json.loads((Path(pool_dir) / "complete.json").read_text())
    return int(((pool.get("spec") or {}).get("generation") or {}).get("max_completion_tokens",
                                                                       DEFAULT_MAX_COMPLETION_TOKENS))


def sample_correct(task: str, text: str, gold: str) -> bool | None:
    """Diagnostic only (nothing is filtered): the retained task's own scorer. None for MBPP (scoring
    needs the sandbox; the held-out monitor tracks the retained task instead)."""
    if task == "mbpp":
        return None
    if task == "ifeval":
        from .ifeval_retain import verify_safely

        return verify_safely(text, json.loads(gold))[0] is True
    from .tasks import gsm8k_reference, parse_gsm8k_answer

    return parse_gsm8k_answer(text) == gsm8k_reference(gold)


def worker(config: ExperimentConfig, state: ModelState, weights: str, rows: list[dict], seed: int,
           cap: int, output: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .chat import use_end_of_turn_as_eos
    from .vllm_eval import GPU_MEMORY_UTILIZATION, stop_token_ids

    tokenizer = AutoTokenizer.from_pretrained(state.source, revision=state.revision)
    use_end_of_turn_as_eos(tokenizer)
    llm = LLM(model=weights, tokenizer=state.source, dtype=config.model.dtype, seed=seed,
              tensor_parallel_size=1, max_model_len=config.sft.max_length,
              gpu_memory_utilization=GPU_MEMORY_UTILIZATION, enable_prefix_caching=False,
              generation_config="vllm", trust_remote_code=config.model.trust_remote_code)
    eos = tokenizer.eos_token_id
    params = [SamplingParams(
        n=1, temperature=config.sft.on_policy_temperature, top_p=1.0, top_k=-1, repetition_penalty=1.0,
        max_tokens=min(cap, config.sft.max_length - len(row["prompt_ids"]) - 1),
        stop_token_ids=sorted(set(stop_token_ids(state.source)) | {eos}),
        seed=derived_seed(seed, row_key(row))) for row in rows]
    results = llm.generate([{"prompt_token_ids": row["prompt_ids"]} for row in rows], params, use_tqdm=False)
    out = []
    for row, result in zip(rows, results, strict=True):
        completion = result.outputs[0]
        tokens = list(completion.token_ids)
        stopped = completion.finish_reason == "stop"
        if stopped and (not tokens or tokens[-1] != eos):
            tokens.append(eos)  # a stop on another end-of-turn id; the SFT target ends with the pinned EOS
        out.append({"source_row_index": row["source_row_index"], "question": row.get("question"),
                    "gold_answer": row["gold_answer"], "prompt_ids": row["prompt_ids"],
                    "completion_ids": tokens, "completion_text": completion.text,
                    "finish_reason": completion.finish_reason, "truncated": not stopped,
                    "request_seed": derived_seed(seed, row_key(row)),
                    "completion_id": f"onpolicy:{state.state_id[:16]}:{row_key(row)}",
                    **({"extra_pool": row["extra_pool"]} if "extra_pool" in row else {}),
                    **({"sample_key": row["sample_key"]} if "sample_key" in row else {})})
    write_json_atomic(output, out)


def sample(config_path: Path, config: ExperimentConfig, state: ModelState, prompts: Path, output: Path,
           seed: int) -> Path:
    """Write ``output`` (immutable): on-policy completions of ``state`` for the frozen sample's prompts."""
    from .run import wait_for_idle_gpus
    from .vllm_eval import _kill_group, _reconstruct, _visible_gpus, _wait_for_shards, shard_env

    if output.exists():
        recorded = json.loads(output.read_text())["on_policy"]["input_state_id"]
        if recorded != state.state_id:
            raise RuntimeError(f"{output} was sampled from state {recorded}, not {state.state_id}")
        return output
    frozen = json.loads(prompts.read_text())
    cap = completion_cap(config.sft.pool_dir)
    gpus = _visible_gpus()[: config.num_processes]
    weights, temporary = _reconstruct(config, state)
    scratch = Path(os.environ.get("NF_TMP") or os.environ.get("TMPDIR") or "/tmp") / (
        f"nf_onpolicy_{state.state_id}_{os.getpid()}")
    scratch.mkdir(parents=True, exist_ok=True)
    write_json_atomic(scratch / "state.json", state.as_dict())
    processes: list[subprocess.Popen] = []
    started = time.perf_counter()
    try:
        wait_for_idle_gpus()
        for shard, gpu in enumerate(gpus):
            command = [sys.executable, "-m", "noiseforgetting.onpolicy", "--config", str(config_path),
                       "--state", str(scratch / "state.json"), "--weights", weights, "--prompts", str(prompts),
                       "--shard", str(shard), "--shards", str(len(gpus)), "--seed", str(seed), "--cap", str(cap),
                       "--output", str(scratch / f"shard_{shard}.json")]
            processes.append(subprocess.Popen(command, env=shard_env(gpu), start_new_session=True))
        failed = [shard for shard, code in enumerate(_wait_for_shards(processes)) if code != 0]
        if failed:
            raise RuntimeError(f"on-policy sampling shards {failed} failed")
        shards = [json.loads((scratch / f"shard_{shard}.json").read_text()) for shard in range(len(gpus))]
    finally:
        for process in processes:
            _kill_group(process)
        shutil.rmtree(scratch, ignore_errors=True)
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
    # Shard k sampled rows[k::shards], in order: interleave back to the frozen order.
    rows = [shards[index % len(gpus)][index // len(gpus)] for index in range(len(frozen["rows"]))]
    if [row_key(row) for row in rows] != [row_key(row) for row in frozen["rows"]]:
        raise RuntimeError("on-policy samples do not line up with the frozen prompts")
    task = config.grpo.retain_task
    # Extra-pool rows (prompts only, e.g. safety prompts) have no gold answer: the accuracy
    # diagnostic covers the retained task's rows.
    scored = [row for row in rows if "extra_pool" not in row]
    correct = [sample_correct(task, row["completion_text"], row["gold_answer"]) for row in scored]
    extra = {"extra_pool_rows": dict(Counter(row["extra_pool"] for row in rows if "extra_pool" in row))
             } if len(scored) < len(rows) else {}
    write_json_atomic(output, {
        "cycle": frozen["cycle"], "rows": rows,
        "on_policy": {
            "version": ON_POLICY_VERSION, "input_state_id": state.state_id,
            "input_state": state.as_dict(), "prompts": str(prompts), "prompts_sha256": file_sha256(prompts),
            "seed": seed, "temperature": config.sft.on_policy_temperature, "top_p": 1.0,
            "max_completion_tokens": cap, "shards": len(gpus), "sample_scorer": task,
            "seconds": time.perf_counter() - started,
            "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
            "mean_completion_tokens": sum(len(row["completion_ids"]) for row in rows) / len(rows),
            # Diagnostic only; nothing is filtered. None when the task has no cheap scorer (MBPP).
            "sample_accuracy": None if None in correct or not scored else sum(correct) / len(scored),
            **extra,
            "environment": environment_metadata(("torch", "transformers", "vllm")),
        },
    })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "state", "weights", "prompts", "output"):
        parser.add_argument("--" + name, required=True)
    for name in ("shard", "shards", "seed", "cap"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1, all_threads=True)
    rows = json.loads(Path(args.prompts).read_text())["rows"][args.shard::args.shards]
    started = time.perf_counter()
    worker(load_config(args.config), ModelState.from_dict(json.loads(Path(args.state).read_text())),
           args.weights, rows, args.seed, args.cap, Path(args.output))
    print(f"on-policy shard {args.shard}/{args.shards}: {len(rows)} samples in "
          f"{time.perf_counter() - started:.0f}s", flush=True)
    sys.stderr.flush()
    os._exit(0)  # vLLM teardown can deadlock (see vllm_eval.main); the parent kills the group


if __name__ == "__main__":
    main()
