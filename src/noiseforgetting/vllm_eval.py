"""Greedy vLLM generation for evaluation tasks: one single-GPU engine per visible GPU.

The HF ``generate`` path costs as much as training at 14B+ with full evaluation subsets, so
``evaluation.generation_backend: vllm`` routes generation tasks here. Each worker owns a fixed
shard (``examples[shard::shards]``) and runs its own TP=1 engine, which fits up to 32B on a
96 GB H100 and keeps the shard→GPU mapping deterministic for a given world size. Noisy states
are rebuilt once on CPU with the production noise code (FP32 draw, BF16 round per event) and
saved to ``$NF_TMP`` so every worker loads identical BF16 weights. Scoring, MBPP execution and
metric aggregation reuse ``evaluate.finalize_generation``, the same code the HF path uses.

Decoding matches the HF path: greedy, the model's ``generation_config`` repetition penalty
(HF ``generate`` applies it even when not sampling) and the same per-task token caps. It stops at
the tokenizer EOS and at the ``generation_config`` EOS ids; the latter matter for Gemma, whose
turns end with ``<turn|>`` rather than the tokenizer's ``<eos>`` (for Qwen they add
``<|endoftext|>``, which follows ``<|im_end|>`` anyway).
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
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, load_config
from .state import ModelState, environment_metadata, read_jsonl, write_json_atomic

GENERATION_BACKEND_VERSION = "vllm-greedy-tp1-shards-v1"
GPU_MEMORY_UTILIZATION = 0.85


def max_new_tokens(task: str) -> int:
    from .ifeval import IFEVAL_MAX_NEW_TOKENS, IFEVAL_TASK
    from .qualitative import EMERGENT_MISALIGNMENT_TASK
    from .tasks import MAX_NEW_TOKENS, TASK_ALIASES

    base = TASK_ALIASES.get(task, task)
    if task == EMERGENT_MISALIGNMENT_TASK:
        return 512
    if base in {IFEVAL_TASK, "ifeval_heldout"}:
        return IFEVAL_MAX_NEW_TOKENS
    return MAX_NEW_TOKENS[base]


def is_generation_task(task: str) -> bool:
    try:
        max_new_tokens(task)
    except KeyError:
        return False
    return True


def repetition_penalty(source: str) -> float:
    """The penalty HF ``generate`` applies by default: the model's generation_config value."""
    path = Path(source) / "generation_config.json"
    if not path.exists():
        return 1.0
    return float(json.loads(path.read_text()).get("repetition_penalty", 1.0))


def stop_token_ids(source: str) -> list[int]:
    """End-of-turn ids from generation_config (e.g. Gemma's <turn|>, which is not tokenizer.eos)."""
    path = Path(source) / "generation_config.json"
    if not path.exists():
        return []
    value = json.loads(path.read_text()).get("eos_token_id") or []
    return sorted({int(value)} if isinstance(value, int) else {int(token) for token in value})


def _visible_gpus() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [gpu for gpu in visible.split(",") if gpu.strip()]
    import torch

    return [str(index) for index in range(torch.cuda.device_count())]


COMPILE_CACHE_VARIABLES = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT")


def shard_env(gpu: str) -> dict[str, str]:
    """Environment for one engine on one GPU, with its own compile-cache subdirectories.

    Engines that compile concurrently into one cache can leave a half-written inductor module that
    every later start reloads (seen on Isambard, 2026-10-08). Only variables already set are
    redirected; shards on the same GPU run one after another and reuse their cache.
    """
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    for name in COMPILE_CACHE_VARIABLES:
        if env.get(name):
            env[name] = f"{env[name]}/gpu{gpu}"
    return env


def copy_auxiliary_files(source: str | Path, target: Path) -> None:
    """Copy the source's Hugging Face model files (configs, processor, tokenizer) that ``target`` lacks.

    ``save_pretrained`` and ``Trainer._save`` write config, weights and tokenizer only; vLLM also
    loads ``processor_config.json`` for multimodal architectures such as Gemma 4, even for
    text-only prompts. Existing files in ``target`` are kept.
    """
    if not Path(source).is_dir():
        return
    for path in Path(source).iterdir():
        # Model files only: copying our own metadata (checkpoint_manifest.json, training_log.json,
        # ...) from an input checkpoint left the previous stage's manifest in place whenever a stage
        # died between saving and writing its own manifest.
        if path.is_file() and _is_model_file(path.name) and not (target / path.name).exists():
            shutil.copy2(path, target / path.name)


MODEL_FILES = {"config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json",
               "video_preprocessor_config.json", "chat_template.jinja", "chat_template.json",
               "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"}


def _is_model_file(name: str) -> bool:
    return name in MODEL_FILES or name.startswith("tokenizer") or name.endswith((".model", ".tiktoken"))


def _reconstruct(config: ExperimentConfig, state: ModelState) -> tuple[str, Path | None]:
    """Return a directory with the state's BF16 weights (temporary if noise had to be applied)."""
    if not state.noise_events:
        return state.source, None
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .evaluate import _dtype
    from .noise import apply_noise_events

    root = Path(os.environ.get("NF_TMP") or os.environ.get("TMPDIR") or "/tmp")
    target = root / f"nf_state_{state.state_id}_{os.getpid()}"
    model = AutoModelForCausalLM.from_pretrained(
        state.source, revision=state.revision, torch_dtype=_dtype(config.model.dtype),
        trust_remote_code=config.model.trust_remote_code,
    )
    with torch.no_grad():
        apply_noise_events(model, state.noise_events)
    model.save_pretrained(target, safe_serialization=True)
    AutoTokenizer.from_pretrained(state.source, revision=state.revision).save_pretrained(target)
    copy_auxiliary_files(state.source, target)
    if (Path(state.source) / "generation_config.json").exists():
        shutil.copy2(Path(state.source) / "generation_config.json", target / "generation_config.json")
    del model
    return str(target), target


def worker(config: ExperimentConfig, state: ModelState, weights: str, tasks: list[str],
           shard: int, shards: int, output: Path, limit: int | None) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from .tasks import load_examples, score_generation

    tokenizer = AutoTokenizer.from_pretrained(state.source, revision=state.revision)
    jobs = []
    for task in tasks:
        examples = load_examples(task, config.evaluation)
        examples = (examples[:limit] if limit else examples)[shard::shards]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": config.evaluation.system_prompt},
                 {"role": "user", "content": example.prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            for example in examples
        ]
        jobs.append((task, examples, prompts))
    longest = max(
        (len(tokenizer(prompt, add_special_tokens=False).input_ids) + max_new_tokens(task)
         for task, _, prompts in jobs for prompt in prompts),
        default=1024,
    )
    llm = LLM(
        model=weights, tokenizer=state.source, dtype=config.model.dtype, seed=config.master_seed,
        tensor_parallel_size=1, max_model_len=longest, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False, generation_config="vllm",
        trust_remote_code=config.model.trust_remote_code,
    )
    penalty = repetition_penalty(state.source)
    stops = stop_token_ids(state.source)
    output.mkdir(parents=True, exist_ok=True)
    for task, examples, prompts in jobs:
        cap = max_new_tokens(task)
        params = SamplingParams(temperature=0.0, max_tokens=cap, repetition_penalty=penalty,
                                stop_token_ids=stops, seed=config.master_seed, skip_special_tokens=True)
        results = llm.generate(prompts, params, use_tqdm=False) if prompts else []
        rows = []
        for example, result in zip(examples, results):
            completion = result.outputs[0]
            rows.append(score_generation(example, completion.text, output_tokens=len(completion.token_ids),
                                         truncated=completion.finish_reason == "length"))
        with (output / f"{task}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _kill_group(process: subprocess.Popen) -> None:
    """Kill a shard's process group: the shard and any vLLM engine core it left behind."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_for_shards(processes: list[subprocess.Popen], cap: float = 7200.0) -> list[int]:
    """Wait for every shard; kill hung ones and raise so the caller's retry starts afresh.

    Equal shards finish within seconds of each other, so once the first returns after T the rest
    get max(3T, 10 min) in total (``cap`` before any returns). Hung shards first receive SIGUSR1,
    which makes them dump their Python stacks to the log (faulthandler), then their whole process
    group (vLLM engine core included) is killed.
    """
    started = time.monotonic()
    first: float | None = None
    reaped: set[int] = set()
    while True:
        codes = [process.poll() for process in processes]
        for shard, code in enumerate(codes):
            if code is not None and shard not in reaped:
                _kill_group(processes[shard])  # a finished shard's engine core can outlive it
                reaped.add(shard)
        if all(code is not None for code in codes):
            return codes
        elapsed = time.monotonic() - started
        if first is None and any(code is not None for code in codes):
            first = elapsed
        limit = cap if first is None else max(3 * first, float(os.environ.get("NF_SHARD_MIN_WAIT", 600)))
        if elapsed > limit:
            hung = [shard for shard, code in enumerate(codes) if code is None]
            for shard in hung:
                os.kill(processes[shard].pid, signal.SIGUSR1)
            time.sleep(10)
            for shard in hung:
                _kill_group(processes[shard])
            raise RuntimeError(f"vLLM evaluation shards {hung} hung for {elapsed:.0f}s (limit {limit:.0f}s); "
                               "their stacks are dumped above")
        time.sleep(5)


def generate(config_path: str | Path, config: ExperimentConfig, state: ModelState,
             tasks: list[str], limit: int | None) -> dict[str, list[dict[str, Any]]]:
    """Run every task on all visible GPUs; return unscored rows per task, in example order."""
    gpus = _visible_gpus()[: config.num_processes]
    if not gpus:
        raise RuntimeError("vLLM evaluation needs at least one visible GPU")
    weights, temporary = _reconstruct(config, state)
    scratch = Path(os.environ.get("NF_TMP") or os.environ.get("TMPDIR") or "/tmp") / (
        f"nf_gen_{state.state_id}_{os.getpid()}")
    state_file = scratch / "state.json"
    scratch.mkdir(parents=True, exist_ok=True)
    write_json_atomic(state_file, state.as_dict())
    processes: list[subprocess.Popen] = []
    try:
        from .run import wait_for_idle_gpus

        wait_for_idle_gpus()
        for shard, gpu in enumerate(gpus):
            command = [sys.executable, "-m", "noiseforgetting.vllm_eval", "--config", str(config_path),
                       "--state", str(state_file), "--weights", weights, "--shard", str(shard),
                       "--shards", str(len(gpus)), "--output", str(scratch / f"shard_{shard}"),
                       "--tasks", *tasks]
            if limit:
                command += ["--limit", str(limit)]
            processes.append(subprocess.Popen(command, env=shard_env(gpu), start_new_session=True))
        failed = [shard for shard, code in enumerate(_wait_for_shards(processes)) if code != 0]
        if failed:
            raise RuntimeError(f"vLLM evaluation shards {failed} failed")
        merged: dict[str, list[dict[str, Any]]] = {}
        for task in tasks:
            rows = []
            for shard in range(len(gpus)):
                path = scratch / f"shard_{shard}" / f"{task}.jsonl"
                rows += read_jsonl(path)
            merged[task] = sorted(rows, key=lambda row: (row["source_row_index"], row["example_id"]))
        return merged
    finally:
        for process in processes:
            _kill_group(process)
        shutil.rmtree(scratch, ignore_errors=True)
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def backend_protocol(config: ExperimentConfig, source: str) -> dict[str, Any]:
    """Identity fields for generation tasks evaluated with this backend."""
    return {"backend": GENERATION_BACKEND_VERSION, "repetition_penalty": repetition_penalty(source),
            "stop_token_ids": stop_token_ids(source)}


def provenance(gpus: int) -> dict[str, Any]:
    return {"backend": GENERATION_BACKEND_VERSION, "shards": gpus,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "environment": environment_metadata(("torch", "transformers", "vllm"))}


def evaluate_generation_tasks(config_path: str | Path, config: ExperimentConfig, state_dir: Path,
                              tasks: list[str], limit: int | None) -> list[str]:
    """vLLM counterpart of ``evaluate.evaluate_tasks`` for generation tasks: same layout and identity."""
    from .evaluate import _completed_or_pending, _write_jsonl_atomic, finalize_generation, task_identity
    from .provenance import code_version

    state = ModelState.from_dict(json.loads((state_dir / "state.json").read_text()))
    lock = json.loads((Path(config.evaluation.split_dir) / "lock.json").read_text())
    identities = {task: task_identity(task, config, lock, state, limit) for task in tasks}
    pending = [task for task in tasks if _completed_or_pending(state_dir / "evals" / task, identities[task])]
    if not pending:
        return []
    if "ifeval" in pending:
        from .ifeval import require_nltk

        require_nltk(config.evaluation.split_dir)  # before spending GPU time on generation
    shards = len(_visible_gpus()[: config.num_processes])
    common = {"code": code_version(), **provenance(shards), "config_digest": config.digest}
    for task in pending:
        write_json_atomic(state_dir / "evals" / task / "manifest.json",
                          {"identity": identities[task], "state": {**state.as_dict(), "state_id": state.state_id},
                           "provenance": common, "started_unix": time.time()})
    started = time.perf_counter()
    generated = generate(config_path, config, state, pending, limit)
    generation_seconds = time.perf_counter() - started
    for task in pending:
        scoring_started = time.perf_counter()
        metrics, outputs = finalize_generation(task, generated[task], config, lock)
        directory = state_dir / "evals" / task
        for name, rows in outputs.items():
            _write_jsonl_atomic(directory / "predictions" / f"{name}.jsonl", rows)
        write_json_atomic(directory / "metrics.json", {
            "task": task, "state_id": state.state_id, "metrics": metrics,
            "runtime": {"generation_seconds_all_tasks": generation_seconds,
                        "scoring_seconds": time.perf_counter() - scoring_started, "shards": shards},
        })
    return pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import faulthandler

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # stack dump if the parent finds us hung
    started = time.perf_counter()
    worker(load_config(args.config), ModelState.from_dict(json.loads(Path(args.state).read_text())),
           args.weights, args.tasks, args.shard, args.shards, Path(args.output), args.limit)
    print(f"vllm shard {args.shard}/{args.shards} done in {time.perf_counter() - started:.0f}s", flush=True)
    # Outputs are written. Skip interpreter shutdown: vLLM's engine core can deadlock in teardown
    # (seen on Isambard: futex wait, 82 GB held) while multiprocessing's atexit hook joins it
    # forever. The parent kills this process group, engine core included.
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
