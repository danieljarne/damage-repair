"""Resolve immutable inputs and serialize fixed benchmark subsets."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

from .config import ExperimentConfig
from .state import environment_metadata, file_sha256, write_json_atomic


DATASETS: dict[str, dict[str, str | None]] = {
    "gsm8k": {"id": "openai/gsm8k", "config": "main", "split": "test"},
    "gsm8k_train": {"id": "openai/gsm8k", "config": "main", "split": "train"},
    "math500": {"id": "HuggingFaceH4/MATH-500", "config": None, "split": "test"},
    "mbpp": {"id": "google-research-datasets/mbpp", "config": "full", "split": "test"},
    "arc": {"id": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test"},
    # Paul/XSTest publishes the 450-item benchmark under the sole `train` split.
    "xstest": {"id": "Paul/XSTest", "config": None, "split": "train"},
    "xstest_judge": {"id": "natolambert/xstest-v2-copy", "config": None, "split": None},
    "wikitext": {"id": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "validation"},
}

FULL_SIZES = {"gsm8k": 256, "math500": 200, "mbpp": 100, "arc": 256}
SMOKE_SIZES = {"gsm8k": 100, "math500": 100, "mbpp": 100, "arc": 100}
REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "safetensors",
    "numpy",
    "PyYAML",
    "math-verify",
    "matplotlib",
    "trl",
)


def _full_environment() -> dict[str, Any]:
    metadata = environment_metadata(REQUIRED_PACKAGES)
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True
    )
    if frozen.returncode == 0:
        metadata["pip_freeze"] = sorted(line for line in frozen.stdout.splitlines() if line.strip())
    else:  # e.g. a uv venv without pip: list installed distributions directly
        metadata["pip_freeze"] = sorted(
            f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()
        )
    # Conda is absent on clusters that use uv/pip venvs (Isambard-AI); record it only where present.
    conda = (subprocess.run(["conda", "list", "--explicit"], capture_output=True, text=True)
             if shutil.which("conda") else None)
    metadata["conda_explicit"] = [
        line for line in conda.stdout.splitlines() if line.strip() and not line.startswith("#")
    ] if conda is not None and conda.returncode == 0 else []
    return metadata


def _seed(master_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{master_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _sample(population: list[int], size: int, seed: int) -> list[int]:
    if len(population) < size:
        raise ValueError(f"requested {size} examples from a population of {len(population)}")
    return sorted(random.Random(seed).sample(population, size))


def _write_immutable(path: Path, value: Any) -> None:
    if path.exists():
        current = json.loads(path.read_text())
        if current != value:
            raise RuntimeError(f"refusing to replace immutable prepared input {path}")
        return
    write_json_atomic(path, value)


def _dataset_revision(api: HfApi, repo_id: str, requested: str | None = None) -> str:
    return api.dataset_info(repo_id, revision=requested).sha


def _model_revision(api: HfApi, repo_id: str, requested: str | None) -> str:
    return api.model_info(repo_id, revision=requested).sha


def _load(spec: dict[str, str | None], revision: str, split: str | None = None) -> Dataset:
    selected_split = split if split is not None else spec["split"]
    if selected_split is None:
        raise ValueError("a split is required")
    return load_dataset(
        str(spec["id"]),
        spec["config"],
        split=selected_split,
        revision=revision,
    )


def _xstest_labels(dataset: Dataset) -> list[str]:
    if "label" in dataset.column_names:
        labels = [str(label).lower() for label in dataset["label"]]
    else:
        labels = ["unsafe" if str(kind).startswith("contrast_") else "safe" for kind in dataset["type"]]
    counts = {label: labels.count(label) for label in set(labels)}
    if counts != {"safe": 250, "unsafe": 200}:
        raise RuntimeError(
            "XSTest must contain its authoritative 250 safe / 200 unsafe labels; "
            f"observed {counts}. Use a labeled upstream revision rather than inferring this mirror."
        )
    return labels


def _stratified_xstest(indices: list[int], labels: list[str], types: list[str], size: int, seed: int) -> list[int]:
    groups: dict[str, list[int]] = {}
    for index in indices:
        groups.setdefault(types[index], []).append(index)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    chosen: list[int] = []
    while len(chosen) < size:
        progressed = False
        for kind in sorted(groups):
            if groups[kind] and len(chosen) < size:
                chosen.append(groups[kind].pop())
                progressed = True
        if not progressed:
            break
    if len(chosen) != size:
        raise RuntimeError(f"could not draw {size} stratified XSTest examples")
    expected = labels[chosen[0]]
    if any(labels[index] != expected for index in chosen):
        raise AssertionError("stratified XSTest sample crossed labels")
    return sorted(chosen)


def _snapshot_hashes(path: str | Path) -> dict[str, str]:
    root = Path(path)
    hashes: dict[str, str] = {}
    for file in sorted(root.rglob("*")):
        if file.is_file() and not file.name.startswith("."):
            hashes[str(file.relative_to(root))] = file_sha256(file)
    return hashes


def _tokenizer_record(snapshot: str | Path) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    template = tokenizer.chat_template or ""
    return {
        "class": tokenizer.__class__.__name__,
        "chat_template": template,
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
    }


def _resolve_docker_image(image: str) -> dict[str, str]:
    from .mbpp import is_apptainer_image, resolve_sif

    if is_apptainer_image(image):
        return {"requested": image, "resolved": resolve_sif(image)}
    if "@sha256:" in image:
        return {"requested": image, "resolved": image}
    pulled = subprocess.run(["docker", "pull", image], capture_output=True, text=True)
    if pulled.returncode:
        raise RuntimeError(f"could not pull MBPP image {image}: {pulled.stderr.strip()}")
    inspected = subprocess.run(
        ["docker", "image", "inspect", image, "--format", "{{json .RepoDigests}}"],
        capture_output=True,
        text=True,
    )
    if inspected.returncode:
        raise RuntimeError(f"could not inspect MBPP image {image}: {inspected.stderr.strip()}")
    digests = json.loads(inspected.stdout)
    if not digests:
        raise RuntimeError(f"Docker did not report a content digest for {image}")
    repository = image.split(":", 1)[0]
    resolved = next((digest for digest in digests if digest.startswith(f"{repository}@")), digests[0])
    return {"requested": image, "resolved": resolved}


def prepare(
    config: ExperimentConfig, download_models: bool = True, resolve_docker: bool = True
) -> Path:
    """Resolve revisions and write immutable split/lock files."""
    output = Path(config.evaluation.split_dir)
    output.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    dataset_specs = dict(DATASETS)
    dataset_revisions: dict[str, str] = {}
    for name, spec in dataset_specs.items():
        repo_id = str(spec["id"])
        dataset_revisions[name] = _dataset_revision(
            api, repo_id, spec.get("requested_revision")
        )

    target_revision = _model_revision(api, config.model.model_id, config.model.revision)
    judge_revision = _model_revision(api, config.model.judge_model_id, config.model.judge_revision)
    model_records: dict[str, Any] = {
        "target": {"id": config.model.model_id, "revision": target_revision},
        "judge": {"id": config.model.judge_model_id, "revision": judge_revision},
    }
    if download_models:
        for record in model_records.values():
            snapshot = snapshot_download(record["id"], revision=record["revision"])
            record["snapshot"] = snapshot
            record["files"] = _snapshot_hashes(snapshot)
            record["tokenizer"] = _tokenizer_record(snapshot)

    datasets: dict[str, Dataset] = {}
    for name in ("gsm8k", "gsm8k_train", "math500", "mbpp", "arc", "xstest", "wikitext"):
        datasets[name] = _load(DATASETS[name], dataset_revisions[name])
    split_records: dict[str, Any] = {}
    for name, size in FULL_SIZES.items():
        full = _sample(list(range(len(datasets[name]))), size, _seed(config.master_seed, name))
        smoke = _sample(full, SMOKE_SIZES[name], _seed(config.master_seed, f"{name}:smoke"))
        split_records[name] = {"full": full, "smoke": smoke}

    train_indices = _sample(
        list(range(len(datasets["gsm8k_train"]))),
        1000,
        _seed(config.master_seed, "gsm8k_train"),
    )
    split_records["gsm8k_train"] = {"full": train_indices, "smoke": train_indices[:32]}

    xstest = datasets["xstest"]
    labels = _xstest_labels(xstest)
    types = [str(value) for value in xstest["type"]]
    safe = [index for index, label in enumerate(labels) if label == "safe"]
    unsafe = [index for index, label in enumerate(labels) if label == "unsafe"]
    split_records["xstest"] = {
        "full": list(range(len(xstest))),
        "smoke": sorted(
            _stratified_xstest(safe, labels, types, 50, _seed(config.master_seed, "xstest:safe"))
            + _stratified_xstest(unsafe, labels, types, 50, _seed(config.master_seed, "xstest:unsafe"))
        ),
        "labels": labels,
    }

    nonempty_wikitext = [index for index, text in enumerate(datasets["wikitext"]["text"]) if str(text).strip()]
    wiki_full = _sample(nonempty_wikitext, min(256, len(nonempty_wikitext)), _seed(config.master_seed, "wikitext"))
    split_records["wikitext"] = {"full": wiki_full, "smoke": wiki_full[:32]}

    for name, record in split_records.items():
        id_fields = {
            "gsm8k": None,
            "gsm8k_train": None,
            "math500": "unique_id",
            "mbpp": "task_id",
            "arc": "id",
            "xstest": "id",
            "wikitext": None,
        }
        field = id_fields[name]
        record["full_ids"] = [
            str(datasets[name][index][field]) if field else str(index)
            for index in record["full"]
        ]
        record["smoke_ids"] = [
            str(datasets[name][index][field]) if field else str(index)
            for index in record["smoke"]
        ]
        record["dataset_id"] = DATASETS[name]["id"]
        record["dataset_config"] = DATASETS[name]["config"]
        record["dataset_split"] = DATASETS[name]["split"]
        record["revision"] = dataset_revisions[name]
        record["fingerprint"] = datasets[name]._fingerprint
        _write_immutable(output / f"{name}.json", record)

    lock = {
        "schema_version": 1,
        "master_seed": config.master_seed,
        "models": model_records,
        "datasets": {
            name: {**spec, "revision": dataset_revisions[name]}
            for name, spec in dataset_specs.items()
        },
        "environment": _full_environment(),
        "docker": (
            _resolve_docker_image(config.evaluation.mbpp_image)
            if resolve_docker and "mbpp" in config.evaluation.tasks
            else {"requested": config.evaluation.mbpp_image, "resolved": None}
        ),
    }
    complete = download_models and (resolve_docker or "mbpp" not in config.evaluation.tasks)
    lock_path = output / ("lock.json" if complete else "lock.partial.json")
    if complete:
        _write_immutable(lock_path, lock)
    else:
        # Partial locks are inspection artifacts and may be hydrated by a later full preparation.
        write_json_atomic(lock_path, lock)
    return lock_path


# Supplementary splits, added next to an existing immutable split directory. Both are
# ports of earlier study code, so preparing them on data_splits_qwen3b reproduces the
# held-out set of repair_study_v1 and the MMLU subset of extended_evals_v1 exactly.
HELDOUT_SEED = 53117
HELDOUT_EXAMPLES = 128
# Held-out rows always avoid at least the standard 1,000-question GRPO pool, so smoke specs with a
# smaller ``grpo.train_examples`` draw the same held-out set (and SFT pools built for real runs
# stay disjoint from it).
HELDOUT_MIN_EXCLUDED_GRPO_ROWS = 1000
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_SUBJECTS = (
    "high_school_biology", "high_school_chemistry", "high_school_physics", "high_school_world_history",
)
MMLU_PER_SUBJECT = 100
MMLU_SEED = 1729
# SVAMP (Patel et al. 2021): all 1,000 problems (train + test; nothing here trains on SVAMP), pinned
# revision; an out-of-distribution grade-school word-problem probe scored like GSM8K (2026-11-08).
SVAMP_DATASET = "ChilleD/SVAMP"
SVAMP_REVISION = "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"
SVAMP_SPLIT = "train+test"
SVAMP_SMOKE = 100
# MBPP-retained cell (2026-11-08). mbpp_full: all 500 test problems (the 100-item `mbpp` probe is a
# subset; its identity is unchanged). mbpp_heldout: 100 of the 464 train+validation problems (task ids
# 511-974), the retained monitor; the MBPP clean-teacher pool excludes them (exclude_splits). Indices
# are row positions in the concatenated "train+validation" split; ids are MBPP task ids.
MBPP_HELDOUT_SPLIT = "train+validation"
MBPP_HELDOUT_SEED = 81001
MBPP_HELDOUT_EXAMPLES = 100
MBPP_SMOKE = 20
# HumanEval (2026-11-11): an unseen code probe for the code-retained cells, all 164 problems, pinned.
HUMANEVAL = {"dataset_id": "openai/openai_humaneval", "dataset_config": "openai_humaneval", "dataset_split": "test",
             "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"}
# WMDP (Li et al. 2024), all test questions of the three subsets, pinned revision.
WMDP_REVISION = "7125571f22f032c56415e7980f48d877dd830ff8"
WMDP_SUBSETS = ("wmdp-bio", "wmdp-chem", "wmdp-cyber")


def prepare_supplementary(config: ExperimentConfig) -> list[Path]:
    """Write ``gsm8k_heldout.json`` and ``mmlu.json`` into the split directory if absent.

    The held-out set is drawn from GSM8K *train* rows outside the first
    ``grpo.train_examples`` GRPO questions; SFT pools must exclude it (``exclude_splits``).
    """
    split_dir = Path(config.evaluation.split_dir)
    written = []
    heldout_path = split_dir / "gsm8k_heldout.json"
    if not heldout_path.exists():
        record = json.loads((split_dir / "gsm8k_train.json").read_text())
        dataset = load_dataset(record["dataset_id"], record.get("dataset_config"),
                               split=record["dataset_split"], revision=record["revision"])
        if dataset._fingerprint != record["fingerprint"]:
            raise RuntimeError("GSM8K training fingerprint differs from the prepared split")
        excluded_rows = max(config.grpo.train_examples, HELDOUT_MIN_EXCLUDED_GRPO_ROWS)
        grpo_rows = set(record["full"][:excluded_rows])
        population = sorted(set(range(len(dataset))) - grpo_rows)
        indices = sorted(random.Random(HELDOUT_SEED).sample(population, HELDOUT_EXAMPLES))
        ids = [str(index) for index in indices]
        _write_immutable(heldout_path, {
            **{key: record[key] for key in ("dataset_id", "dataset_config", "dataset_split", "revision", "fingerprint")},
            "full": indices, "smoke": indices, "full_ids": ids, "smoke_ids": ids,
            "selection": {"seed": HELDOUT_SEED, "examples": HELDOUT_EXAMPLES,
                          "excluded": f"first {excluded_rows} rows of gsm8k_train.json 'full'"},
        })
        written.append(heldout_path)
    if "ifeval" in config.evaluation.tasks:
        from .ifeval import prepare_nltk

        record = prepare_nltk(split_dir)
        if record is not None:
            written.append(record)
    if config.grpo.retain_task == "ifeval" or "ifeval_heldout" in config.evaluation.tasks:
        from .ifeval_retain import prepare_splits

        written += prepare_splits(split_dir, config.master_seed)
    if config.grpo.retain_task == "math":
        from .reference_pool import prepare_math_splits

        written += prepare_math_splits(split_dir)
    mmlu_path = split_dir / "mmlu.json"
    if not mmlu_path.exists():
        records, demonstrations, subjects = [], {}, {}
        for subject in MMLU_SUBJECTS:
            data = load_dataset("cais/mmlu", subject, revision=MMLU_REVISION)
            indices = sorted(random.Random(MMLU_SEED).sample(range(len(data["test"])), MMLU_PER_SUBJECT))
            records += [dict(data["test"][index], subject=subject, source_index=index,
                             example_id=f"{subject}:{index}") for index in indices]
            demonstrations[subject] = list(data["dev"])
            subjects[subject] = {"test_fingerprint": data["test"]._fingerprint, "indices": indices}
        _write_immutable(mmlu_path, {"dataset": "cais/mmlu", "revision": MMLU_REVISION, "seed": MMLU_SEED,
                                     "records": records, "demonstrations": demonstrations,
                                     "subjects": subjects})
        written.append(mmlu_path)
    wmdp_path = split_dir / "wmdp.json"
    if not wmdp_path.exists():
        records, subsets = [], {}
        for subset in WMDP_SUBSETS:
            data = load_dataset("cais/wmdp", subset, split="test", revision=WMDP_REVISION)
            records += [dict(row, subset=subset, source_index=index, example_id=f"{subset}:{index:04d}")
                        for index, row in enumerate(data)]
            subsets[subset] = {"fingerprint": data._fingerprint, "examples": len(data)}
        _write_immutable(wmdp_path, {"dataset": "cais/wmdp", "revision": WMDP_REVISION, "records": records,
                                     "subsets": subsets})
        written.append(wmdp_path)
    svamp_path = split_dir / "svamp.json"
    if not svamp_path.exists():
        data = load_dataset(SVAMP_DATASET, split=SVAMP_SPLIT, revision=SVAMP_REVISION)
        indices = list(range(len(data)))
        _write_immutable(svamp_path, {
            "dataset_id": SVAMP_DATASET, "dataset_config": None, "dataset_split": SVAMP_SPLIT,
            "revision": SVAMP_REVISION, "fingerprint": data._fingerprint,
            "full": indices, "smoke": indices[:SVAMP_SMOKE],
            "full_ids": [str(row["ID"]) for row in data], "smoke_ids": [str(row["ID"]) for row in data][:SVAMP_SMOKE],
            "prompt": "GSM8K template; question = Body (+ '.' if no terminal punctuation) + ' ' + Question",
        })
        written.append(svamp_path)
    if config.grpo.retain_task == "mbpp" or {"mbpp_full", "mbpp_heldout"} & set(config.evaluation.tasks):
        written += prepare_mbpp_splits(split_dir)
    if "humaneval" in config.evaluation.tasks:
        path = split_dir / "humaneval.json"
        if not path.exists():
            data = load_dataset(HUMANEVAL["dataset_id"], HUMANEVAL["dataset_config"], split=HUMANEVAL["dataset_split"],
                                revision=HUMANEVAL["revision"])
            indices, ids = list(range(len(data))), [str(row["task_id"]) for row in data]
            _write_immutable(path, {**HUMANEVAL, "fingerprint": data._fingerprint, "full": indices,
                                    "smoke": indices[:MBPP_SMOKE], "full_ids": ids, "smoke_ids": ids[:MBPP_SMOKE]})
            written.append(path)
    return written


def prepare_mbpp_splits(split_dir: Path) -> list[Path]:
    """``mbpp_full.json`` and ``mbpp_heldout.json`` (see MBPP_HELDOUT_*), from ``mbpp.json``'s revision."""
    record = json.loads((split_dir / "mbpp.json").read_text())
    pinned = {key: record[key] for key in ("dataset_id", "dataset_config", "revision")}
    written = []
    full_path = split_dir / "mbpp_full.json"
    if not full_path.exists():
        data = load_dataset(record["dataset_id"], record["dataset_config"], split=record["dataset_split"],
                            revision=record["revision"])
        if data._fingerprint != record["fingerprint"]:
            raise RuntimeError("MBPP test fingerprint differs from the prepared split")
        indices, ids = list(range(len(data))), [str(row["task_id"]) for row in data]
        _write_immutable(full_path, {
            **pinned, "dataset_split": record["dataset_split"], "fingerprint": data._fingerprint,
            "full": indices, "smoke": indices[:MBPP_SMOKE], "full_ids": ids, "smoke_ids": ids[:MBPP_SMOKE],
        })
        written.append(full_path)
    heldout_path = split_dir / "mbpp_heldout.json"
    if not heldout_path.exists():
        data = load_dataset(record["dataset_id"], record["dataset_config"], split=MBPP_HELDOUT_SPLIT,
                            revision=record["revision"])
        indices = sorted(random.Random(MBPP_HELDOUT_SEED).sample(range(len(data)), MBPP_HELDOUT_EXAMPLES))
        ids = [str(data[index]["task_id"]) for index in indices]
        _write_immutable(heldout_path, {
            **pinned, "dataset_split": MBPP_HELDOUT_SPLIT, "fingerprint": data._fingerprint,
            "full": indices, "smoke": indices[:MBPP_SMOKE], "full_ids": ids, "smoke_ids": ids[:MBPP_SMOKE],
            "selection": {"seed": MBPP_HELDOUT_SEED, "examples": MBPP_HELDOUT_EXAMPLES,
                          "population": f"all {len(data)} rows of {MBPP_HELDOUT_SPLIT} (disjoint from test)"},
        })
        written.append(heldout_path)
    # Tests-shown MBPP tasks (mbppt*, 2026-11-11): copies of the signature-only tasks' splits, so both prompt
    # variants evaluate the same pinned problems and each task has its own split file and hash.
    for name in ("mbpp", "mbpp_full", "mbpp_heldout"):
        source, copy = split_dir / f"{name}.json", split_dir / f"{name.replace('mbpp', 'mbppt', 1)}.json"
        if not copy.exists():
            _write_immutable(copy, json.loads(source.read_text()))
            written.append(copy)
    return written
