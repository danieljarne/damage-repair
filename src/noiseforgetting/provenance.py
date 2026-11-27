"""Code-version provenance: which commit (plus uncommitted diff) produced an artifact."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    ).stdout


def _working_tree_patch() -> tuple[str, int]:
    """Uncommitted tracked changes plus untracked (non-ignored) files, as one git patch."""
    patch = _git("diff", "HEAD", "--binary")
    untracked = [line for line in _git("ls-files", "--others", "--exclude-standard").splitlines() if line]
    for path in untracked:
        # --no-index exits 1 when files differ, which is the expected case here.
        patch += subprocess.run(
            ["git", "diff", "--no-index", "--binary", "/dev/null", path],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
        ).stdout
    return patch, len(untracked)


@functools.lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
    """Commit, dirty flag and a digest of the full working-tree patch.

    ``diff_sha256`` identifies the exact patch (tracked edits and untracked files); the
    pipeline stores the patch itself under ``<run>/code/`` so a dirty-tree result remains
    reproducible with ``git apply``.
    """
    pinned = os.environ.get("NF_CODE_VERSION_FILE")
    if pinned:  # a job's code snapshot: what this process actually runs (see snapshot())
        return json.loads(Path(pinned).read_text())["version"]
    try:
        commit = _git("rev-parse", "HEAD").strip()
        patch, untracked = _working_tree_patch()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "diff_sha256": None, "untracked_files": None}
    return {
        "commit": commit,
        "dirty": bool(patch),
        "diff_sha256": hashlib.sha256(patch.encode()).hexdigest() if patch else None,
        "untracked_files": untracked,
    }


def save_patch(directory: Path) -> Path | None:
    """Write the current working-tree patch to ``directory`` (content-addressed)."""
    version = code_version()
    if not version["diff_sha256"]:
        return None
    path = directory / f"{version['commit'][:12]}-{version['diff_sha256'][:12]}.patch"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pinned = os.environ.get("NF_CODE_VERSION_FILE")
        path.write_text(json.loads(Path(pinned).read_text())["patch"] if pinned else _working_tree_patch()[0])
    return path


def snapshot(target: Path) -> None:
    """Pin a job's code: copy the package (and configs) and record its version and patch.

    Job scripts put ``<target>/src`` first on PYTHONPATH and set NF_CODE_VERSION_FILE, so a
    ``git pull`` while the job runs changes neither the code it executes (lazy imports, training
    and evaluation subprocesses included) nor the commit its manifests record.
    """
    target.mkdir(parents=True, exist_ok=True)
    for name in ("src", "configs"):
        shutil.copytree(PROJECT_ROOT / name, target / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    version = code_version()
    patch = _working_tree_patch()[0] if version["diff_sha256"] else ""
    (target / "code_version.json").write_text(json.dumps({"version": version, "patch": patch}))


if __name__ == "__main__" and sys.argv[1:2] == ["--snapshot"]:
    snapshot(Path(sys.argv[2]))
    print(f"code snapshot {sys.argv[2]}: {code_version()}")
