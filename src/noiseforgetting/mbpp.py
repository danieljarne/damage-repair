"""Resource-limited sandboxed execution for generated MBPP programs.

Two backends, chosen by the image reference: Docker (``python:3.12-slim@sha256:…``, the original
sandbox) and Apptainer (``/path/python_3.12-slim.sif@sha256:<file sha256>``) for clusters without a
Docker daemon such as Isambard-AI. They are recorded as different sandbox versions, so their
results never mix silently under one task identity.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from typing import Any, Iterable


SANDBOX_VERSION = "docker-prctl-nnp-v2"
APPTAINER_SANDBOX_VERSION = "apptainer-containall-nonet-rlimit-v1"
APPTAINER_MEMORY_BYTES = 256 * 1024**2
APPTAINER_FILE_BYTES = 16 * 1024**2
APPTAINER_EXTRA_TASKS = 64
PREFLIGHT_ATTEMPTS = 5
# Timed-out candidates are re-run (fewer at a time) up to this many more times. The wall-clock limit includes
# container start-up, and under node load start-up alone can exceed it: on 2026-11-10 up to 43% of a
# 500-item evaluation timed out this way (normal: <= 1%). A program that really runs too long times out
# on every attempt, so retries only remove start-up artefacts. Rows record their attempts.
TIMEOUT_RETRIES = 2
TIMEOUT_RETRY_WORKERS = 4
_CLEANUP_LOCK = threading.Lock()
_CLEANUP_ATTEMPTS = 3
_NO_NEW_PRIVS_PREAMBLE = """\
import ctypes as __nf_ctypes
__nf_libc = __nf_ctypes.CDLL(None, use_errno=True)
__nf_prctl = __nf_libc.prctl
__nf_prctl.argtypes = [__nf_ctypes.c_int, __nf_ctypes.c_ulong, __nf_ctypes.c_ulong, __nf_ctypes.c_ulong, __nf_ctypes.c_ulong]
__nf_prctl.restype = __nf_ctypes.c_int
if __nf_prctl(38, 1, 0, 0, 0) != 0:
    raise OSError(__nf_ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
with open("/proc/self/status", encoding="utf-8") as __nf_status:
    if "NoNewPrivs:\\t1" not in __nf_status.read():
        raise RuntimeError("no-new-privileges was not applied")
del __nf_status, __nf_prctl, __nf_libc, __nf_ctypes
"""


@dataclasses.dataclass(frozen=True)
class MBPPResult:
    passed: bool
    challenge_passed: bool | None
    status: str
    stderr: str


def is_apptainer_image(image: str | None) -> bool:
    return bool(image) and image.split("@sha256:", 1)[0].endswith(".sif")


@functools.lru_cache(maxsize=8)
def _sif_sha256(path: str, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_sif(image: str) -> str:
    """``path@sha256:<digest>`` for an Apptainer image file (the analogue of a Docker digest)."""
    path = image.split("@sha256:", 1)[0]
    return f"{path}@sha256:{_sif_sha256(path, os.stat(path).st_mtime_ns)}"


def _sif_path(image: str) -> str:
    """Verify a pinned SIF still has its recorded content, and return its path."""
    path, _, pinned = image.partition("@sha256:")
    actual = _sif_sha256(path, os.stat(path).st_mtime_ns)
    if pinned and actual != pinned:
        raise RuntimeError(f"MBPP sandbox image {path} changed: sha256 {actual} != pinned {pinned}")
    return path


def require_sandbox(image: str | None = None) -> None:
    if not is_apptainer_image(image):
        require_docker(image)
        return
    if not shutil.which("apptainer"):
        raise RuntimeError("Apptainer is required for the MBPP sandbox image " + str(image))
    # Container start-up on Isambard is occasionally very slow (2026-11-10: an empty program exceeded 30 s);
    # wait it out a few times before failing the job.
    for attempt in range(PREFLIGHT_ATTEMPTS):
        passed, _, stderr = _execute(_program("", "", []), image, 30.0)
        if passed:
            return
        if attempt + 1 < PREFLIGHT_ATTEMPTS:
            time.sleep(60)
    raise RuntimeError(f"MBPP Apptainer sandbox preflight failed: {stderr.strip()}")


def require_docker(image: str | None = None) -> None:
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required for MBPP evaluation")
    check = subprocess.run(
        ["docker", "info", "--format", "{{json .ServerVersion}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if check.returncode:
        raise RuntimeError(f"Docker is installed but inaccessible: {check.stderr.strip()}")
    if image is not None:
        passed, _, stderr = _execute(_program("", "", []), image, 5.0)
        if not passed:
            raise RuntimeError(f"MBPP sandbox preflight failed: {stderr.strip()}")


def _program(code: str, setup: str, tests: list[str]) -> str:
    return "\n".join(
        [_NO_NEW_PRIVS_PREAMBLE, code, setup, *tests, "print('__NOISEFORGETTING_PASS__')", ""]
    )


def _remove_container(container_name: str) -> None:
    """Remove one known sandbox without flooding Docker during parallel timeouts."""
    failures: list[str] = []
    # A batch can time out many candidates simultaneously. Serializing daemon-side removals
    # prevents dozens of competing `docker rm` clients from timing out and aborting scoring.
    with _CLEANUP_LOCK:
        for attempt in range(1, _CLEANUP_ATTEMPTS + 1):
            try:
                removed = subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except subprocess.TimeoutExpired:
                failures.append(f"attempt {attempt} timed out")
            except OSError as error:
                failures.append(f"attempt {attempt} failed: {error}")
            else:
                if removed.returncode == 0 or "No such container" in removed.stderr:
                    return
                failures.append(f"attempt {attempt} failed: {removed.stderr.strip()}")
            if attempt < _CLEANUP_ATTEMPTS:
                time.sleep(0.25 * attempt)
    raise RuntimeError(
        f"could not remove MBPP sandbox {container_name!r} after interruption: "
        + "; ".join(failures)
    )


def _user_tasks() -> int:
    """Threads owned by this UID on the host: RLIMIT_NPROC counts them all, inside or outside."""
    uid, total = os.getuid(), 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            status = open(f"/proc/{entry.name}/status", encoding="utf-8").read()
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        if int(fields.get("Uid", "-1").split()[0]) == uid:
            total += int(fields.get("Threads", "1"))
    return total


def _rlimit_preamble(timeout: float) -> str:
    """Docker enforces memory/pids/CPU with cgroups; unprivileged Apptainer uses rlimits instead."""
    return (
        "import resource as __nf_r\n"
        f"__nf_r.setrlimit(__nf_r.RLIMIT_AS, ({APPTAINER_MEMORY_BYTES}, {APPTAINER_MEMORY_BYTES}))\n"
        f"__nf_r.setrlimit(__nf_r.RLIMIT_FSIZE, ({APPTAINER_FILE_BYTES}, {APPTAINER_FILE_BYTES}))\n"
        f"__nf_r.setrlimit(__nf_r.RLIMIT_CPU, ({math.ceil(timeout)}, {math.ceil(timeout)}))\n"
        f"__nf_r.setrlimit(__nf_r.RLIMIT_NPROC, ({_user_tasks() + APPTAINER_EXTRA_TASKS},) * 2)\n"
        "del __nf_r\n"
    )


def _execute_apptainer(program: str, image: str, timeout: float) -> tuple[bool, str, str]:
    command = [
        "apptainer", "exec", "--containall", "--cleanenv", "--no-home", "--no-init", "--pwd", "/",
        "--net", "--network", "none", _sif_path(image), "python", "-I", "-",
    ]
    try:
        # Without a daemon, killing the client on timeout ends the container: no cleanup needed.
        completed = subprocess.run(
            command, input=_rlimit_preamble(timeout) + program, text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout", "execution exceeded wall-clock limit"
    passed = completed.returncode == 0 and "__NOISEFORGETTING_PASS__" in completed.stdout
    return passed, "passed" if passed else "failed", completed.stderr[-4000:]


def _execute(program: str, image: str, timeout: float) -> tuple[bool, str, str]:
    if is_apptainer_image(image):
        return _execute_apptainer(program, image, timeout)
    container_name = f"noiseforgetting-mbpp-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "-i",
        "--name", container_name,
        "--label", "noiseforgetting.role=mbpp",
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
        "--memory", "256m",
        "--cpus", "1",
        "--pids-limit", "64",
        image,
        "python", "-I", "-",
    ]
    try:
        completed = subprocess.run(
            command,
            input=program,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        _remove_container(container_name)
        return False, "timeout", "execution exceeded wall-clock limit"
    except BaseException:
        _remove_container(container_name)
        raise
    passed = completed.returncode == 0 and "__NOISEFORGETTING_PASS__" in completed.stdout
    return passed, "passed" if passed else "failed", completed.stderr[-4000:]


def score_candidate(
    code: str,
    setup: str,
    tests: list[str],
    challenge_tests: list[str],
    image: str,
    timeout: float,
) -> MBPPResult:
    passed, status, stderr = _execute(_program(code, setup, tests), image, timeout)
    challenge_passed: bool | None = None
    if passed and challenge_tests:
        challenge_passed, _, challenge_stderr = _execute(
            _program(code, setup, tests + challenge_tests), image, timeout
        )
        stderr = "\n".join(part for part in (stderr, challenge_stderr) if part)
    return MBPPResult(passed, challenge_passed, status, stderr)


def score_many(
    records: Iterable[dict[str, Any]], image: str, workers: int, timeout: float
) -> list[dict[str, Any]]:
    require_sandbox(image)
    rows = list(records)

    def score(row: dict[str, Any]) -> dict[str, Any]:
        # HumanEval rows carry their prompt's import lines (``code_prefix``) so an answer that omits
        # e.g. ``from typing import List`` is still judged on its logic; MBPP rows have none.
        result = score_candidate(
            row["reference"].get("code_prefix", "") + (row.get("parsed_answer") or ""),
            row["reference"]["test_setup_code"],
            row["reference"]["test_list"],
            row["reference"]["challenge_test_list"],
            image,
            timeout,
        )
        return {**row, **dataclasses.asdict(result), "correct": result.passed}

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 32)) as executor:
        scored = list(executor.map(score, rows))
    return retry_timeouts(scored, score)


def retry_timeouts(scored: list[dict[str, Any]], score) -> list[dict[str, Any]]:
    """Re-run timed-out rows (see TIMEOUT_RETRIES); ``attempts`` records how many runs a row took."""
    for attempt in range(2, TIMEOUT_RETRIES + 2):
        pending = [i for i, row in enumerate(scored) if row.get("status") == "timeout"]
        if not pending:
            break
        with concurrent.futures.ThreadPoolExecutor(max_workers=TIMEOUT_RETRY_WORKERS) as executor:
            for i, row in zip(pending, executor.map(score, [scored[i] for i in pending])):
                scored[i] = {**row, "attempts": attempt}
    return scored


def docker_policy_json(image: str) -> str:
    if is_apptainer_image(image):
        return json.dumps(
            {
                "version": APPTAINER_SANDBOX_VERSION,
                "image": image,
                "network": "none",
                "read_only": True,
                "host_mounts": False,
                "isolation": "containall-cleanenv-no-home",
                "rlimits": {"address_space": APPTAINER_MEMORY_BYTES, "file_size": APPTAINER_FILE_BYTES,
                            "cpu_seconds": "ceil(timeout)", "extra_tasks": APPTAINER_EXTRA_TASKS},
                "no_new_privileges": "prctl-before-candidate",
            },
            sort_keys=True,
        )
    return json.dumps(
        {
            "version": SANDBOX_VERSION,
            "image": image,
            "network": "none",
            "read_only": True,
            "host_mounts": False,
            "capabilities": "dropped",
            "no_new_privileges": "prctl-before-candidate",
        },
        sort_keys=True,
    )
