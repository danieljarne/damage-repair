"""Immutable model-state manifests and reproducibility metadata."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, Iterable


STATE_SCHEMA_VERSION = 1


@dataclasses.dataclass(frozen=True)
class NoiseEvent:
    sigma: float
    seed: int
    algorithm: str = "iid-gaussian-fp32-v1"


@dataclasses.dataclass(frozen=True)
class ModelState:
    source: str
    revision: str | None
    condition: str
    cycle: int
    phase: str
    noise_events: tuple[NoiseEvent, ...] = ()
    parent_state_id: str | None = None
    checkpoint_hash: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "source": self.source,
            "revision": self.revision,
            "condition": self.condition,
            "cycle": self.cycle,
            "phase": self.phase,
            "noise_events": [dataclasses.asdict(event) for event in self.noise_events],
            "parent_state_id": self.parent_state_id,
            "checkpoint_hash": self.checkpoint_hash,
        }

    @property
    def state_id(self) -> str:
        payload = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:20]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelState":
        return cls(
            source=raw["source"],
            revision=raw.get("revision"),
            condition=raw["condition"],
            cycle=int(raw["cycle"]),
            phase=raw["phase"],
            noise_events=tuple(NoiseEvent(**event) for event in raw.get("noise_events", [])),
            parent_state_id=raw.get("parent_state_id"),
            checkpoint_hash=raw.get("checkpoint_hash"),
        )


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_sha256(path: str | Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def environment_metadata(packages: Iterable[str] = ()) -> dict[str, Any]:
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def read_jsonl(path: str | Path) -> list[Any]:
    """Read JSONL split on LF only. ``str.splitlines`` also splits on U+2028/U+0085/U+001C...,
    which ``json.dumps(ensure_ascii=False)`` leaves raw inside strings (degraded models emit them)."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_json_atomic(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    temporary.replace(path)


def claim_manifest(directory: str | Path, manifest: dict[str, Any]) -> bool:
    """Create an immutable manifest, or return False for an identical completed state."""
    directory = Path(directory)
    path = directory / "manifest.json"
    digest = stable_digest(manifest)
    if path.exists():
        existing = json.loads(path.read_text())
        if stable_digest(existing) != digest:
            raise RuntimeError(f"refusing to reuse {directory}: manifest differs")
        return not (directory / "metrics.json").exists()
    directory.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, manifest)
    return True

