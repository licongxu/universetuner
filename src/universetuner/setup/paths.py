"""Decide where a training job may read and write."""

from __future__ import annotations

import os
from typing import Literal

StorageKind = Literal["data", "model", "output"]


class StorageError(ValueError):
    """A path would put training data or job files on the wrong disk."""


def infer_file_format(path: str, explicit: Literal["json", "parquet"] | None) -> Literal["json", "parquet"]:
    """Use the suffix when the caller does not name a format."""
    if explicit is not None:
        return explicit
    suffix = path.lower().split("?", 1)[0]
    if suffix.endswith((".json", ".jsonl")):
        return "json"
    if suffix.endswith(".parquet"):
        return "parquet"
    raise StorageError(f"Cannot tell json from parquet for {path}. Pass file_format.")


def resolve_storage(
    path: str,
    *,
    kind: StorageKind,
    allowed_roots: tuple[str, ...] = ("/mnt/data",),
) -> str:
    """Accept gs:// data, and local paths only under an allowed root.

    Job files and any local copy stay off the home disk. A symlink whose
    real path is under an allowed root is accepted.
    """
    if kind not in ("data", "model", "output"):
        raise StorageError(f"Unknown storage kind: {kind}")
    stripped = path.strip()
    if not stripped:
        raise StorageError(f"{kind} path is empty.")
    if stripped.startswith("gs://"):
        if kind == "output":
            raise StorageError("Write the job files under an allowed local root. The dataset can stay on GCS.")
        return stripped
    if not os.path.isabs(stripped):
        raise StorageError(f"{kind} path must be gs:// or absolute: {stripped}")
    real = os.path.realpath(stripped)
    roots = tuple(os.path.realpath(root) for root in allowed_roots)
    if any(real == root or real.startswith(root + os.sep) for root in roots):
        return stripped
    raise StorageError(
        f"{kind} path {stripped} is outside {', '.join(allowed_roots)}. "
        "Keep datasets and job files on /mnt/data, or leave the dataset on GCS."
    )
