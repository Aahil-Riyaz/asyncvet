"""Safe, deterministic JSON per-file index and AST diagnostic cache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = "2.10"
_RACY_MTIME_GUARD_NS = 2_000_000_000


def compute_source_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for raw source bytes."""
    return hashlib.sha256(data).hexdigest()


def make_cache_config_key(
    *,
    tool_version: str,
    extra_offloads: tuple[str, ...],
    custom_rules: tuple[str, ...] = (),
) -> str:
    """Compute a deterministic cache invalidation key covering version, Python, and config."""
    py_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    payload = json.dumps(
        {
            "schema": CACHE_SCHEMA_VERSION,
            "version": tool_version,
            "python": py_minor,
            "offloads": sorted(extra_offloads),
            "custom_rules": sorted(custom_rules),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def cache_entry_path(cache_root: Path, rel_posix: str) -> Path:
    """Map a relative POSIX path to a deterministic cache JSON file inside *cache_root*."""
    digest = hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:24]
    return cache_root / f"{digest}.json"


def load_cached_payload(
    cache_root: Path,
    rel_posix: str,
    file_sha256: str,
    config_key: str,
) -> dict[str, Any] | None:
    """Return validated JSON payload for *rel_posix* or `None` on miss/corruption."""
    entry = cache_entry_path(cache_root, rel_posix)
    try:
        raw_bytes = entry.read_bytes()
    except OSError:
        return None
    try:
        data = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    if (
        data.get("schema_version") != CACHE_SCHEMA_VERSION
        or data.get("rel_posix") != rel_posix
        or data.get("file_sha256") != file_sha256
        or data.get("config_key") != config_key
    ):
        return None
    module_data = data.get("module")
    if not isinstance(module_data, dict):
        return None
    return data


def load_cached_payload_with_stat(
    cache_root: Path,
    rel_posix: str,
    config_key: str,
    *,
    file_size: int,
    file_mtime_ns: int,
    now_ns: int,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Read cache JSON once; return `(payload, cached_sha, is_stat_hit)`.

    When the cache entry is valid and `(file_size, file_mtime_ns)` matches with an mtime
    safely outside the 2-second racy-git window, `is_stat_hit=True` lets callers skip
    opening and hashing the source file. Otherwise `(data, cached_sha, False)` is returned
    so callers only need to compute `sha256` without re-reading the JSON cache file.
    Returns `(None, None, False)` on miss or corruption.
    """
    entry = cache_entry_path(cache_root, rel_posix)
    try:
        raw_bytes = entry.read_bytes()
    except OSError:
        return None, None, False
    try:
        data = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None, None, False
    if not isinstance(data, dict):
        return None, None, False
    if (
        data.get("schema_version") != CACHE_SCHEMA_VERSION
        or data.get("rel_posix") != rel_posix
        or data.get("config_key") != config_key
    ):
        return None, None, False
    module_data = data.get("module")
    cached_sha = data.get("file_sha256")
    if not isinstance(module_data, dict) or not isinstance(cached_sha, str) or not cached_sha:
        return None, None, False
    is_stat_hit = (
        data.get("file_size") == file_size
        and data.get("file_mtime_ns") == file_mtime_ns
        and abs(now_ns - file_mtime_ns) > _RACY_MTIME_GUARD_NS
    )
    return data, cached_sha, is_stat_hit


def write_cached_payload(
    cache_root: Path,
    rel_posix: str,
    payload: dict[str, Any],
) -> None:
    """Atomically write *payload* as UTF-8 JSON inside *cache_root*."""
    target = cache_entry_path(cache_root, rel_posix)
    tmp_path: Path | None = None
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, separators=(",", ":"))
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp-",
            suffix=".json",
            dir=str(cache_root),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_path, target)
    except OSError:
        if tmp_path is not None and tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
