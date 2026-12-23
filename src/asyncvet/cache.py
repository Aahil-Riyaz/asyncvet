"""Safe, deterministic JSON per-file index and AST diagnostic cache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

CACHE_SCHEMA_VERSION = "2.11"
_RACY_TIMESTAMP_GUARD_NS = 2_000_000_000


class SourceIdentity(NamedTuple):
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


def source_identity(file_path: Path, st: os.stat_result, now_ns: int) -> SourceIdentity | None:
    """Return a metadata key only when ctime represents a status change."""
    if os.name != "posix" or not stat.S_ISREG(st.st_mode):
        # Windows' st_ctime_ns historically reports creation time.
        return None
    ctime_ns = getattr(st, "st_ctime_ns", None)
    if (
        not st.st_ino
        or not ctime_ns
        or now_ns - max(st.st_mtime_ns, ctime_ns) <= _RACY_TIMESTAMP_GUARD_NS
    ):
        return None
    return SourceIdentity(
        str(file_path.absolute()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, ctime_ns
    )


def read_source_for_cache(
    file_path: Path, identity: SourceIdentity | None, now_ns: int
) -> tuple[bytes, SourceIdentity | None]:
    """Tie cache metadata to the opened file and discard it on a racing change."""
    if identity is None:
        return file_path.read_bytes(), None
    with file_path.open("rb") as source:
        before = source_identity(file_path, os.fstat(source.fileno()), now_ns)
        data = source.read()
        after = source_identity(file_path, os.fstat(source.fileno()), now_ns)
    # Hash-based reuse remains possible without a trustworthy metadata snapshot.
    if before != identity or after != identity or len(data) != identity.size:
        identity = None
    return data, identity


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
    file_path: Path,
    identity: SourceIdentity | None,
    now_ns: int,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Read cache JSON once; return `(payload, cached_sha, is_stat_hit)`.

    When the file identity matches outside the timestamp guard, callers can skip
    opening and hashing the source. Other valid entries can be checked by hash
    without reading the JSON twice.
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
    cached_identity = data.get("source_identity")
    is_stat_hit = (
        identity is not None
        and isinstance(cached_identity, list)
        and cached_identity == list(identity)
        and all(type(value) is int for value in cached_identity[1:])
    )
    if is_stat_hit:
        # Do not reuse a hit if the path changed while the cache JSON was read.
        try:
            is_stat_hit = source_identity(file_path, file_path.stat(), now_ns) == identity
        except OSError:
            is_stat_hit = False
    return data, cached_sha, is_stat_hit


def refresh_cached_source_identity(
    cache_root: Path, rel_posix: str, payload: dict[str, Any], identity: SourceIdentity | None
) -> None:
    """Enable later metadata hits after a stable read confirms the cached hash."""
    if identity is not None and payload.get("source_identity") != list(identity):
        payload["source_identity"] = list(identity)
        write_cached_payload(cache_root, rel_posix, payload)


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
