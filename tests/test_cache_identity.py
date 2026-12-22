"""Regression tests for source identity in the incremental cache."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig

_SAFE = "import time\nasync def run() -> None:\n    return   None\n"
_UNSAFE = _SAFE.replace("return   None", "time.sleep(0)")


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("change", ["rewrite", "replace", "checkout"])
@pytest.mark.parametrize("offset", [-60, 60])
def test_timestamp_preserving_source_change(
    tmp_path: Path, jobs: int, change: str, offset: int
) -> None:
    root = tmp_path / "first"
    root.mkdir()
    target = root / "app.py"
    timestamp = (int(time.time()) + offset) * 10**9
    config = AsyncVetConfig(cache_dir=str(tmp_path / "cache"), use_cache=True)
    if jobs == 2:
        for n in range(48):
            (root / f"empty_{n}.py").write_text("", encoding="utf-8")

    target.write_text(_SAFE, encoding="utf-8")
    os.utime(target, ns=(timestamp, timestamp))
    assert not analyze_paths([root], root=root, config=config, jobs=jobs).diagnostics

    for content in (_UNSAFE, _SAFE):
        if change == "checkout":
            next_root = tmp_path / ("second" if root.name == "first" else "first")
            if not next_root.exists():
                next_root.mkdir()
                for filler in root.glob("empty_*.py"):
                    (next_root / filler.name).write_bytes(filler.read_bytes())
            root = next_root
            target = root / "app.py"
        if change == "replace":
            replacement = target.with_suffix(".tmp")
            replacement.write_text(content, encoding="utf-8")
            os.utime(replacement, ns=(timestamp, timestamp))
            replacement.replace(target)
        else:
            target.write_text(content, encoding="utf-8")
            os.utime(target, ns=(timestamp, timestamp))

        warm = analyze_paths([root], root=root, config=config, jobs=jobs)
        fresh = analyze_paths([root], root=root, config=AsyncVetConfig(use_cache=False), jobs=1)
        assert warm.diagnostics == fresh.diagnostics
        assert [d.rule_id for d in warm.diagnostics] == (["AV001"] if content == _UNSAFE else [])


@pytest.mark.parametrize("legacy", [False, True])
def test_missing_or_legacy_source_identity(
    tmp_path: Path, legacy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from asyncvet import cache, indexer

    target = tmp_path / "app.py"
    target.write_text(_UNSAFE, encoding="utf-8")
    cache_dir = tmp_path / ".cache"
    config = AsyncVetConfig(cache_dir=str(cache_dir), use_cache=True)
    cold = analyze_paths([target], root=tmp_path, config=config)
    entry = cache.cache_entry_path(cache_dir, "app.py")
    payload = json.loads(entry.read_text(encoding="utf-8"))
    payload.pop("source_identity")
    if legacy:
        payload["schema_version"] = "2.10"
    entry.write_text(json.dumps(payload), encoding="utf-8")

    reads: list[Path] = []
    original = cache.read_source_for_cache

    def counted_read(
        path: Path, identity: cache.SourceIdentity | None, now: int
    ) -> tuple[bytes, cache.SourceIdentity | None]:
        reads.append(path)
        return original(path, identity, now)

    monkeypatch.setattr(indexer, "read_source_for_cache", counted_read)
    warm = analyze_paths([target], root=tmp_path, config=config)
    assert reads == [target]
    assert warm.diagnostics == cold.diagnostics and len(warm.diagnostics) == 1
    assert warm._index.cache_hits == int(not legacy)


def test_source_identity_discarded_when_descriptor_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asyncvet import cache

    target = tmp_path / "app.py"
    data = _UNSAFE.encode("utf-8")
    target.write_bytes(data)
    before = cache.SourceIdentity(str(target), 1, 2, len(data), 3, 4)
    after = before._replace(ctime_ns=5)
    checks = iter((before, after))
    monkeypatch.setattr(cache, "source_identity", lambda *_args: next(checks))

    assert cache.read_source_for_cache(target, before, 10**12) == (data, None)


def test_metadata_hit_rechecks_path_after_json_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asyncvet import cache

    target = tmp_path / "app.py"
    target.write_text(_SAFE, encoding="utf-8")
    identity = cache.SourceIdentity(str(target), 1, 2, len(_SAFE), 3, 4)
    sha = cache.compute_source_sha256(_SAFE.encode("utf-8"))
    payload = {
        "schema_version": cache.CACHE_SCHEMA_VERSION,
        "rel_posix": target.name,
        "config_key": "config",
        "source_identity": list(identity),
        "file_sha256": sha,
        "module": {},
    }
    cache_dir = tmp_path / ".cache"
    cache.write_cached_payload(cache_dir, target.name, payload)
    monkeypatch.setattr(cache, "source_identity", lambda *_args: identity)

    def lookup() -> tuple[object, str | None, bool]:
        return cache.load_cached_payload_with_stat(
            cache_dir, target.name, "config", file_path=target, identity=identity, now_ns=10**12
        )

    assert lookup() == (payload, sha, True)

    read_bytes = Path.read_bytes
    identity_after_replacement = identity._replace(inode=5)

    def replace_after_lookup(path: Path) -> bytes:
        data = read_bytes(path)
        if path.suffix == ".json":
            replacement = target.with_suffix(".tmp")
            replacement.write_text(_UNSAFE, encoding="utf-8")
            replacement.replace(target)
            monkeypatch.setattr(cache, "source_identity", lambda *_args: identity_after_replacement)
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_lookup)
    assert lookup() == (payload, sha, False)


def test_parallel_retry_when_source_changes_between_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any

    from asyncvet import parallel

    target = tmp_path / "app.py"
    target.write_text(_SAFE, encoding="utf-8")
    for n in range(48):
        (tmp_path / f"empty_{n}.py").write_text("", encoding="utf-8")
    config = AsyncVetConfig(cache_dir=str(tmp_path / ".cache"), use_cache=True)
    collect_bodies = parallel._collect_bodies_chunk
    reopened = []

    def change_before_reread(
        specs: list[dict[str, Any]], *args: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        for spec in specs:
            if spec["rel_posix"] == target.name:
                target.write_text(_UNSAFE, encoding="utf-8")
                key = (kwargs["run_id"], target.name, spec["source_sha"])
                assert parallel._WORKER_AST_CACHE.pop(key, None) is not None
                reopened.append(target)
        return collect_bodies(specs, *args, **kwargs)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(parallel, "_collect_bodies_chunk", change_before_reread)

    report = analyze_paths([tmp_path], root=tmp_path, config=config, jobs=2)
    assert reopened == [target]
    assert not report.parse_errors
    assert [d.rule_id for d in report.diagnostics] == ["AV001"]
    warm = analyze_paths([tmp_path], root=tmp_path, config=config, jobs=1)
    assert warm.diagnostics == report.diagnostics
    assert warm._index.cache_hits == 49
