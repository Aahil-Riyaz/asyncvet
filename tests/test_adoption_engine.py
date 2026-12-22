"""TDD tests for JSON incremental cache, baseline ratchet mode, and --changed-since."""

from __future__ import annotations

import ast
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.baseline import BaselineError, load_baseline, write_baseline
from asyncvet.cache import cache_entry_path, make_cache_config_key
from asyncvet.cli import main
from asyncvet.config import AsyncVetConfig
from asyncvet.models import compute_fingerprint


def test_incremental_json_cache_hits_invalidates_recovers_and_stays_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_py = tmp_path / "db.py"
    api_py = tmp_path / "api.py"
    cache_dir = tmp_path / ".custom_cache"

    db_py.write_text("def fetch() -> int:\n    return 1\n", encoding="utf-8")
    api_py.write_text(
        """
import time
from db import fetch

async def endpoint() -> int:
    if False:
        time.sleep(0.01)
    return fetch()
""",
        encoding="utf-8",
    )

    # 1. Cold run populates JSON cache files under cache_dir
    cfg_cached = AsyncVetConfig(cache_dir=str(cache_dir), use_cache=True)
    cold = analyze_paths([tmp_path], config=cfg_cached, root=tmp_path)
    no_cache = analyze_paths([tmp_path], config=AsyncVetConfig(use_cache=False), root=tmp_path)
    assert [(d.rule_id, d.fingerprint, d.location.line) for d in cold.diagnostics] == [
        (d.rule_id, d.fingerprint, d.location.line) for d in no_cache.diagnostics
    ]
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 2

    # 2. Warm run skips ast.parse completely on unchanged files and stays bit-identical
    orig_parse = ast.parse
    parsed_files: list[str] = []

    def spy_parse(
        source: str, filename: str = "<unknown>", *args: object, **kwargs: object
    ) -> ast.AST:
        parsed_files.append(filename)
        return orig_parse(source, filename, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(ast, "parse", spy_parse)
    warm = analyze_paths([tmp_path], config=cfg_cached, root=tmp_path)
    assert parsed_files == []
    assert [(d.rule_id, d.fingerprint, d.location.line) for d in warm.diagnostics] == [
        (d.rule_id, d.fingerprint, d.location.line) for d in cold.diagnostics
    ]

    # 3. Editing db.py re-parses ONLY db.py while still catching new AV002 in cached api.py!
    db_py.write_text(
        "import requests\ndef fetch() -> int:\n    return requests.get('https://x.invalid').status_code\n",
        encoding="utf-8",
    )
    parsed_files.clear()
    after_edit = analyze_paths([tmp_path], config=cfg_cached, root=tmp_path)
    assert len(parsed_files) == 1
    assert parsed_files[0].endswith("db.py")
    assert sorted(d.rule_id for d in after_edit.diagnostics) == ["AV001", "AV002"]

    # 4. Config invalidation (extra_offloads changes -> cache misses safely)
    parsed_files.clear()
    analyze_paths(
        [tmp_path],
        config=AsyncVetConfig(
            cache_dir=str(cache_dir), use_cache=True, offload_functions=("custom.offload",)
        ),
        root=tmp_path,
    )
    assert len(parsed_files) == 2

    # 5. Corrupt cache file recovers gracefully to fresh parse without crashing
    for cf in cache_dir.glob("*.json"):
        cf.write_text("{corrupt-json", encoding="utf-8")
    monkeypatch.undo()
    recovered = analyze_paths([tmp_path], config=cfg_cached, root=tmp_path)
    assert sorted(d.rule_id for d in recovered.diagnostics) == ["AV001", "AV002"]


def test_baseline_ratchet_cli_occurrence_distinct_and_suppressed_resolved_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    svc = tmp_path / "svc.py"
    svc.write_text(
        """
import time

async def alpha() -> None:
    time.sleep(0.1)

async def beta() -> None:
    time.sleep(0.1)
""",
        encoding="utf-8",
    )
    baseline = tmp_path / ".asyncvet-baseline.json"
    assert main(["check", str(tmp_path), "--generate-baseline", str(baseline)]) == 0
    assert baseline.is_file()
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert len(payload["entries"]) == 2
    assert len({e["fingerprint"] for e in payload["entries"]}) == 2

    # Line shift alone remains suppressed (0 new findings -> exit 0, suppressed=2, resolved=0)
    svc.write_text(
        """
# header comment shifted lines
import time

async def alpha() -> None:
    time.sleep(0.1)

async def beta() -> None:
    time.sleep(0.1)
""",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc = main(["check", str(tmp_path), "--baseline", str(baseline), "--format", "json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["summary"]["total_diagnostics"] == 0
    assert out_json["summary"]["baselined_suppressed"] == 2
    assert out_json["summary"]["baselined_resolved"] == 0

    # Adding a duplicate identical expression inside alpha() AND fixing beta()
    # -> alpha's 2nd occurrence triggers exit 1, suppressed=1, resolved=1!
    svc.write_text(
        """
# header comment shifted lines
import time

async def alpha() -> None:
    time.sleep(0.1)
    time.sleep(0.1)

async def beta() -> None:
    return None
""",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc2 = main(["check", str(tmp_path), "--baseline", str(baseline), "--format", "text"])
    assert rc2 == 1
    out_text = capsys.readouterr().out
    assert "suppressed 1" in out_text.lower()
    assert "1 resolved" in out_text.lower()


def test_changed_since_reverse_call_graph_and_git_ref_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Non-git directory returns clean exit code 2
    assert main(["check", str(tmp_path), "--changed-since", "HEAD"]) == 2

    repo = tmp_path / "repo"
    repo.mkdir()
    db_py = repo / "db.py"
    api_py = repo / "api.py"
    unrelated_py = repo / "unrelated.py"

    db_py.write_text("def query_user() -> int:\n    return 1\n", encoding="utf-8")
    api_py.write_text(
        "from db import query_user\n\nasync def get_profile() -> int:\n    return query_user()\n",
        encoding="utf-8",
    )
    unrelated_py.write_text(
        "import time\n\nasync def background_legacy() -> None:\n    time.sleep(0.5)\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@example.invalid"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)

    # Modify ONLY db.py to introduce blocking I/O; api.py and unrelated.py are untouched.
    db_py.write_text(
        "import requests\ndef query_user() -> int:\n    return requests.get('https://x.invalid').status_code\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(repo)
    # Flag injection attempt rejected cleanly with exit code 2
    assert main(["check", ".", "--changed-since=--upload-pack=evil"]) == 2
    assert main(["check", ".", "--changed-since=-n"]) == 2

    capsys.readouterr()
    rc = main(["check", ".", "--changed-since", "HEAD", "--format", "json"])
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    files_flagged = {d["location"]["file"] for d in data["diagnostics"]}
    assert files_flagged == {"api.py"}
    assert "unrelated.py" not in files_flagged


def test_cache_concurrent_writes_unwritable_dir_and_config_key_sensitivity(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    for i in range(6):
        (proj / f"m{i}.py").write_text(
            f"import time\nasync def f{i}() -> None:\n    time.sleep(0.01)\n",
            encoding="utf-8",
        )

    cache_dir = tmp_path / "shared_cache"
    cfg = AsyncVetConfig(cache_dir=str(cache_dir), use_cache=True)
    expected = [
        (d.rule_id, d.fingerprint)
        for d in analyze_paths(
            [proj], config=AsyncVetConfig(use_cache=False), root=proj
        ).diagnostics
    ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(lambda _: analyze_paths([proj], config=cfg, root=proj), range(8)))

    for rep in reports:
        assert [(d.rule_id, d.fingerprint) for d in rep.diagnostics] == expected
    assert not list(cache_dir.glob(".tmp-*"))

    # File blocking cache directory falls back gracefully without crashing
    blocked_cache = tmp_path / "not_a_dir"
    blocked_cache.write_text("occupied", encoding="utf-8")
    fallback = analyze_paths(
        [proj], config=AsyncVetConfig(cache_dir=str(blocked_cache), use_cache=True), root=proj
    )
    assert [(d.rule_id, d.fingerprint) for d in fallback.diagnostics] == expected

    k1 = make_cache_config_key(tool_version="0.2.0", extra_offloads=("a.b",))
    k2 = make_cache_config_key(tool_version="0.2.1", extra_offloads=("a.b",))
    k3 = make_cache_config_key(tool_version="0.2.0", extra_offloads=("a.b", "c.d"))
    assert len({k1, k2, k3}) == 3
    assert cache_entry_path(cache_dir, "pkg/mod.py") == cache_entry_path(cache_dir, "pkg/mod.py")


def test_baseline_cross_os_normalization_schema_errors_and_empty_baseline(
    tmp_path: Path,
) -> None:
    fp_win = compute_fingerprint("sub\\pkg\\mod.py", "AV001", "time.sleep", "time.sleep(1)")
    fp_posix = compute_fingerprint("sub/pkg/mod.py", "AV001", "time.sleep", "time.sleep(1)")
    assert fp_win == fp_posix

    empty_bl = tmp_path / "empty.json"
    empty_bl.write_text('{"schema_version": "1.0", "entries": []}\n', encoding="utf-8")
    assert load_baseline(empty_bl) == frozenset()

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")
    with pytest.raises(BaselineError):
        load_baseline(bad_utf8)

    bad_entry = tmp_path / "bad_entry.json"
    bad_entry.write_text('{"schema_version": "1.0", "entries": ["oops"]}\n', encoding="utf-8")
    with pytest.raises(BaselineError):
        load_baseline(bad_entry)

    bad_fp = tmp_path / "bad_fp.json"
    bad_fp.write_text(
        '{"schema_version": "1.0", "entries": [{"fingerprint": 123}]}\n', encoding="utf-8"
    )
    with pytest.raises(BaselineError):
        load_baseline(bad_fp)

    app = tmp_path / "dup.py"
    app.write_text(
        "import time\nasync def f() -> None:\n    time.sleep(0.1)\n    time.sleep(0.1)\n",
        encoding="utf-8",
    )
    rep = analyze_paths([tmp_path], config=AsyncVetConfig(use_cache=False), root=tmp_path)
    bl_out = tmp_path / "bl.json"
    count = write_baseline(bl_out, rep.diagnostics, root=tmp_path)
    assert count == 2
    first_bytes = bl_out.read_text(encoding="utf-8")
    write_baseline(bl_out, tuple(reversed(rep.diagnostics)), root=tmp_path)
    assert bl_out.read_text(encoding="utf-8") == first_bytes


def test_changed_since_renames_deletes_non_ascii_spaces_shallow_hint_and_multi_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    mod_a = repo / "mod_a.py"
    stale_py = repo / "to_delete.py"
    rename_src = repo / "old_svc.py"
    caller = repo / "caller.py"

    mod_a.write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    stale_py.write_text("def tmp() -> int:\n    return 2\n", encoding="utf-8")
    rename_src.write_text("def run() -> int:\n    return 3\n", encoding="utf-8")
    caller.write_text(
        "from mod_a import ok\n\nasync def entry() -> int:\n    return ok()\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@example.invalid"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Rename file, delete file, add non-ASCII filename with spaces
    subprocess.run(
        ["git", "mv", "old_svc.py", "new_svc.py"], cwd=repo, check=True, capture_output=True
    )
    subprocess.run(["git", "rm", "-f", "to_delete.py"], cwd=repo, check=True, capture_output=True)
    non_ascii = repo / "caf\u00e9 helper.py"
    non_ascii.write_text(
        "import time\nasync def slow_cafe() -> None:\n    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    (repo / "new_svc.py").write_text(
        "import time\nasync def slow_new() -> None:\n    time.sleep(0.2)\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(repo)
    capsys.readouterr()
    rc_bad = main(["check", ".", "--changed-since", "nonexistent_ref_xyz"])
    assert rc_bad == 2
    err_text = capsys.readouterr().err.lower()
    assert "fetch-depth" in err_text or "shallow" in err_text

    # Multi-target check scoped to HEAD changes must flag non-ASCII/space & renamed file accurately
    capsys.readouterr()
    rc_ok = main(
        [
            "check",
            str(non_ascii),
            str(repo / "new_svc.py"),
            "--changed-since",
            "HEAD",
            "--format",
            "json",
        ]
    )
    assert rc_ok == 1
    out = json.loads(capsys.readouterr().out)
    flagged = {d["location"]["file"] for d in out["diagnostics"]}
    assert flagged == {"caf\u00e9 helper.py", "new_svc.py"}


def test_racy_same_size_same_second_edit_still_invalidates_cache(tmp_path: Path) -> None:
    target = tmp_path / "svc.py"
    cache_dir = tmp_path / ".cache"
    cfg = AsyncVetConfig(cache_dir=str(cache_dir), use_cache=True)

    code_ok = "import time\nasync def run() -> None:\n    return   None\n"
    code_bad = "import time\nasync def run() -> None:\n    time.sleep(0)\n"
    assert len(code_ok.encode("utf-8")) == len(code_bad.encode("utf-8"))

    target.write_text(code_ok, encoding="utf-8")
    r1 = analyze_paths([tmp_path], config=cfg, root=tmp_path)
    assert r1.diagnostics == ()

    # Immediate same-size overwrite: 2s racy-mtime guard must fall back to SHA-256
    target.write_text(code_bad, encoding="utf-8")
    r2 = analyze_paths([tmp_path], config=cfg, root=tmp_path)
    assert [d.rule_id for d in r2.diagnostics] == ["AV001"]


@pytest.mark.parametrize("damage", ["nested", "wrong-imports", "wrong-reexports"])
@pytest.mark.parametrize("jobs", [1, 2])
def test_malformed_cache_recovers_without_partial_index(
    tmp_path: Path, damage: str, jobs: int
) -> None:
    src = tmp_path / "app.py"
    src.write_text("import time\nasync def run():\n    time.sleep(0.1)\n", encoding="utf-8")
    # Multiple modules exercise the parallel reader as well as serial cache access.
    for n in range(100):
        (tmp_path / f"helper_{n}.py").write_text(f"def helper_{n}():\n    return 1\n")
    cache_dir = tmp_path / ".cache"
    cfg = AsyncVetConfig(cache_dir=str(cache_dir), use_cache=True)
    cold = analyze_paths([tmp_path], config=cfg, root=tmp_path, jobs=jobs)
    assert [d.rule_id for d in cold.diagnostics] == ["AV001"]

    entry = cache_entry_path(cache_dir, "app.py")
    payload = json.loads(entry.read_text(encoding="utf-8"))
    if damage == "nested":
        entry.write_text("[" * 10000 + "0" + "]" * 10000, encoding="utf-8")
    else:
        field = "raw_imports" if damage == "wrong-imports" else "reexports"
        payload["module"][field] = []
        # A rejected payload must never leave its fabricated function in the index.
        payload["module"]["functions"][0]["qualname"] = "app.phantom"
        entry.write_text(json.dumps(payload), encoding="utf-8")

    recovered = analyze_paths([tmp_path], config=cfg, root=tmp_path, jobs=jobs)
    assert recovered.diagnostics == cold.diagnostics
    assert recovered._index is not None
    assert "app.phantom" not in recovered._index.functions
    assert "app.run" in recovered._index.functions
    assert recovered._index.cache_misses == 1
    assert recovered._index.cache_hits == 100
    repaired = json.loads(entry.read_text(encoding="utf-8"))
    assert repaired["module"]["raw_imports"] == {"time": "time"}
