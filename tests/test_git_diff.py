"""Tests for git diff parsing, ref validation, and impact-aware diagnostic filtering."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig
from asyncvet.git_diff import (
    GitDiffError,
    filter_diagnostics_by_git_diff,
    filter_report_by_git_diff,
    get_git_changed_lines,
    parse_unified_diff,
    resolve_git_root,
    validate_git_ref,
)
from asyncvet.indexer import index_project
from asyncvet.models import (
    AnalysisReport,
    CallHop,
    Category,
    Diagnostic,
    Location,
    Severity,
)


def _git(repo: Path, *args: str) -> str:
    git_exe = shutil.which("git")
    assert git_exe is not None, "git executable is required for git_diff E2E tests"
    res = subprocess.run(
        [git_exe, *args],
        cwd=repo,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr}"
    return res.stdout


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "AsyncVet Test")
    return repo


def _make_diag(
    file: Path,
    line: int,
    *,
    end_line: int | None = None,
    rule_id: str = "AV001",
    call_chain: tuple[CallHop, ...] = (),
    enclosing_qualname: str = "mod.fn",
) -> Diagnostic:
    return Diagnostic(
        rule_id=rule_id,
        rule_name="test-rule",
        message="blocking call",
        severity=Severity.ERROR,
        category=Category.BLOCKING_IO,
        location=Location(file=file, line=line, col=4, end_line=end_line, end_col=12),
        symbol="time.sleep",
        call_chain=call_chain,
        enclosing_qualname=enclosing_qualname,
    )


@pytest.mark.parametrize(
    "ref",
    [
        "HEAD",
        "HEAD~1",
        "HEAD^",
        "HEAD^2",
        "origin/main",
        "v0.5.0",
        "main...feature/foo",
        "main..feature/foo",
        "abc1234",
        "refs/tags/v0.5.0",
        "HEAD@{1}",
    ],
)
def test_validate_git_ref_accepts_valid_refs(ref: str) -> None:
    assert validate_git_ref(ref) == ref


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "   ",
        "\t",
        "HEAD\x00--upload-pack=evil",
        "HEAD\n--flag",
        "HEAD\r",
        "\x1b[31mmain",
        "main branch",
        "--upload-pack=evil",
        "-c foo=bar",
        " --exec=evil",
        "-",
        "--",
        "..",
        "../main",
        "foo/../bar",
        "foo/..",
        "....",
        "a..b..c",
        "foo\\bar",
        "/main",
        "main/",
        "a//b",
        ".hidden",
        "foo/.bar",
        "foo:bar",
        "foo*",
        "foo;rm -rf /",
        "main.lock",
    ],
)
def test_validate_git_ref_rejects_unsafe_or_invalid_refs(bad_ref: str) -> None:
    with pytest.raises(GitDiffError):
        validate_git_ref(bad_ref)


def test_parse_unified_diff_handles_hunks_deletions_renames_and_windows_paths() -> None:
    diff_text = "\n".join(
        [
            "diff --git a/src/app.py b/src/app.py",
            "index 1111111..2222222 100644",
            "--- a/src/app.py",
            "+++ b/src/app.py",
            "@@ -5 +5 @@ def a():",
            "-    old = 1",
            "+    new = 1",
            "@@ -10,3 +10,0 @@ def removed():",
            "-    x = 1",
            "-    y = 2",
            "-    z = 3",
            "@@ -20,0 +18,2 @@ def b():",
            "+    added_one = True",
            "+    added_two = True",
            "diff --git a/deleted_mod.py b/deleted_mod.py",
            "deleted file mode 100644",
            "--- a/deleted_mod.py",
            "+++ /dev/null",
            "@@ -1,2 +0,0 @@",
            "-line1",
            "-line2",
            "diff --git a/old_name.py b/pkg/renamed_with_edit.py",
            "similarity index 80%",
            "rename from old_name.py",
            "rename to pkg/renamed_with_edit.py",
            "--- a/old_name.py",
            "+++ b/pkg/renamed_with_edit.py",
            "@@ -3 +3 @@",
            "-pass",
            "+return 42",
            "diff --git a/pure_old.py b/src\\pure_new.py",
            "similarity index 100%",
            "rename from pure_old.py",
            "rename to src\\pure_new.py",
            "diff --git a/win.py b/win.py",
            "--- a\\win.py",
            "+++ b\\pkg\\win_mod.py",
            "@@ -1 +1 @@",
            "-+++ fake header",
            "++++ fake added header",
        ]
    )

    parsed = parse_unified_diff(diff_text)

    assert parsed == {
        "src/app.py": {5, 18, 19},
        "pkg/renamed_with_edit.py": {3},
        "src/pure_new.py": set(),
        "pkg/win_mod.py": {1},
    }
    assert "/dev/null" not in parsed
    assert "deleted_mod.py" not in parsed


def test_parse_unified_diff_pure_deletion_hunk_records_empty_set() -> None:
    diff_text = "\n".join(
        [
            "diff --git a/mod.py b/mod.py",
            "--- a/mod.py",
            "+++ b/mod.py",
            "@@ -4,2 +3,0 @@",
            "-dead_1()",
            "-dead_2()",
        ]
    )
    parsed = parse_unified_diff(diff_text)
    assert parsed == {"mod.py": set()}


def test_filter_scopes_files_lines_and_impact_without_index(tmp_path: Path) -> None:
    routes = tmp_path / "app" / "routes.py"
    helpers = tmp_path / "app" / "helpers.py"
    other = tmp_path / "app" / "other.py"

    d_helper_in_hunk = _make_diag(helpers, 12)
    d_helper_outside_hunk = _make_diag(helpers, 30)
    d_other = _make_diag(other, 5)

    chain_into_modified = (
        CallHop(
            symbol="app.routes.endpoint",
            kind="async",
            location=Location(file=routes, line=8, col=4),
            expression="sync_helper()",
        ),
        CallHop(
            symbol="time.sleep",
            kind="blocking",
            location=Location(file=helpers, line=12, col=4),
            expression="time.sleep(1)",
        ),
    )
    d_routes_transitive = _make_diag(
        routes,
        8,
        end_line=10,
        rule_id="AV002",
        call_chain=chain_into_modified,
    )

    report = AnalysisReport(
        diagnostics=(d_helper_in_hunk, d_helper_outside_hunk, d_other, d_routes_transitive),
        root=tmp_path,
    )
    changed = {"app\\helpers.py": {12}}

    assert filter_diagnostics_by_git_diff(report, changed, scope="files") == (
        d_helper_in_hunk,
        d_helper_outside_hunk,
    )
    assert filter_diagnostics_by_git_diff(report, changed, scope="lines") == (d_helper_in_hunk,)
    assert filter_diagnostics_by_git_diff(report, changed, scope="impact") == (
        d_helper_in_hunk,
        d_routes_transitive,
    )

    # Multi-line span overlap in lines scope
    assert filter_diagnostics_by_git_diff(report, {"app/routes.py": {9}}, scope="lines") == (
        d_routes_transitive,
    )


def test_filter_impact_maps_modified_function_body_to_call_chain(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    helpers_py = pkg / "helpers.py"
    routes_py = pkg / "routes.py"

    helpers_py.write_text(
        "\n".join(
            [
                "import time",
                "",
                "def sync_helper() -> None:",
                "    # line 4: body edited here",
                "    x = 1",
                "    time.sleep(0.1)",
                "",
                "def sibling_helper() -> None:",
                "    time.sleep(0.1)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    routes_py.write_text(
        "\n".join(
            [
                "from pkg.helpers import sibling_helper, sync_helper",
                "",
                "async def hit_endpoint() -> None:",
                "    sync_helper()",
                "",
                "async def untouched_endpoint() -> None:",
                "    sibling_helper()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = analyze_paths([tmp_path], root=tmp_path)
    # Only line 4 inside sync_helper() changed; time.sleep is at line 6.
    changed = {"pkg/helpers.py": {4}}

    impacted = filter_report_by_git_diff(report, changed, scope="impact")
    impacted_funcs = {d.enclosing_qualname for d in impacted.diagnostics}

    assert "pkg.routes.hit_endpoint" in impacted_funcs
    assert "pkg.routes.untouched_endpoint" not in impacted_funcs

    # Also verify passing explicit index when report._index is None works identically.
    idx = index_project([helpers_py, routes_py], tmp_path, AsyncVetConfig())
    report_no_idx = AnalysisReport(diagnostics=report.diagnostics, root=tmp_path, _index=None)
    impacted_explicit = filter_diagnostics_by_git_diff(
        report_no_idx,
        changed,
        scope="impact",
        index=idx,
    )
    assert {d.enclosing_qualname for d in impacted_explicit} == impacted_funcs


def test_filter_impact_keeps_whole_file_when_changed_lines_set_is_empty(tmp_path: Path) -> None:
    mod_py = tmp_path / "mod.py"
    diag = _make_diag(mod_py, 15)
    report = AnalysisReport(diagnostics=(diag,), root=tmp_path)

    assert filter_diagnostics_by_git_diff(report, {"mod.py": set()}, scope="impact") == (diag,)
    assert filter_diagnostics_by_git_diff(report, {"mod.py": set()}, scope="lines") == ()


def test_filter_invalid_scope_raises_value_error(tmp_path: Path) -> None:
    report = AnalysisReport(diagnostics=(), root=tmp_path)
    with pytest.raises(ValueError, match="Unsupported diff scope"):
        filter_diagnostics_by_git_diff(report, {"a.py": {1}}, scope="bogus")  # type: ignore[arg-type]


def test_resolve_git_root_and_error_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    with pytest.raises(GitDiffError, match="Not inside a git repository"):
        resolve_git_root(non_repo)

    with pytest.raises(GitDiffError, match="does not exist"):
        resolve_git_root(tmp_path / "missing")

    repo = _init_repo(tmp_path)
    sub = repo / "sub" / "nested"
    sub.mkdir(parents=True)
    nested_file = sub / "f.py"
    nested_file.write_text("x = 1\n", encoding="utf-8")

    assert resolve_git_root(repo) == repo.resolve()
    assert resolve_git_root(sub) == repo.resolve()
    assert resolve_git_root(nested_file) == repo.resolve()

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(GitDiffError, match="git executable was not found"):
        resolve_git_root(repo)


def test_git_e2e_staged_and_since_head_tilde_1_impact(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    pkg = repo / "app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    helpers_py = pkg / "helpers.py"
    routes_py = pkg / "routes.py"

    # Commit 1: baseline without blocking call
    helpers_py.write_text(
        "\n".join(
            [
                "import time",
                "",
                "def sync_helper() -> int:",
                "    return 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    routes_py.write_text(
        "\n".join(
            [
                "from app.helpers import sync_helper",
                "",
                "async def endpoint() -> int:",
                "    return sync_helper()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")

    # Commit 2: edit sync_helper to call time.sleep(0.1); leave routes.py untouched
    helpers_py.write_text(
        "\n".join(
            [
                "import time",
                "",
                "def sync_helper() -> int:",
                "    time.sleep(0.1)",
                "    return 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _git(repo, "add", "app/helpers.py")
    _git(repo, "commit", "-m", "add blocking sleep in helper")

    # Add an uncommitted edit in another helper file
    extra_py = pkg / "extra.py"
    extra_py.write_text("def extra() -> None:\n    pass\n", encoding="utf-8")
    _git(repo, "add", "app/extra.py")

    # Test --staged: only staged extra.py shows up
    staged_lines = get_git_changed_lines(repo, staged=True)
    assert staged_lines == {"app/extra.py": {1, 2}}

    # Test --since HEAD~1: includes committed edit in helpers.py AND staged edit in extra.py
    since_lines = get_git_changed_lines(repo, since="HEAD~1")
    assert since_lines == {
        "app/helpers.py": {4},
        "app/extra.py": {1, 2},
    }

    # Test --staged + --since HEAD~1: compares index against HEAD~1
    staged_since_lines = get_git_changed_lines(repo, since="HEAD~1", staged=True)
    assert staged_since_lines == {
        "app/helpers.py": {4},
        "app/extra.py": {1, 2},
    }

    # E2E impact filtering: untouched routes.py AV002 is flagged under scope="impact"
    report = analyze_paths([repo], root=repo)
    impact_diags = filter_diagnostics_by_git_diff(report, since_lines, scope="impact")
    file_diags = filter_diagnostics_by_git_diff(report, since_lines, scope="files")
    line_diags = filter_diagnostics_by_git_diff(report, since_lines, scope="lines")

    assert any(
        d.rule_id == "AV002" and d.location.as_posix_rel(repo) == "app/routes.py"
        for d in impact_diags
    )
    assert all(d.location.as_posix_rel(repo) != "app/routes.py" for d in file_diags)
    assert all(d.location.as_posix_rel(repo) != "app/routes.py" for d in line_diags)

    # Invalid ref raises GitDiffError with actionable context
    with pytest.raises(GitDiffError, match="git diff failed"):
        get_git_changed_lines(repo, since="nonexistent_ref_xyz")


def test_parse_unified_diff_decodes_git_c_quoted_paths() -> None:
    diff = (
        'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n'
        '--- "a/caf\\303\\251.py"\n'
        '+++ "b/caf\\303\\251.py"\n'
        "@@ -1 +1 @@\n-old\n+new\n"
        'diff --git "a/has\\tspace.py" "b/has\\tspace.py"\n'
        '--- "a/has\\tspace.py"\n'
        '+++ "b/has\\tspace.py"\n'
        "@@ -2 +2 @@\n-old\n+new\n"
    )
    assert parse_unified_diff(diff) == {"café.py": {1}, "has\tspace.py": {2}}


def test_git_changed_lines_preserves_unicode_line_separator_in_filename(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    name = "before\u2028after.py"
    path = repo / name
    path.write_text("import time\n\nasync def work():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    path.write_text("import time\n\nasync def work():\n    time.sleep(1)\n", encoding="utf-8")
    _git(repo, "add", ".")
    lines = get_git_changed_lines(repo, staged=True)
    assert lines == {name: {4}}
    report = analyze_paths([repo], root=repo)
    selected = filter_diagnostics_by_git_diff(report, lines, scope="lines")
    assert [(d.rule_id, d.location.line) for d in selected] == [("AV001", 4)]
