"""TDD tests for the async architecture scorecard & refactor-ROI engine."""

from __future__ import annotations

import json
from pathlib import Path

from asyncvet.audit import (
    AuditReport,
    ModuleRisk,
    RefactorRecommendation,
    build_audit_report,
    format_audit,
    format_audit_html,
    format_audit_json,
    format_audit_markdown,
    format_audit_text,
)
from asyncvet.cli import main
from asyncvet.config import AsyncVetConfig
from asyncvet.models import Severity
from asyncvet.plugins import CustomRuleSpec

_CLEAN = (
    "import asyncio\n\n"
    "async def fetch(url: str) -> str:\n"
    "    await asyncio.sleep(0)\n"
    "    return url\n\n"
    "async def handler(url: str) -> str:\n"
    "    return await fetch(url)\n"
)


def _multi_hop_project(root: Path) -> Path:
    (root / "app").mkdir(parents=True, exist_ok=True)
    (root / "app" / "db.py").write_text(
        "import requests\n\n"
        "def _transport(url: str) -> str:\n"
        "    return requests.get(url, timeout=5).text\n\n"
        "def fetch_account(url: str) -> str:\n"
        "    return _transport(url)\n",
        encoding="utf-8",
    )
    (root / "app" / "api.py").write_text(
        "import asyncio\n"
        "from app.db import fetch_account\n\n"
        "async def load_account(url: str) -> str:\n"
        "    return fetch_account(url)\n\n"
        "async def first_endpoint(url: str) -> str:\n"
        "    return await load_account(url)\n\n"
        "async def second_endpoint(url: str) -> str:\n"
        "    await asyncio.sleep(0)\n"
        "    return await load_account(url)\n",
        encoding="utf-8",
    )
    return root


def test_clean_codebase_scores_100_grade_a(tmp_path: Path) -> None:
    src = tmp_path / "clean.py"
    src.write_text(_CLEAN, encoding="utf-8")
    audit = build_audit_report([src], root=tmp_path, config=AsyncVetConfig())
    assert isinstance(audit, AuditReport)
    assert audit.score == 100
    assert audit.grade == "A"
    assert audit.total_diagnostics == 0
    assert audit.recommendations == ()


def test_audit_counts_actual_async_functions_with_sync_custom_diagnostics(tmp_path: Path) -> None:
    src = tmp_path / "mixed.py"
    src.write_text(
        "from internal_sdk import query\n"
        "def sync_one():\n    query()\n"
        "def sync_two():\n    query()\n"
        "async def async_one():\n    return None\n",
        encoding="utf-8",
    )
    rule = CustomRuleSpec(
        id="CORP001",
        name="query-rule",
        severity=Severity.WARNING,
        message="Review SDK call",
        calls=("internal_sdk.query",),
        async_only=False,
    )
    audit = build_audit_report([src], root=tmp_path, config=AsyncVetConfig(custom_rules=(rule,)))
    assert audit.functions_indexed == 3
    assert audit.total_diagnostics == 2
    assert audit.async_functions == 1
    assert audit.score == 40


def test_refactor_roi_ranks_exact_sync_helper(tmp_path: Path) -> None:
    _multi_hop_project(tmp_path)
    audit = build_audit_report([tmp_path / "app"], root=tmp_path, config=AsyncVetConfig())
    assert audit.recommendations
    top = audit.recommendations[0]
    assert isinstance(top, RefactorRecommendation)
    assert top.symbol in {"fetch_account", "_transport", "app.db.fetch_account"}
    assert "app/db.py" in top.location
    assert top.resolved_violations >= 1
    assert top.affected_entrypoints >= 1
    assert top.estimated_score_gain > 0
    assert "AV002" in top.rules

    recs = audit.recommendations
    assert [r.estimated_score_gain for r in recs] == sorted(
        (r.estimated_score_gain for r in recs), reverse=True
    )


def test_module_risk_ranking_is_deterministic(tmp_path: Path) -> None:
    _multi_hop_project(tmp_path)
    audit = build_audit_report([tmp_path / "app"], root=tmp_path, config=AsyncVetConfig())
    assert audit.module_risks
    assert all(isinstance(risk, ModuleRisk) for risk in audit.module_risks)
    assert any(risk.module.endswith("api.py") for risk in audit.module_risks)
    scores = [risk.risk_score for risk in audit.module_risks]
    assert scores == sorted(scores, reverse=True)


def test_min_score_gate_pass_and_fail(tmp_path: Path, capsys: object) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "clean.py").write_text(_CLEAN, encoding="utf-8")
    assert main(["audit", str(clean), "--min-score", "100"]) == 0
    capsys.readouterr()  # type: ignore[attr-defined]

    noisy = tmp_path / "noisy"
    noisy.mkdir()
    _multi_hop_project(noisy)
    assert main(["audit", str(noisy), "--min-score", "100"]) == 1
    assert "below --min-score" in capsys.readouterr().err  # type: ignore[attr-defined]


def test_audit_outputs_all_formats_and_output_file(tmp_path: Path) -> None:
    _multi_hop_project(tmp_path)
    audit = build_audit_report([tmp_path / "app"], root=tmp_path, config=AsyncVetConfig())

    payload = json.loads(format_audit_json(audit))
    assert payload["schema_version"] == "1.0"
    assert payload["grade"] in {"A", "B", "C", "D", "F"}
    assert isinstance(payload["recommendations"], list)

    text = format_audit_text(audit)
    assert "Async readiness" in text
    assert "Top refactor ROI" in text

    md = format_audit_markdown(audit)
    assert "| Sync helper / sink |" in md
    assert "Grade" in md

    html_doc = format_audit_html(audit)
    assert html_doc.startswith("<!DOCTYPE html>")
    assert "prefers-color-scheme: dark" in html_doc
    assert 'class="badge"' in html_doc

    for fmt in ("text", "json", "markdown", "html"):
        assert format_audit(audit, fmt) == {
            "text": format_audit_text,
            "json": format_audit_json,
            "markdown": format_audit_markdown,
            "html": format_audit_html,
        }[fmt](audit)

    out = tmp_path / "scorecard.json"
    assert main(["audit", str(tmp_path), "--format", "json", "--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["score"] == audit.score


def test_audit_html_escapes_xss_payload() -> None:
    payload = "<img src=x onerror=alert(1)>"
    audit = AuditReport(
        score=80,
        grade="B",
        files_scanned=1,
        functions_indexed=1,
        async_functions=1,
        total_diagnostics=1,
        errors=1,
        warnings=0,
        suppressions=0,
        recommendations=(
            RefactorRecommendation(
                symbol=payload,
                location=f"{payload}.py:3",
                resolved_violations=1,
                affected_entrypoints=1,
                rules=("AV001",),
                estimated_score_gain=6.0,
                example_entrypoint="handler",
            ),
        ),
        module_risks=(
            ModuleRisk(
                module=f"{payload}.py",
                diagnostics=1,
                errors=1,
                blocking_fan_in=1,
                deadlock_risk=0,
                risk_score=8.0,
            ),
        ),
        rule_counts={"AV001": 1},
    )
    html_doc = format_audit_html(audit)
    assert "<img src=x" not in html_doc
    assert "&lt;img src=x" in html_doc
