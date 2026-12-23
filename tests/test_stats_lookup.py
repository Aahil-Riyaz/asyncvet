"""Regression coverage for project statistics lookup scaling."""

from __future__ import annotations

from collections.abc import ValuesView
from pathlib import Path

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import FunctionInfo, ProjectIndex
from asyncvet.stats import compute_project_stats


class _CountedFunctions(dict[str, FunctionInfo]):
    def __init__(self, values: dict[str, FunctionInfo]) -> None:
        super().__init__(values)
        self.scans = 0

    def values(self) -> ValuesView[FunctionInfo]:
        self.scans += 1
        return super().values()


def test_stats_do_not_rescan_all_functions_per_diagnostic(tmp_path: Path) -> None:
    for i in range(12):
        (tmp_path / f"module_{i}.py").write_text(
            "import time\n"
            "def helper():\n"
            "    time.sleep(0)\n"
            + "".join(f"async def route_{j}():\n    helper()\n" for j in range(8)),
            encoding="utf-8",
        )
    report = analyze_paths([tmp_path], root=tmp_path, config=AsyncVetConfig(use_cache=False))
    assert isinstance(report._index, ProjectIndex)
    funcs = _CountedFunctions(report._index.functions)
    report._index.functions = funcs

    stats = compute_project_stats(report, top_n=12)
    assert stats.total_diagnostics == 96
    assert len(stats.top_sync_helper_hotspots) == 12
    assert all(hotspot.count == 8 for hotspot in stats.top_sync_helper_hotspots)
    assert funcs.scans <= 2
