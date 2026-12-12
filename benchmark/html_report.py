"""benchmark/html_report.py — self-contained static HTML leaderboard generator."""
from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from html import escape
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

from benchmark.console import make_console
from benchmark.evaluation import (
    annotate_pass,
    is_leaderboard_task,
    leaderboard_results,
    result_passed,
    task_pass_threshold,
)
from benchmark.metrics import (
    avg_reasoning_tokens,
    composite_score,
    coverage_counts,
    e3_composite,
    sum_or_none,
)
from benchmark.utils import _avg

console = make_console()

_DIFFICULTY_ORDER = ["easy", "medium", "hard", "expert"]


def _esc(value: object) -> str:
    return escape(str(value), quote=True)


def _package_version() -> str:
    try:
        return pkg_version("llm-benchmark")
    except PackageNotFoundError:
        return "dev"


def _is_high_contamination(result: dict) -> bool:
    task = result.get("task", result)
    return str(task.get("contamination_risk", "") or "").strip().lower() == "high"


def _has_contamination_metadata(all_results: dict[str, list[dict]]) -> bool:
    for rs in all_results.values():
        for r in rs:
            task = r.get("task", r)
            if task.get("contamination_risk") or not is_leaderboard_task(task):
                return True
    return False


def _percentile(sorted_values: list[float], pct: float) -> float:
    idx = int(len(sorted_values) * pct)
    return sorted_values[min(idx, len(sorted_values) - 1)]


def _score_class(ratio: float | None) -> str:
    if ratio is None:
        return "score-na"
    if ratio >= 0.8:
        return "score-high"
    if ratio >= 0.5:
        return "score-mid"
    return "score-low"


def _fmt_pct(ratio: float | None, decimals: int = 1) -> str:
    if ratio is None:
        return "—"
    return f"{ratio * 100:.{decimals}f}%"


def _fmt_num(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_int(val: float | int | None) -> str:
    if val is None:
        return "—"
    return f"{int(round(val)):,}"


def _fmt_cost(val: float | None) -> str:
    if val is None:
        return "—"
    return f"${val:.4f}"


def _sort_attr(val: float | int | None) -> str:
    if val is None:
        return ' data-sort=""'
    return f' data-sort="{float(val):.6f}"'


def _hydrate_record(record: dict, model_hint: str | None = None) -> tuple[str, dict]:
    """Convert a persisted flat record or in-memory result dict to report shape."""
    if not isinstance(record, dict):
        raise ValueError("Expected each result record to be a JSON object.")

    model = str(record.get("model_id") or record.get("model") or model_hint or "unknown")
    if isinstance(record.get("task"), dict):
        task = dict(record["task"])
        task.setdefault("id", str(record.get("task_id", "unknown")))
        task.setdefault("category", str(record.get("category", "misc")))
        result = dict(record)
        result["task"] = task
        result.setdefault("model_id", model)
        result["score"] = float(result.get("score", 0.0) or 0.0)
        if result.get("passed") is None:
            annotate_pass(result)
        return model, result

    task_id = record.get("task_id")
    if not task_id:
        raise ValueError("Result record is missing 'task_id'.")

    task: dict = {
        "id": str(task_id),
        "category": str(record.get("category") or "misc"),
    }
    for key in (
        "benchmark_tier",
        "contamination_risk",
        "difficulty",
        "execution_surface",
        "source_signal",
        "human_minutes_estimate",
        "criticisms_addressed",
        "prompt",
    ):
        if record.get(key) is not None:
            task[key] = record[key]
    if record.get("task_version") is not None:
        task["_version"] = record["task_version"]
    if record.get("scoring_type"):
        task["scoring"] = {"type": record["scoring_type"]}

    result = {
        "task_id": task["id"],
        "task": task,
        "model_id": model,
        "backend": record.get("backend"),
        "response": record.get("response", record.get("response_preview", "")),
        "reasoning_preview": record.get("reasoning_preview"),
        "error": record.get("error"),
        "score": float(record.get("score", 0.0) or 0.0),
        "score_std": record.get("score_std"),
        "pass_threshold": record.get("pass_threshold", task_pass_threshold(task)),
        "passed": record.get("passed"),
        "score_detail": record.get("score_detail", ""),
        "tps": record.get("tps"),
        "ttft_ms": record.get("ttft_ms"),
        "total_ms": record.get("total_ms"),
        "prompt_tokens": record.get("prompt_tokens"),
        "completion_tokens": record.get("completion_tokens"),
        "reasoning_tokens": record.get("reasoning_tokens"),
        "total_tokens": record.get("total_tokens"),
        "api_cost": record.get("api_cost"),
        "sample_count": record.get("sample_count"),
        "agent_loop_progress_score": record.get("agent_loop_progress_score"),
        "agent_loop_progress_passed": record.get("agent_loop_progress_passed"),
        "agent_loop_progress_total": record.get("agent_loop_progress_total"),
        "agent_loop_termination": record.get("agent_loop_termination"),
        "peak_vram_mb": record.get("peak_vram_mb"),
        "avg_gpu_util": record.get("avg_gpu_util"),
    }
    if result["passed"] is None:
        annotate_pass(result)
    return model, result


def load_results_for_report(paths: str | Path | Sequence[str | Path]) -> dict[str, list[dict]]:
    """Load one or more saved JSON/JSONL result files into `{model: [results]}`."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]

    if not path_list:
        raise ValueError("At least one result file path is required.")

    by_model_task: dict[str, dict[str, dict]] = {}
    model_order: list[str] = []

    def _add(model: str, result: dict) -> None:
        if model not in by_model_task:
            by_model_task[model] = {}
            model_order.append(model)
        task_id = result["task"]["id"]
        by_model_task[model][task_id] = result

    for path in path_list:
        if not path.exists():
            raise FileNotFoundError(f"Result file not found: {path}")
        if path.is_dir():
            raise ValueError(f"Expected a result file, got directory: {path}")

        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        raw = json.loads(text)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL at {path}:{lineno}: {exc}") from exc
                    model, result = _hydrate_record(raw)
                    _add(model, result)
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

        if isinstance(data, dict):
            if "task_id" in data or isinstance(data.get("task"), dict):
                model, result = _hydrate_record(data)
                _add(model, result)
            elif (
                "results" in data
                and isinstance(data["results"], list)
                and all(isinstance(item, dict) for item in data["results"])
                and not any(
                    isinstance(v, list) and bool(v) and all(isinstance(item, dict) for item in v)
                    for k, v in data.items()
                    if k != "results"
                )
            ):
                for raw in data["results"]:
                    model, result = _hydrate_record(raw)
                    _add(model, result)
            else:
                found_model_list = False
                for model_key, model_records in data.items():
                    if not isinstance(model_records, list):
                        continue
                    found_model_list = True
                    if model_key not in by_model_task:
                        by_model_task[model_key] = {}
                        model_order.append(model_key)
                    for raw in model_records:
                        _, result = _hydrate_record(raw, model_hint=str(model_key))
                        _add(str(model_key), result)
                if data and not found_model_list:
                    raise ValueError(f"Unsupported result JSON structure in {path}.")
        elif isinstance(data, list):
            for raw in data:
                model, result = _hydrate_record(raw)
                _add(model, result)
        else:
            raise ValueError(f"Unsupported result JSON structure in {path}.")

    return {model: list(by_model_task[model].values()) for model in model_order}


def _summarize_model(
    model: str,
    results: list[dict],
    expected_tasks: list[dict] | None = None,
) -> dict:
    total = len(results)
    passed = sum(1 for r in results if result_passed(r))
    pass_rate = (passed / total) if total else None
    overall_score = _avg([float(r.get("score", 0.0) or 0.0) for r in results]) if total else None
    completed, expected = coverage_counts(results, expected_tasks)
    is_incomplete = expected_tasks is not None and completed < expected

    core_rs = leaderboard_results(results)
    core_score = _avg([float(r.get("score", 0.0) or 0.0) for r in core_rs]) if core_rs else None
    core_passed = sum(1 for r in core_rs if result_passed(r))

    high_contam_rs = [r for r in results if _is_high_contamination(r)]
    non_contam_rs = [r for r in results if not _is_high_contamination(r)]
    high_contam_score = (
        _avg([float(r.get("score", 0.0) or 0.0) for r in high_contam_rs]) if high_contam_rs else None
    )
    contamination_adjusted_score = (
        _avg([float(r.get("score", 0.0) or 0.0) for r in non_contam_rs]) if non_contam_rs else None
    )

    composite = composite_score(results, core_only=True, expected_tasks=expected_tasks)
    e3_comp = e3_composite(results)

    latencies = sorted(float(r["total_ms"]) for r in results if r.get("total_ms") is not None)
    median_ms = statistics.median(latencies) if latencies else None
    p95_ms = _percentile(latencies, 0.95) if latencies else None

    total_token_vals: list[float] = []
    for r in results:
        if r.get("total_tokens") is not None:
            total_token_vals.append(float(r["total_tokens"]))
        elif r.get("prompt_tokens") is not None or r.get("completion_tokens") is not None:
            total_token_vals.append(float(r.get("prompt_tokens") or 0) + float(r.get("completion_tokens") or 0))

    backends = [
        str(r["backend"])
        for r in results
        if r.get("backend") and str(r["backend"]).strip() not in ("", "?")
    ]
    backend = backends[0] if backends else None

    vram_vals = [float(r["peak_vram_mb"]) for r in results if r.get("peak_vram_mb") is not None and r["peak_vram_mb"] > 0]

    return {
        "model": model,
        "backend": backend,
        "total_tasks": total,
        "passed_tasks": passed,
        "pass_rate": pass_rate,
        "overall_score": overall_score,
        "completed_tasks": completed,
        "expected_tasks": expected,
        "is_incomplete": is_incomplete,
        "core_count": len(core_rs),
        "core_passed": core_passed,
        "core_score": core_score,
        "high_contam_count": len(high_contam_rs),
        "high_contam_score": high_contam_score,
        "non_contam_count": len(non_contam_rs),
        "contamination_adjusted_score": contamination_adjusted_score,
        "composite_score": composite,
        "e3_composite": e3_comp,
        "avg_tps": _avg([r.get("tps") for r in results]),
        "avg_ttft_ms": _avg([r.get("ttft_ms") for r in results]),
        "avg_total_ms": _avg([r.get("total_ms") for r in results]),
        "median_total_ms": median_ms,
        "p95_total_ms": p95_ms,
        "avg_prompt_tokens": _avg([r.get("prompt_tokens") for r in results]),
        "avg_completion_tokens": _avg([r.get("completion_tokens") for r in results]),
        "avg_reasoning_tokens": avg_reasoning_tokens(results),
        "total_tokens": sum(total_token_vals) if total_token_vals else None,
        "total_api_cost": sum_or_none([r.get("api_cost") for r in results]),
        "peak_vram_mb": max(vram_vals) if vram_vals else None,
        "avg_gpu_util": _avg([r.get("avg_gpu_util") for r in results if r.get("avg_gpu_util") is not None]),
    }


def rank_models(
    all_results: dict[str, list[dict]],
    expected_tasks: list[dict] | None = None,
) -> list[dict]:
    """Summarize and rank models best-first with deterministic tie-breaking."""
    summaries = [
        _summarize_model(model, results or [], expected_tasks=expected_tasks)
        for model, results in all_results.items()
    ]

    def _rank_key(s: dict) -> tuple:
        comp = s["composite_score"]
        core = s["core_score"]
        overall = s["overall_score"]
        pass_rate = s["pass_rate"]
        tps = s["avg_tps"]
        total_ms = s["avg_total_ms"]
        return (
            0 if comp is not None else 1,
            -(comp if comp is not None else -1.0),
            -(core if core is not None else -1.0),
            -(overall if overall is not None else -1.0),
            -(pass_rate if pass_rate is not None else -1.0),
            -(tps if tps is not None else -1.0),
            total_ms if total_ms is not None else float("inf"),
            s["model"].lower(),
            s["model"],
        )

    ranked = sorted(summaries, key=_rank_key)
    for idx, entry in enumerate(ranked, start=1):
        entry["rank"] = idx
    return ranked


_CSS = """
:root {
  --bg: #0d1117; --surface: #161b22; --surface-2: #21262d; --border: #30363d;
  --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff; --accent-soft: rgba(88, 166, 255, .14);
  --pass: #3fb950; --pass-bg: rgba(63, 185, 80, .14); --warn: #d29922; --warn-bg: rgba(210, 153, 34, .16);
  --fail: #f85149; --fail-bg: rgba(248, 81, 73, .14); --gold: #f2cc60; --silver: #c9d1d9; --bronze: #d29922;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 20px 56px; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.5; -webkit-font-smoothing: antialiased; }
.container { max-width: 1400px; margin: 0 auto; }
.header { border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; }
.header-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; }
h1 { margin: 0; font-size: 1.85rem; letter-spacing: -.02em; }
.timestamp { font-size: .88rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.meta-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.pill { display: inline-flex; align-items: center; gap: 6px; background: var(--surface); border: 1px solid var(--border); border-radius: 999px; padding: 3px 11px; font-size: .8rem; color: var(--muted); }
.pill strong { color: var(--text); font-weight: 600; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 24px; }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.kpi-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.kpi-value { font-size: 1.35rem; font-weight: 700; margin-top: 4px; word-break: break-word; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: .82rem; color: var(--muted); margin-top: 2px; }
.banner { border-radius: 8px; padding: 12px 16px; margin-bottom: 20px; font-size: .9rem; border: 1px solid var(--border); }
.banner-warn { background: var(--warn-bg); border-color: rgba(210, 153, 34, .45); color: var(--gold); }
.banner-empty { background: var(--surface); color: var(--muted); text-align: center; padding: 36px 20px; }
section { margin-bottom: 32px; }
h2 { margin: 0 0 12px; font-size: 1.2rem; display: flex; align-items: center; gap: 10px; }
.section-note { margin: -6px 0 12px; font-size: .85rem; color: var(--muted); }
.table-wrap { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow-x: auto; }
table.data-table { width: 100%; border-collapse: collapse; font-size: .88rem; font-variant-numeric: tabular-nums; }
table.data-table th, table.data-table td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
table.data-table th { background: var(--surface-2); color: var(--muted); font-weight: 600; font-size: .78rem; text-transform: uppercase; letter-spacing: .03em; }
table.data-table tbody tr:last-child td { border-bottom: none; }
table.data-table tbody tr:hover { background: rgba(88, 166, 255, .05); }
table.data-table th.num, table.data-table td.num { text-align: right; }
th.sortable-col { padding: 0; }
th.sortable-col button { all: unset; box-sizing: border-box; width: 100%; padding: 10px 12px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; color: inherit; font: inherit; text-transform: inherit; letter-spacing: inherit; }
th.sortable-col.num button { justify-content: flex-end; }
th.sortable-col button:hover, th.sortable-col button:focus-visible { color: var(--text); background: rgba(88, 166, 255, .08); outline: none; }
.sort-ind { font-size: .7rem; opacity: .65; }
.rank-badge { display: inline-block; min-width: 28px; text-align: center; padding: 2px 7px; border-radius: 999px; font-weight: 700; font-size: .8rem; background: var(--surface-2); color: var(--muted); }
.rank-1 { background: rgba(242, 204, 96, .18); color: var(--gold); }
.rank-2 { background: rgba(201, 209, 217, .16); color: var(--silver); }
.rank-3 { background: rgba(210, 153, 34, .16); color: var(--bronze); }
.model-cell { font-weight: 600; white-space: normal; min-width: 180px; }
.backend-tag { display: inline-block; margin-left: 6px; padding: 1px 6px; border-radius: 4px; font-size: .72rem; font-weight: 500; background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }
.bar-cell { display: inline-flex; align-items: center; gap: 8px; justify-content: flex-end; }
.bar-track { width: 64px; height: 7px; border-radius: 999px; background: var(--surface-2); overflow: hidden; display: inline-block; vertical-align: middle; }
.bar-fill { height: 100%; border-radius: 999px; background: var(--accent); }
.bar-fill.score-high { background: var(--pass); }
.bar-fill.score-mid { background: var(--warn); }
.bar-fill.score-low { background: var(--fail); }
.score-high { color: var(--pass); font-weight: 600; }
.score-mid { color: var(--warn); font-weight: 600; }
.score-low { color: var(--fail); font-weight: 600; }
.score-na { color: var(--muted); }
.sub-val { color: var(--muted); font-size: .78rem; font-weight: 400; margin-left: 4px; }
.badge-warn { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: .76rem; background: var(--warn-bg); color: var(--gold); }
.row-summary td { background: rgba(33, 38, 45, .55); font-weight: 600; }
.row-composite td { background: var(--accent-soft); font-weight: 700; }
details.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 12px; overflow: hidden; }
details.panel > summary { padding: 11px 16px; cursor: pointer; background: var(--surface-2); font-weight: 600; font-size: .92rem; list-style: none; display: flex; justify-content: space-between; align-items: center; }
details.panel > summary::-webkit-details-marker { display: none; }
details.panel > summary::after { content: "▸"; color: var(--muted); transition: transform .15s ease; }
details.panel[open] > summary::after { transform: rotate(90deg); }
.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.filter-btn { background: var(--surface); color: var(--muted); border: 1px solid var(--border); border-radius: 999px; padding: 4px 12px; font-size: .8rem; cursor: pointer; }
.filter-btn.active, .filter-btn:hover { background: var(--accent-soft); border-color: var(--accent); color: var(--text); }
.task-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 16px; overflow: hidden; }
.task-card[hidden] { display: none; }
.task-header { background: var(--surface-2); padding: 12px 16px; border-bottom: 1px solid var(--border); }
.task-title { margin: 0; font-size: 1rem; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: .74rem; font-weight: 600; }
.tag-cat { background: #1f6feb; color: #fff; }
.tag-diff { background: var(--surface); border: 1px solid var(--border); color: var(--muted); }
.tag-contam { background: var(--warn-bg); color: var(--gold); }
.prompt { background: var(--bg); padding: 10px 12px; border-radius: 6px; border: 1px solid var(--border); white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .84rem; margin-top: 10px; color: var(--muted); max-height: 220px; overflow-y: auto; }
.task-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; padding: 14px 16px; }
.model-col { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; min-width: 0; }
.model-col-head { margin: 0 0 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border); font-size: .94rem; color: var(--accent); word-break: break-word; }
.metrics { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; font-size: .78rem; }
.metric { background: var(--surface-2); padding: 3px 7px; border-radius: 4px; color: var(--muted); }
.metric.score-pass { background: var(--pass-bg); color: var(--pass); font-weight: 600; }
.metric.score-fail { background: var(--fail-bg); color: var(--fail); font-weight: 600; }
.reasoning, .error-box { padding: 8px 10px; margin-bottom: 10px; font-size: .82rem; white-space: pre-wrap; word-break: break-word; }
.reasoning { background: var(--surface); border-left: 3px solid var(--muted); color: var(--muted); }
.error-box { background: var(--fail-bg); border-left: 3px solid var(--fail); color: var(--fail); }
.response { white-space: pre-wrap; word-break: break-word; font-size: .86rem; line-height: 1.48; max-height: 360px; overflow-y: auto; }
footer { margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--border); font-size: .8rem; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; }
@media (max-width: 768px) {
  body { padding: 14px 12px 36px; }
  h1 { font-size: 1.45rem; }
  .task-grid { grid-template-columns: 1fr; }
}
@media print {
  body { padding: 8px; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .filter-bar { display: none; }
  .task-card, .kpi-card, .table-wrap { break-inside: avoid; }
  .prompt, .response { max-height: none; overflow: visible; }
}
"""

# Static vanilla JS only — never interpolates user/model strings into script text.
_JS = """
(function () {
  var table = document.getElementById("leaderboard-table");
  if (table) {
    var headers = table.querySelectorAll("th.sortable-col");
    headers.forEach(function (th, colIdx) {
      var btn = th.querySelector("button");
      if (!btn) return;
      btn.addEventListener("click", function () {
        var tbody = table.tBodies[0];
        if (!tbody) return;
        var sortType = th.getAttribute("data-sort-type") || "text";
        var current = th.getAttribute("aria-sort");
        var asc = current === "descending";
        headers.forEach(function (other) {
          other.setAttribute("aria-sort", "none");
          var ind = other.querySelector(".sort-ind");
          if (ind) ind.textContent = "⇅";
        });
        th.setAttribute("aria-sort", asc ? "ascending" : "descending");
        var activeInd = th.querySelector(".sort-ind");
        if (activeInd) activeInd.textContent = asc ? "▲" : "▼";

        var rows = Array.prototype.slice.call(tbody.rows);
        rows.sort(function (a, b) {
          var cellA = a.cells[colIdx];
          var cellB = b.cells[colIdx];
          if (sortType === "num") {
            var rawA = cellA ? cellA.getAttribute("data-sort") : "";
            var rawB = cellB ? cellB.getAttribute("data-sort") : "";
            var hasA = rawA !== null && rawA !== "";
            var hasB = rawB !== null && rawB !== "";
            if (!hasA && !hasB) return 0;
            if (!hasA) return 1;
            if (!hasB) return -1;
            var numA = parseFloat(rawA);
            var numB = parseFloat(rawB);
            return asc ? numA - numB : numB - numA;
          }
          var txtA = (cellA ? cellA.textContent : "").trim().toLowerCase();
          var txtB = (cellB ? cellB.textContent : "").trim().toLowerCase();
          if (txtA < txtB) return asc ? -1 : 1;
          if (txtA > txtB) return asc ? 1 : -1;
          return 0;
        });
        rows.forEach(function (row) { tbody.appendChild(row); });
      });
    });
  }

  var filterBtns = document.querySelectorAll(".filter-btn[data-filter-cat]");
  var cards = document.querySelectorAll(".task-card[data-category]");
  filterBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = btn.getAttribute("data-filter-cat");
      filterBtns.forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      cards.forEach(function (card) {
        if (target === "__all__" || card.getAttribute("data-category") === target) {
          card.removeAttribute("hidden");
        } else {
          card.setAttribute("hidden", "");
        }
      });
    });
  });
})();
"""


def _render_score_bar_cell(ratio: float | None, extra_text: str = "") -> str:
    if ratio is None:
        return '<td class="num score-na" data-sort="">—</td>'
    pct = max(0.0, min(100.0, ratio * 100.0))
    cls = _score_class(ratio)
    extra = f'<span class="sub-val">{_esc(extra_text)}</span>' if extra_text else ""
    return (
        f'<td class="num"{_sort_attr(ratio)}>'
        f'<span class="bar-cell">'
        f'<span class="bar-track" aria-hidden="true"><span class="bar-fill {cls}" style="width:{pct:.1f}%"></span></span>'
        f'<span class="{cls}">{pct:.1f}%</span>{extra}'
        f"</span></td>"
    )


def _render_leaderboard_section(
    ranked: list[dict],
    *,
    show_contam: bool,
    show_cost: bool,
    show_thinking: bool,
) -> list[str]:
    out = [
        "<section id='leaderboard'>",
        "<h2>Model Leaderboard</h2>",
        "<p class='section-note'>Click any column header to sort. Default ranking prioritizes complete Composite ★ score, then Leaderboard Core, Overall score, and throughput.</p>",
        "<div class='table-wrap'>",
        "<table id='leaderboard-table' class='data-table'>",
        "<thead><tr>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='ascending'><button type='button'>Rank <span class='sort-ind'>▲</span></button></th>",
        "<th class='sortable-col' data-sort-type='text' aria-sort='none'><button type='button'>Model <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Composite ★ <span class='sort-ind'>⇅</span></button></th>",
    ]
    if show_contam:
        out.append(
            "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Contam.-Adj. Core <span class='sort-ind'>⇅</span></button></th>"
        )
    out.extend([
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Overall <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Coverage <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Avg TPS <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Avg TTFT <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Avg Latency <span class='sort-ind'>⇅</span></button></th>",
        "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Avg Out Tok <span class='sort-ind'>⇅</span></button></th>",
    ])
    if show_thinking:
        out.append(
            "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>Avg Think Tok <span class='sort-ind'>⇅</span></button></th>"
        )
        out.append(
            "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>E3 ★ <span class='sort-ind'>⇅</span></button></th>"
        )
    if show_cost:
        out.append(
            "<th class='sortable-col num' data-sort-type='num' aria-sort='none'><button type='button'>API Cost <span class='sort-ind'>⇅</span></button></th>"
        )
    out.append("</tr></thead><tbody>")

    for s in ranked:
        rank = s["rank"]
        rank_cls = f"rank-{rank}" if rank <= 3 else ""
        backend_html = (
            f"<span class='backend-tag'>{_esc(s['backend'])}</span>" if s["backend"] else ""
        )
        out.append("<tr>")
        out.append(f"<td class='num'{_sort_attr(rank)}><span class='rank-badge {rank_cls}'>#{rank}</span></td>")
        out.append(f"<td class='model-cell'>{_esc(s['model'])}{backend_html}</td>")

        if s["composite_score"] is not None:
            out.append(_render_score_bar_cell(s["composite_score"]))
        elif s["is_incomplete"]:
            out.append(
                f"<td class='num' data-sort=''><span class='badge-warn'>Incomplete {s['completed_tasks']}/{s['expected_tasks']}</span></td>"
            )
        else:
            out.append("<td class='num score-na' data-sort=''>—</td>")

        if show_contam:
            core_extra = f"({s['core_passed']}/{s['core_count']})" if s["core_count"] else ""
            out.append(_render_score_bar_cell(s["core_score"], core_extra))

        overall_extra = f"({s['passed_tasks']}/{s['total_tasks']})" if s["total_tasks"] else ""
        out.append(_render_score_bar_cell(s["overall_score"], overall_extra))

        cov_ratio = (s["completed_tasks"] / s["expected_tasks"]) if s["expected_tasks"] else None
        if s["expected_tasks"]:
            cov_cls = "badge-warn" if s["is_incomplete"] else ""
            cov_txt = f"{s['completed_tasks']}/{s['expected_tasks']}"
            cov_html = f"<span class='{cov_cls}'>{cov_txt}</span>" if cov_cls else cov_txt
            out.append(f"<td class='num'{_sort_attr(cov_ratio)}>{cov_html}</td>")
        else:
            out.append("<td class='num score-na' data-sort=''>—</td>")

        out.append(f"<td class='num'{_sort_attr(s['avg_tps'])}>{_fmt_num(s['avg_tps'], 1, ' t/s')}</td>")
        out.append(f"<td class='num'{_sort_attr(s['avg_ttft_ms'])}>{_fmt_num(s['avg_ttft_ms'], 0, ' ms')}</td>")
        out.append(f"<td class='num'{_sort_attr(s['avg_total_ms'])}>{_fmt_num(s['avg_total_ms'], 0, ' ms')}</td>")
        out.append(f"<td class='num'{_sort_attr(s['avg_completion_tokens'])}>{_fmt_int(s['avg_completion_tokens'])}</td>")
        if show_thinking:
            out.append(f"<td class='num'{_sort_attr(s['avg_reasoning_tokens'])}>{_fmt_int(s['avg_reasoning_tokens'])}</td>")
            out.append(f"<td class='num {_score_class(s['e3_composite'])}'{_sort_attr(s['e3_composite'])}>{_fmt_pct(s['e3_composite'])}</td>")
        if show_cost:
            out.append(f"<td class='num'{_sort_attr(s['total_api_cost'])}>{_fmt_cost(s['total_api_cost'])}</td>")
        out.append("</tr>")

    out.append("</tbody></table></div></section>")
    return out


def _render_category_section(
    all_results: dict[str, list[dict]],
    ranked: list[dict],
    categories: list[str],
) -> list[str]:
    models = [s["model"] for s in ranked]
    out = [
        "<section id='categories'>",
        "<h2>Accuracy by Category</h2>",
        "<div class='table-wrap'><table class='data-table'>",
        "<thead><tr><th>Category</th>",
    ]
    for m in models:
        out.append(f"<th class='num'>{_esc(m)}</th>")
    out.append("</tr></thead><tbody>")

    for cat in categories:
        out.append(f"<tr><td><strong>{_esc(cat)}</strong></td>")
        for m in models:
            rs = [r for r in all_results.get(m, []) if r["task"]["category"] == cat]
            if not rs:
                out.append("<td class='num score-na'>—</td>")
                continue
            passed = sum(1 for r in rs if result_passed(r))
            mean = sum(float(r.get("score", 0.0) or 0.0) for r in rs) / len(rs)
            stds = [float(r["score_std"]) for r in rs if r.get("score_std") is not None]
            std_txt = f" ±{sum(stds) / len(stds) * 100:.0f}%" if stds else ""
            cls = _score_class(mean)
            out.append(
                f"<td class='num'><span class='{cls}'>{mean * 100:.1f}%</span>"
                f"<span class='sub-val'>({passed}/{len(rs)}{std_txt})</span></td>"
            )
        out.append("</tr>")

    # Summary rows
    out.append("<tr class='row-summary'><td>TOTAL</td>")
    for s in ranked:
        if s["total_tasks"]:
            cls = _score_class(s["overall_score"])
            out.append(
                f"<td class='num'><span class='{cls}'>{_fmt_pct(s['overall_score'])}</span>"
                f"<span class='sub-val'>({s['passed_tasks']}/{s['total_tasks']})</span></td>"
            )
        else:
            out.append("<td class='num score-na'>—</td>")
    out.append("</tr>")

    out.append("<tr class='row-summary'><td>Coverage</td>")
    for s in ranked:
        if s["expected_tasks"]:
            if s["is_incomplete"]:
                out.append(f"<td class='num'><span class='badge-warn'>{s['completed_tasks']}/{s['expected_tasks']} tasks</span></td>")
            else:
                out.append(f"<td class='num'>{s['completed_tasks']}/{s['expected_tasks']} tasks</td>")
        else:
            out.append("<td class='num score-na'>—</td>")
    out.append("</tr>")

    out.append("<tr class='row-summary'><td>Leaderboard Core (Contam.-Adj.)</td>")
    for s in ranked:
        if s["core_count"]:
            cls = _score_class(s["core_score"])
            out.append(
                f"<td class='num'><span class='{cls}'>{_fmt_pct(s['core_score'])}</span>"
                f"<span class='sub-val'>({s['core_passed']}/{s['core_count']})</span></td>"
            )
        else:
            out.append("<td class='num score-na'>—</td>")
    out.append("</tr>")

    out.append("<tr class='row-composite'><td>Composite ★</td>")
    for s in ranked:
        if s["composite_score"] is not None:
            cls = _score_class(s["composite_score"])
            out.append(f"<td class='num {cls}'>{_fmt_pct(s['composite_score'])}</td>")
        elif s["is_incomplete"]:
            out.append(f"<td class='num'><span class='badge-warn'>incomplete {s['completed_tasks']}/{s['expected_tasks']}</span></td>")
        else:
            out.append("<td class='num score-na'>—</td>")
    out.append("</tr>")

    out.append("</tbody></table></div></section>")
    return out


def _render_contamination_section(ranked: list[dict]) -> list[str]:
    out = [
        "<section id='contamination'>",
        "<h2>Contamination-Adjusted Breakdown</h2>",
        "<p class='section-note'>Compares overall accuracy against contamination-adjusted scores (excluding tasks tagged <code>contamination_risk: high</code>) and Leaderboard Core (also excluding <code>smoke</code> and <code>diagnostic</code> tiers).</p>",
        "<div class='table-wrap'><table class='data-table'>",
        "<thead><tr>",
        "<th>Model</th>",
        "<th class='num'>All Tasks</th>",
        "<th class='num'>Contam.-Adjusted (Excl. High)</th>",
        "<th class='num'>High-Contam. Subset</th>",
        "<th class='num'>Leaderboard Core</th>",
        "<th class='num'>Gap (Adj − High)</th>",
        "</tr></thead><tbody>",
    ]
    for s in ranked:
        gap = (
            s["contamination_adjusted_score"] - s["high_contam_score"]
            if s["contamination_adjusted_score"] is not None and s["high_contam_score"] is not None
            else None
        )
        gap_txt = f"{gap * 100:+.1f}%" if gap is not None else "—"
        gap_cls = "score-low" if (gap is not None and gap < -0.15) else ("score-high" if (gap is not None and gap >= 0) else "score-na")
        out.append("<tr>")
        out.append(f"<td class='model-cell'>{_esc(s['model'])}</td>")
        if s["overall_score"] is not None:
            out.append(f"<td class='num {_score_class(s['overall_score'])}'>{_fmt_pct(s['overall_score'])}<span class='sub-val'>({s['total_tasks']})</span></td>")
        else:
            out.append("<td class='num score-na'>—</td>")
        if s["contamination_adjusted_score"] is not None:
            out.append(f"<td class='num {_score_class(s['contamination_adjusted_score'])}'>{_fmt_pct(s['contamination_adjusted_score'])}<span class='sub-val'>({s['non_contam_count']})</span></td>")
        else:
            out.append("<td class='num score-na'>—</td>")
        if s["high_contam_count"]:
            out.append(f"<td class='num {_score_class(s['high_contam_score'])}'>{_fmt_pct(s['high_contam_score'])}<span class='sub-val'>({s['high_contam_count']})</span></td>")
        else:
            out.append("<td class='num score-na'>—</td>")
        if s["core_count"]:
            out.append(f"<td class='num {_score_class(s['core_score'])}'>{_fmt_pct(s['core_score'])}<span class='sub-val'>({s['core_count']})</span></td>")
        else:
            out.append("<td class='num score-na'>—</td>")
        out.append(f"<td class='num {gap_cls}'>{gap_txt}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div></section>")
    return out


def _render_grouped_accuracy_section(
    all_results: dict[str, list[dict]],
    ranked: list[dict],
    *,
    section_id: str,
    heading: str,
    column_label: str,
    key_fn: Callable[[dict], str],
    sort_key: Callable[[str], object] | None = None,
    label_fn: Callable[[str], str] | None = None,
) -> list[str]:
    groups = {
        key
        for rs in all_results.values()
        for r in (rs or [])
        if (key := key_fn(r))
    }
    if not groups:
        return []

    ordered = sorted(groups, key=sort_key) if sort_key else sorted(groups)
    models = [s["model"] for s in ranked]
    out = [
        f"<section id='{_esc(section_id)}'>",
        f"<h2>{_esc(heading)}</h2>",
        "<div class='table-wrap'><table class='data-table'>",
        f"<thead><tr><th>{_esc(column_label)}</th>",
    ]
    for m in models:
        out.append(f"<th class='num'>{_esc(m)}</th>")
    out.append("</tr></thead><tbody>")

    for group in ordered:
        display = label_fn(group) if label_fn else group
        out.append(f"<tr><td><strong>{_esc(display)}</strong></td>")
        for m in models:
            rs = [r for r in all_results.get(m, []) if key_fn(r) == group]
            if not rs:
                out.append("<td class='num score-na'>—</td>")
                continue
            passed = sum(1 for r in rs if result_passed(r))
            mean = sum(float(r.get("score", 0.0) or 0.0) for r in rs) / len(rs)
            out.append(
                f"<td class='num'><span class='{_score_class(mean)}'>{mean * 100:.1f}%</span>"
                f"<span class='sub-val'>({passed}/{len(rs)})</span></td>"
            )
        out.append("</tr>")
    out.append("</tbody></table></div></section>")
    return out


def _render_performance_section(
    all_results: dict[str, list[dict]],
    ranked: list[dict],
    categories: list[str],
) -> list[str]:
    models = [s["model"] for s in ranked]
    metric_rows = [
        ("Avg Tokens/sec", lambda s: _fmt_num(s["avg_tps"], 1)),
        ("Avg TTFT (ms)", lambda s: _fmt_num(s["avg_ttft_ms"], 1)),
        ("Avg Total Latency (ms)", lambda s: _fmt_num(s["avg_total_ms"], 1)),
        ("Median Latency (ms)", lambda s: _fmt_num(s["median_total_ms"], 1)),
        ("p95 Latency (ms)", lambda s: _fmt_num(s["p95_total_ms"], 1)),
        ("Avg Prompt Tokens", lambda s: _fmt_int(s["avg_prompt_tokens"])),
        ("Avg Output Tokens", lambda s: _fmt_int(s["avg_completion_tokens"])),
        ("Avg Think Tokens", lambda s: _fmt_int(s["avg_reasoning_tokens"])),
        ("Total Tokens", lambda s: _fmt_int(s["total_tokens"])),
        ("Total API Cost", lambda s: _fmt_cost(s["total_api_cost"])),
        ("Peak VRAM (MB)", lambda s: _fmt_int(s["peak_vram_mb"])),
        ("Avg GPU Util (%)", lambda s: _fmt_num(s["avg_gpu_util"], 1)),
        ("E3 Composite ★", lambda s: _fmt_pct(s["e3_composite"])),
    ]

    out = [
        "<section id='performance'>",
        "<h2>Performance, Latency &amp; Token Metrics</h2>",
        "<div class='table-wrap'><table class='data-table'>",
        "<thead><tr><th>Metric</th>",
    ]
    for m in models:
        out.append(f"<th class='num'>{_esc(m)}</th>")
    out.append("</tr></thead><tbody>")

    for label, fmt in metric_rows:
        rendered_vals = [fmt(s) for s in ranked]
        if all(v == "—" for v in rendered_vals) and label in (
            "Avg Think Tokens",
            "Total API Cost",
            "Peak VRAM (MB)",
            "Avg GPU Util (%)",
            "E3 Composite ★",
        ):
            continue
        out.append(f"<tr><td><strong>{_esc(label)}</strong></td>")
        for val in rendered_vals:
            cls = "score-na" if val == "—" else ""
            out.append(f"<td class='num {cls}'>{_esc(val)}</td>")
        out.append("</tr>")

    out.append("</tbody></table></div>")

    # Per-category latency distribution panels
    any_latency = any(
        r.get("total_ms") is not None for rs in all_results.values() for r in rs
    )
    if any_latency and categories:
        out.append("<div style='margin-top:16px;'>")
        for idx, s in enumerate(ranked):
            m = s["model"]
            open_attr = " open" if idx == 0 else ""
            out.append(f"<details class='panel'{open_attr}><summary>Latency by Category — {_esc(m)}</summary>")
            out.append(
                "<div class='table-wrap' style='border:none;border-radius:0;'><table class='data-table'>"
                "<thead><tr><th>Category</th><th class='num'>Tasks</th><th class='num'>Min (ms)</th>"
                "<th class='num'>Median (ms)</th><th class='num'>p95 (ms)</th><th class='num'>Max (ms)</th></tr></thead><tbody>"
            )
            for cat in categories:
                vals = sorted(
                    float(r["total_ms"])
                    for r in all_results.get(m, [])
                    if r["task"]["category"] == cat and r.get("total_ms") is not None
                )
                if not vals:
                    out.append(f"<tr><td>{_esc(cat)}</td><td class='num score-na'>—</td><td class='num score-na'>—</td><td class='num score-na'>—</td><td class='num score-na'>—</td><td class='num score-na'>—</td></tr>")
                    continue
                med = statistics.median(vals)
                p95 = _percentile(vals, 0.95)
                out.append(
                    f"<tr><td><strong>{_esc(cat)}</strong></td>"
                    f"<td class='num'>{len(vals)}</td>"
                    f"<td class='num'>{vals[0]:.0f}</td>"
                    f"<td class='num'>{med:.0f}</td>"
                    f"<td class='num'>{p95:.0f}</td>"
                    f"<td class='num'>{vals[-1]:.0f}</td></tr>"
                )
            out.append("</tbody></table></div></details>")
        out.append("</div>")

    out.append("</section>")
    return out


def _render_task_details_section(
    all_results: dict[str, list[dict]],
    ranked: list[dict],
    categories: list[str],
) -> list[str]:
    models = [s["model"] for s in ranked]
    tasks_dict: dict[str, dict] = {}
    for model in models:
        for r in all_results.get(model, []):
            task_id = r["task"]["id"]
            if task_id not in tasks_dict:
                tasks_dict[task_id] = {"task": r["task"], "results": {}}
            tasks_dict[task_id]["results"][model] = r

    if not tasks_dict:
        return []

    out = [
        "<section id='tasks'>",
        f"<h2>Task-by-Task Comparison ({len(tasks_dict)} tasks)</h2>",
    ]
    if len(categories) > 1:
        out.append("<div class='filter-bar' role='group' aria-label='Filter tasks by category'>")
        out.append("<button type='button' class='filter-btn active' data-filter-cat='__all__'>All</button>")
        for cat in categories:
            out.append(f"<button type='button' class='filter-btn' data-filter-cat='{_esc(cat)}'>{_esc(cat)}</button>")
        out.append("</div>")

    for task_id, data in tasks_dict.items():
        task = data["task"]
        cat = str(task.get("category", "misc"))
        diff = task.get("difficulty")
        contam = str(task.get("contamination_risk", "") or "").strip().lower()
        out.append(f"<div class='task-card' data-category='{_esc(cat)}'>")
        out.append("<div class='task-header'>")
        badges = [f"<span class='tag tag-cat'>{_esc(cat)}</span>"]
        if diff:
            badges.append(f"<span class='tag tag-diff'>{_esc(str(diff))}</span>")
        if contam == "high":
            badges.append("<span class='tag tag-contam'>high contamination risk</span>")
        out.append(f"<h3 class='task-title'>{''.join(badges)}<span>{_esc(task_id)}</span></h3>")
        if task.get("prompt"):
            out.append(f"<div class='prompt'>{_esc(task['prompt'])}</div>")
        out.append("</div>")
        out.append("<div class='task-grid'>")

        for model in models:
            r = data["results"].get(model)
            out.append("<div class='model-col'>")
            out.append(f"<h4 class='model-col-head'>{_esc(model)}</h4>")
            if not r:
                out.append("<div class='score-na'>No result</div></div>")
                continue

            score_cls = "score-pass" if result_passed(r) else "score-fail"
            score_val = float(r.get("score", 0.0) or 0.0)
            score_text = f"Score: {score_val:.2f}"
            if r.get("score_detail"):
                detail = str(r["score_detail"])
                score_text += f" ({detail[:80]})"

            out.append("<div class='metrics'>")
            out.append(f"<span class='metric {score_cls}'>{_esc(score_text)}</span>")
            if r.get("tps") is not None:
                out.append(f"<span class='metric'>{float(r['tps']):.1f} t/s</span>")
            if r.get("ttft_ms") is not None:
                out.append(f"<span class='metric'>{float(r['ttft_ms']):.0f}ms TTFT</span>")
            if r.get("total_ms") is not None:
                out.append(f"<span class='metric'>{float(r['total_ms']):.0f}ms total</span>")
            if r.get("completion_tokens") is not None:
                out.append(f"<span class='metric'>{int(r['completion_tokens'])} out tok</span>")
            if r.get("api_cost") is not None:
                out.append(f"<span class='metric'>{_fmt_cost(float(r['api_cost']))}</span>")
            if r.get("agent_loop_progress_passed") is not None and r.get("agent_loop_progress_total") is not None:
                prog = f"progress {r['agent_loop_progress_passed']}/{r['agent_loop_progress_total']}"
                if r.get("agent_loop_termination"):
                    prog += f" · {r['agent_loop_termination']}"
                out.append(f"<span class='metric'>{_esc(prog)}</span>")
            out.append("</div>")

            if r.get("error"):
                out.append(f"<div class='error-box'><strong>Error:</strong> {_esc(r['error'])}</div>")
            if r.get("reasoning_preview"):
                out.append(f"<div class='reasoning'><strong>Reasoning:</strong>\n{_esc(r['reasoning_preview'])}</div>")
            response_text = r.get("response")
            if response_text is not None and str(response_text) != "":
                out.append(f"<div class='response'>{_esc(response_text)}</div>")
            else:
                out.append("<div class='score-na'><em>No response preview recorded</em></div>")
            out.append("</div>")

        out.append("</div></div>")

    out.append("</section>")
    return out


def render_html_report(
    all_results: dict[str, list[dict]],
    *,
    expected_tasks: list[dict] | None = None,
    title: str = "LLM Benchmark Leaderboard",
    generated_at: datetime | None = None,
    metadata: dict[str, str] | None = None,
) -> str:
    """Render a self-contained static HTML leaderboard report string."""
    now = generated_at or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    ts_iso = now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    ranked = rank_models(all_results, expected_tasks=expected_tasks)
    categories = sorted(
        {
            r["task"]["category"]
            for rs in all_results.values()
            for r in (rs or [])
            if isinstance(r.get("task"), dict) and r["task"].get("category")
        }
        | {t["category"] for t in (expected_tasks or []) if t.get("category")}
    )
    unique_tasks = {
        r["task"]["id"]
        for rs in all_results.values()
        for r in (rs or [])
        if isinstance(r.get("task"), dict) and r["task"].get("id")
    } | {t["id"] for t in (expected_tasks or []) if t.get("id")}
    total_rows = sum(len(rs or []) for rs in all_results.values())

    show_contam = _has_contamination_metadata(all_results)
    show_cost = any(s["total_api_cost"] is not None for s in ranked)
    show_thinking = any(s["avg_reasoning_tokens"] is not None for s in ranked)

    suite_ver = _package_version()
    meta_items: list[tuple[str, str]] = [
        ("Suite", f"llm-benchmark {suite_ver}"),
        ("Models", str(len(ranked))),
        ("Tasks", str(len(unique_tasks))),
        ("Categories", str(len(categories))),
        ("Evaluations", str(total_rows)),
    ]
    if metadata:
        for k, v in metadata.items():
            meta_items.append((str(k), str(v)))

    html: list[str] = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{_esc(title)}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        "<div class='container'>",
        "<header class='header'>",
        "<div class='header-top'>",
        f"<h1>{_esc(title)}</h1>",
        f"<div class='timestamp'>Generated {_esc(ts_iso)}</div>",
        "</div>",
        "<div class='meta-pills'>",
    ]
    for k, v in meta_items:
        html.append(f"<span class='pill'>{_esc(k)}: <strong>{_esc(v)}</strong></span>")
    html.append("</div></header>")

    if not ranked or total_rows == 0:
        html.append(
            "<div class='banner banner-empty'>"
            "<strong>No benchmark results to display.</strong><br>"
            "Run <code>llm-bench --html-report</code> or load a saved JSON/JSONL file with <code>--report-from</code>."
            "</div>"
        )
    else:
        # KPI summary cards
        leader = ranked[0]
        leader_score = (
            leader["composite_score"]
            if leader["composite_score"] is not None
            else (leader["core_score"] if leader["core_score"] is not None else leader["overall_score"])
        )
        leader_label = (
            "Composite ★"
            if leader["composite_score"] is not None
            else ("Leaderboard Core" if leader["core_score"] is not None else "Overall")
        )
        fastest = max(
            (s for s in ranked if s["avg_tps"] is not None),
            key=lambda s: s["avg_tps"],
            default=None,
        )

        html.append("<div class='kpi-grid'>")
        html.append(
            "<div class='kpi-card'>"
            "<div class='kpi-label'>Top Ranked Model</div>"
            f"<div class='kpi-value'>{_esc(leader['model'])}</div>"
            f"<div class='kpi-sub'>{_esc(leader_label)}: {_fmt_pct(leader_score)}</div>"
            "</div>"
        )
        html.append(
            "<div class='kpi-card'>"
            "<div class='kpi-label'>Benchmark Scope</div>"
            f"<div class='kpi-value'>{len(ranked)} model{'s' if len(ranked) != 1 else ''} · {len(unique_tasks)} task{'s' if len(unique_tasks) != 1 else ''}</div>"
            f"<div class='kpi-sub'>{len(categories)} categor{'ies' if len(categories) != 1 else 'y'} · {total_rows} scored row{'s' if total_rows != 1 else ''}</div>"
            "</div>"
        )
        if fastest is not None:
            html.append(
                "<div class='kpi-card'>"
                "<div class='kpi-label'>Fastest Throughput</div>"
                f"<div class='kpi-value'>{fastest['avg_tps']:.1f} t/s</div>"
                f"<div class='kpi-sub'>{_esc(fastest['model'])}</div>"
                "</div>"
            )
        if show_contam:
            html.append(
                "<div class='kpi-card'>"
                "<div class='kpi-label'>Contamination Control</div>"
                f"<div class='kpi-value'>{_fmt_pct(leader['core_score'])}</div>"
                "<div class='kpi-sub'>Leader core score (excl. high-risk &amp; smoke)</div>"
                "</div>"
            )
        html.append("</div>")

        # Saturation warning (matching print_report)
        core_means = [s["core_score"] for s in ranked if s["core_score"] is not None]
        if core_means and max(core_means) > 0.85:
            html.append(
                "<div class='banner banner-warn'>"
                "⚠ Scores near ceiling (&gt;85% Leaderboard Core) — benchmark differentiates poorly at this level. "
                "Consider adding harder tasks."
                "</div>"
            )

        html.extend(
            _render_leaderboard_section(
                ranked,
                show_contam=show_contam,
                show_cost=show_cost,
                show_thinking=show_thinking,
            )
        )
        html.extend(_render_category_section(all_results, ranked, categories))
        if show_contam:
            html.extend(_render_contamination_section(ranked))
        html.extend(
            _render_grouped_accuracy_section(
                all_results,
                ranked,
                section_id="difficulty",
                heading="Accuracy by Difficulty",
                column_label="Difficulty",
                key_fn=lambda r: str(r["task"].get("difficulty") or "").strip().lower(),
                sort_key=lambda d: (_DIFFICULTY_ORDER.index(d) if d in _DIFFICULTY_ORDER else 99, d),
                label_fn=str.capitalize,
            )
        )
        html.extend(
            _render_grouped_accuracy_section(
                all_results,
                ranked,
                section_id="surfaces",
                heading="Accuracy by Execution Surface",
                column_label="Execution Surface",
                key_fn=lambda r: str(r["task"].get("execution_surface") or "").strip(),
            )
        )
        html.extend(_render_performance_section(all_results, ranked, categories))
        html.extend(_render_task_details_section(all_results, ranked, categories))

    html.extend([
        "<footer>",
        f"<span>Generated by llm-benchmark {_esc(suite_ver)} — self-contained static HTML report (no external assets)</span>",
        f"<span>{_esc(ts_iso)}</span>",
        "</footer>",
        "</div>",
        f"<script>{_JS}</script>",
        "</body>",
        "</html>",
    ])
    return "\n".join(html)


def save_html_report(
    all_results: dict[str, list[dict]],
    output_dir: str = "results",
    *,
    output_path: str | Path | None = None,
    expected_tasks: list[dict] | None = None,
    title: str = "LLM Benchmark Leaderboard",
    generated_at: datetime | None = None,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a self-contained static HTML leaderboard report to disk and return its Path."""
    now = generated_at or datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")

    if output_path is not None:
        target = Path(output_path)
        if target.exists() and target.is_dir():
            html_path = target / f"report_{ts}.html"
        else:
            html_path = target
        html_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        html_path = out / f"report_{ts}.html"

    content = render_html_report(
        all_results,
        expected_tasks=expected_tasks,
        title=title,
        generated_at=now,
        metadata=metadata,
    )
    html_path.write_text(content, encoding="utf-8")
    console.print(f"HTML → [cyan]{html_path}[/cyan]")
    return html_path
