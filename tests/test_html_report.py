"""tests/test_html_report.py — tests for self-contained static HTML leaderboard export."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from io import StringIO

import pytest

import benchmark.reporter as reporter
from benchmark.console import make_console
from benchmark.html_report import (
    load_results_for_report,
    rank_models,
    render_html_report,
    save_html_report,
)
from benchmark.reporter import append_jsonl, save_html_report as reporter_save_html_report, save_results


def _make_result(
    task_id: str,
    category: str,
    score: float,
    *,
    model_id: str = "model-a",
    backend: str = "ollama",
    difficulty: str | None = None,
    contamination_risk: str | None = None,
    benchmark_tier: str = "leaderboard",
    execution_surface: str | None = None,
    prompt: str = "Solve the problem.",
    response: str = "42",
    reasoning_preview: str | None = None,
    error: str | None = None,
    tps: float | None = 50.0,
    ttft_ms: float | None = 120.0,
    total_ms: float | None = 800.0,
    prompt_tokens: int | None = 100,
    completion_tokens: int | None = 40,
    reasoning_tokens: int | None = None,
    total_tokens: int | None = 140,
    api_cost: float | None = None,
    score_detail: str = "ok",
    extra: dict | None = None,
) -> dict:
    task: dict = {
        "id": task_id,
        "category": category,
        "prompt": prompt,
        "benchmark_tier": benchmark_tier,
        "scoring": {"type": "exact", "answer": "42"},
    }
    if difficulty is not None:
        task["difficulty"] = difficulty
    if contamination_risk is not None:
        task["contamination_risk"] = contamination_risk
    if execution_surface is not None:
        task["execution_surface"] = execution_surface

    row = {
        "task_id": task_id,
        "task": task,
        "model_id": model_id,
        "backend": backend,
        "response": response,
        "reasoning_preview": reasoning_preview,
        "error": error,
        "score": score,
        "passed": score >= 0.8,
        "pass_threshold": 0.8,
        "score_detail": score_detail,
        "tps": tps,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "api_cost": api_cost,
    }
    if extra:
        row.update(extra)
    return row


class TestRankingOrder:
    def test_ranks_models_by_composite_score_descending(self):
        all_results = {
            "weak-model": [
                _make_result("m1", "math", 0.0, model_id="weak-model"),
                _make_result("c1", "coding", 0.0, model_id="weak-model"),
            ],
            "strong-model": [
                _make_result("m1", "math", 1.0, model_id="strong-model"),
                _make_result("c1", "coding", 1.0, model_id="strong-model"),
            ],
            "mid-model": [
                _make_result("m1", "math", 1.0, model_id="mid-model"),
                _make_result("c1", "coding", 0.0, model_id="mid-model"),
            ],
        }

        ranked = rank_models(all_results)
        assert [r["model"] for r in ranked] == ["strong-model", "mid-model", "weak-model"]
        assert [r["rank"] for r in ranked] == [1, 2, 3]

    def test_complete_model_ranks_ahead_of_incomplete_partial_model(self):
        expected = [
            {"id": "c1", "category": "coding"},
            {"id": "c2", "category": "coding"},
        ]
        all_results = {
            "partial-100pct": [
                _make_result("c1", "coding", 1.0, model_id="partial-100pct"),
            ],
            "complete-50pct": [
                _make_result("c1", "coding", 1.0, model_id="complete-50pct"),
                _make_result("c2", "coding", 0.0, model_id="complete-50pct"),
            ],
        }

        ranked = rank_models(all_results, expected_tasks=expected)
        assert [r["model"] for r in ranked] == ["complete-50pct", "partial-100pct"]
        assert ranked[0]["composite_score"] == pytest.approx(0.5)
        assert ranked[1]["composite_score"] is None
        assert ranked[1]["is_incomplete"] is True

    def test_tie_breaks_by_tps_then_latency_then_name(self):
        all_results = {
            "model-slow": [_make_result("t1", "math", 1.0, model_id="model-slow", tps=20.0, total_ms=900.0)],
            "model-fast": [_make_result("t1", "math", 1.0, model_id="model-fast", tps=95.0, total_ms=300.0)],
        }
        ranked = rank_models(all_results)
        assert [r["model"] for r in ranked] == ["model-fast", "model-slow"]


class TestHtmlReportContent:
    def test_self_contained_with_zero_external_cdns_and_all_sections(self):
        ts = datetime(2026, 12, 12, 15, 30, 0, tzinfo=timezone.utc)
        all_results = {
            "model-alpha": [
                _make_result(
                    "code_clean", "coding", 1.0,
                    model_id="model-alpha", difficulty="hard",
                    execution_surface="local_python",
                    tps=82.5, ttft_ms=95.0, total_ms=650.0,
                    prompt_tokens=200, completion_tokens=120, reasoning_tokens=300, total_tokens=620,
                    api_cost=0.0025, reasoning_preview="Step 1: inspect requirements.",
                    extra={
                        "agent_loop_progress_passed": 5,
                        "agent_loop_progress_total": 7,
                        "agent_loop_termination": "final",
                    },
                ),
                _make_result(
                    "code_mem", "coding", 1.0,
                    model_id="model-alpha", difficulty="easy",
                    contamination_risk="high",
                    tps=90.0, ttft_ms=80.0, total_ms=400.0,
                    api_cost=0.0010,
                ),
                _make_result(
                    "math_1", "math", 0.5,
                    model_id="model-alpha", difficulty="medium",
                    tps=70.0, ttft_ms=110.0, total_ms=520.0,
                ),
            ],
            "model-beta": [
                _make_result(
                    "code_clean", "coding", 0.0,
                    model_id="model-beta", difficulty="hard",
                    execution_surface="local_python",
                    tps=40.0, ttft_ms=220.0, total_ms=1500.0,
                    error="timeout",
                ),
                _make_result(
                    "code_mem", "coding", 1.0,
                    model_id="model-beta", difficulty="easy",
                    contamination_risk="high",
                    tps=45.0, ttft_ms=180.0, total_ms=1100.0,
                ),
                _make_result(
                    "math_1", "math", 0.0,
                    model_id="model-beta", difficulty="medium",
                    tps=35.0, ttft_ms=250.0, total_ms=1800.0,
                ),
            ],
        }

        html = render_html_report(
            all_results,
            title="Frontier Eval Board",
            generated_at=ts,
            metadata={"Profile": "offline-test"},
        )

        # Self-contained: no external CDN links or scripts
        assert html.startswith("<!DOCTYPE html>")
        assert "http://" not in html
        assert "https://" not in html
        assert "<link " not in html
        assert "<script src=" not in html
        assert "<style>" in html
        assert "@media (max-width: 768px)" in html

        # Metadata & timestamp
        assert "Frontier Eval Board" in html
        assert "2026-12-12 15:30:00 UTC" in html
        assert "offline-test" in html

        # Core sections present
        assert "Model Leaderboard" in html
        assert "id='leaderboard-table'" in html
        assert "Accuracy by Category" in html
        assert "Contamination-Adjusted Breakdown" in html
        assert "Accuracy by Difficulty" in html
        assert "Accuracy by Execution Surface" in html
        assert "Performance, Latency &amp; Token Metrics" in html
        assert "Latency by Category — model-alpha" in html
        assert "Task-by-Task Comparison (3 tasks)" in html

        # Ranking order in leaderboard tbody: model-alpha appears before model-beta
        tbody = html.split("<table id='leaderboard-table'", 1)[1].split("</tbody>", 1)[0]
        assert tbody.index("model-alpha") < tbody.index("model-beta")
        assert "#1" in tbody and "#2" in tbody

        # Difficulty order: Easy -> Medium -> Hard
        diff_sec = html.split("<section id='difficulty'>", 1)[1].split("</section>", 1)[0]
        assert diff_sec.index("Easy") < diff_sec.index("Medium") < diff_sec.index("Hard")

        # Metrics & details surfaced
        assert "$0.0035" in html  # total cost for model-alpha
        assert "E3 ★" in html
        assert "progress 5/7 · final" in html
        assert "timeout" in html
        assert "Step 1: inspect requirements." in html

    def test_xss_escaping_of_malicious_names_prompts_and_outputs(self):
        xss_model = '<script>alert("model")</script><img src=x onerror=alert(1)>'
        xss_task = 'task_" onmouseover="alert(2)'
        xss_cat = '<svg onload=alert(3)>'
        xss_resp = '</script><script>fetch("evil")</script>'
        xss_reason = '<iframe src="javascript:alert(4)"></iframe>'
        xss_detail = '<b>bad</b> & "quoted"'
        xss_title = '<script>alert("title")</script>'
        xss_meta = '<img src=x onerror=alert(5)>'

        all_results = {
            xss_model: [
                _make_result(
                    xss_task,
                    xss_cat,
                    0.0,
                    model_id=xss_model,
                    backend='<script>alert("be")</script>',
                    difficulty='<b onclick=alert(6)>hard</b>',
                    prompt='Prompt: <script>alert("prompt")</script>',
                    response=xss_resp,
                    reasoning_preview=xss_reason,
                    error='<img src=x onerror=alert(7)>',
                    score_detail=xss_detail,
                )
            ]
        }

        html = render_html_report(
            all_results,
            title=xss_title,
            metadata={"Src<script>": xss_meta},
        )

        # None of the unescaped payloads may appear
        assert '<script>alert(' not in html
        assert '<script>fetch(' not in html
        assert '<img src=x onerror=' not in html
        assert '<svg onload=' not in html
        assert '<iframe src=' not in html
        assert 'onmouseover="alert(2)' not in html
        assert '<b onclick=alert(6)>' not in html

        # Escaped content is safely preserved
        assert '&lt;script&gt;alert(&quot;model&quot;)&lt;/script&gt;' in html
        assert '&lt;svg onload=alert(3)&gt;' in html
        assert '&lt;b onclick=alert(6)&gt;' in html
        assert '&lt;/script&gt;&lt;script&gt;fetch(&quot;evil&quot;)&lt;/script&gt;' in html
        assert '&lt;iframe src=&quot;javascript:alert(4)&quot;&gt;&lt;/iframe&gt;' in html

        # Verify only our single static <script> tag exists
        assert len(re.findall(r"<script\b", html)) == 1

    def test_empty_and_partial_results_render_cleanly(self):
        # Completely empty
        html_empty = render_html_report({})
        assert "No benchmark results to display." in html_empty
        assert "<!DOCTYPE html>" in html_empty

        # Model present with zero results
        html_zero = render_html_report({"empty-model": []})
        assert "No benchmark results to display." in html_zero

        # Partial results with missing optional metrics
        expected = [
            {"id": "t1", "category": "math"},
            {"id": "t2", "category": "math"},
        ]
        partial = {
            "partial-model": [
                _make_result(
                    "t1", "math", 1.0,
                    model_id="partial-model",
                    backend="?",
                    tps=None, ttft_ms=None, total_ms=None,
                    prompt_tokens=None, completion_tokens=None, total_tokens=None,
                    response="",
                )
            ]
        }
        html_partial = render_html_report(partial, expected_tasks=expected)
        assert "Incomplete 1/2" in html_partial
        assert "incomplete 1/2" in html_partial
        assert "No response preview recorded" in html_partial
        # No contamination section when no contamination metadata exists
        assert "Contamination-Adjusted Breakdown" not in html_partial
        # No difficulty section when no difficulty metadata exists
        assert "Accuracy by Difficulty" not in html_partial


class TestPersistenceAndLoading:
    def test_save_html_report_custom_path_and_default_dir(self, tmp_path):
        results = {"m1": [_make_result("t1", "math", 1.0, model_id="m1")]}

        # Default directory (and backward-compatible reporter re-export)
        default_path = reporter_save_html_report(results, str(tmp_path / "out"))
        assert default_path.exists()
        assert default_path.suffix == ".html"
        assert "Model Leaderboard" in default_path.read_text(encoding="utf-8")

        # Explicit custom nested file path
        custom_file = tmp_path / "nested" / "dir" / "leaderboard.html"
        saved_custom = save_html_report(results, output_path=custom_file)
        assert saved_custom == custom_file
        assert custom_file.exists()

        # Existing directory passed as output_path
        existing_dir = tmp_path / "dir_target"
        existing_dir.mkdir()
        saved_in_dir = save_html_report(results, output_path=existing_dir)
        assert saved_in_dir.parent == existing_dir
        assert saved_in_dir.suffix == ".html"

    def test_load_results_round_trip_json_and_jsonl_merge(self, tmp_path):
        run_a = {
            "model-a": [
                _make_result(
                    "t1", "coding", 1.0,
                    model_id="model-a", difficulty="hard", contamination_risk="low",
                    api_cost=0.01,
                ),
            ]
        }
        save_results(run_a, str(tmp_path))
        json_file = next(tmp_path.glob("results_*.json"))

        jsonl_file = tmp_path / "stream.jsonl"
        # First write a lower score then a retry with higher score (dedup should keep latest)
        append_jsonl(_make_result("t1", "coding", 0.0, model_id="model-b", difficulty="hard"), jsonl_file)
        append_jsonl(_make_result("t1", "coding", 1.0, model_id="model-b", difficulty="hard"), jsonl_file)

        loaded = load_results_for_report([json_file, jsonl_file])
        assert set(loaded.keys()) == {"model-a", "model-b"}
        assert len(loaded["model-b"]) == 1
        assert loaded["model-b"][0]["score"] == 1.0
        assert loaded["model-a"][0]["task"]["difficulty"] == "hard"
        assert loaded["model-a"][0]["api_cost"] == pytest.approx(0.01)

        html = render_html_report(loaded)
        assert "model-a" in html
        assert "model-b" in html
        assert "Accuracy by Difficulty" in html

    def test_load_results_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_results_for_report(tmp_path / "missing.json")

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_results_for_report(bad_json)

        bad_jsonl = tmp_path / "bad.jsonl"
        bad_jsonl.write_text('{"task_id": "a"}\n{broken\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid JSONL"):
            load_results_for_report(bad_jsonl)

        invalid_dict = tmp_path / "status.json"
        invalid_dict.write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported result JSON structure"):
            load_results_for_report(invalid_dict)

        with pytest.raises(ValueError, match="Expected a result file, got directory"):
            load_results_for_report(tmp_path)

    def test_load_results_envelope_and_single_record_shapes(self, tmp_path):
        envelope = tmp_path / "envelope.json"
        envelope.write_text(
            json.dumps({
                "metadata": {"suite": "v1"},
                "results": [
                    {
                        "model_id": "model-env-a",
                        "task_id": "t1",
                        "category": "math",
                        "score": 1.0,
                        "passed": True,
                    },
                    {
                        "model_id": "model-env-b",
                        "task_id": "t1",
                        "category": "math",
                        "score": 0.5,
                        "passed": False,
                    },
                ],
            }),
            encoding="utf-8",
        )
        loaded_env = load_results_for_report(envelope)
        assert set(loaded_env.keys()) == {"model-env-a", "model-env-b"}
        assert "results" not in loaded_env
        assert loaded_env["model-env-a"][0]["score"] == 1.0
        assert loaded_env["model-env-b"][0]["score"] == 0.5

        single_rec = tmp_path / "single.json"
        single_rec.write_text(
            json.dumps({
                "model_id": "model-solo",
                "task_id": "coding_1",
                "category": "coding",
                "score": 1.0,
                "passed": True,
                "criticisms_addressed": ["hidden_tests"],
            }),
            encoding="utf-8",
        )
        loaded_single = load_results_for_report(single_rec)
        assert list(loaded_single.keys()) == ["model-solo"]
        assert len(loaded_single["model-solo"]) == 1
        assert loaded_single["model-solo"][0]["task"]["id"] == "coding_1"
        assert loaded_single["model-solo"][0]["task"]["criticisms_addressed"] == ["hidden_tests"]


class TestParityAndEdgeCases:
    def test_reporter_and_html_report_metric_parity_with_mixed_reasoning_tokens(self, monkeypatch):
        all_results = {
            "model-think": [
                _make_result(
                    "code_1", "coding", 1.0,
                    model_id="model-think",
                    reasoning_tokens=400,
                    api_cost=0.004,
                    tps=60.0, ttft_ms=100.0, total_ms=500.0,
                ),
                _make_result(
                    "math_1", "math", 0.5,
                    model_id="model-think",
                    reasoning_tokens=0,
                    api_cost=0.002,
                    tps=80.0, ttft_ms=80.0, total_ms=300.0,
                ),
                _make_result(
                    "math_2", "math", 1.0,
                    model_id="model-think",
                    reasoning_tokens=200,
                    api_cost=None,
                    tps=70.0, ttft_ms=90.0, total_ms=400.0,
                ),
            ],
            "model-nothink": [
                _make_result(
                    "code_1", "coding", 0.5,
                    model_id="model-nothink",
                    reasoning_tokens=0,
                    api_cost=0.001,
                    tps=90.0, ttft_ms=50.0, total_ms=250.0,
                ),
                _make_result(
                    "math_1", "math", 0.5,
                    model_id="model-nothink",
                    reasoning_tokens=None,
                    api_cost=0.001,
                    tps=90.0, ttft_ms=50.0, total_ms=250.0,
                ),
                _make_result(
                    "math_2", "math", 0.5,
                    model_id="model-nothink",
                    reasoning_tokens=0,
                    api_cost=0.001,
                    tps=90.0, ttft_ms=50.0, total_ms=250.0,
                ),
            ],
        }

        ranked = {s["model"]: s for s in rank_models(all_results)}
        assert ranked["model-think"]["avg_reasoning_tokens"] == pytest.approx(300.0)
        assert ranked["model-nothink"]["avg_reasoning_tokens"] is None
        assert ranked["model-think"]["composite_score"] == pytest.approx(
            reporter._composite_score(all_results["model-think"])
        )
        assert ranked["model-think"]["e3_composite"] == pytest.approx(
            reporter._e3_composite(all_results["model-think"])
        )
        assert ranked["model-think"]["total_api_cost"] == pytest.approx(
            reporter._sum_or_none([r.get("api_cost") for r in all_results["model-think"]])
        )

        stream = StringIO()
        monkeypatch.setattr(reporter, "console", make_console(file=stream))
        reporter.print_report(all_results)
        console_out = stream.getvalue()
        html_out = render_html_report(all_results)

        # Both console and HTML report Avg Think Tokens as 300 (excluding 0s), not 200
        think_line = next(line for line in console_out.splitlines() if "Avg Think Tokens" in line)
        assert "300.0" in think_line
        assert "200.0" not in think_line
        assert ">300<" in html_out

        # Composite ★ and E3 Composite ★ match between console and HTML
        expected_comp = f"{ranked['model-think']['composite_score'] * 100:.1f}%"
        expected_e3 = f"{ranked['model-think']['e3_composite'] * 100:.1f}%"
        assert expected_comp in console_out and expected_comp in html_out
        assert expected_e3 in console_out and expected_e3 in html_out
        assert "$0.0060" in console_out and "$0.0060" in html_out

    def test_contamination_breakdown_renders_dash_without_zero_when_all_high_risk(self):
        all_results = {
            "only-high": [
                _make_result(
                    "t_high", "math", 1.0,
                    model_id="only-high",
                    contamination_risk="high",
                    extra={"contamination_adjusted_score": 0.42},
                )
            ]
        }
        ranked = rank_models(all_results)
        assert ranked[0]["contamination_adjusted_score"] is None
        assert ranked[0]["non_contam_count"] == 0

        html = render_html_report(all_results)
        contam_sec = html.split("<section id='contamination'>", 1)[1].split("</section>", 1)[0]
        assert "—<span class='sub-val'>(0)</span>" not in contam_sec
        assert "—(0)" not in contam_sec
        assert "<td class='num score-na'>—</td>" in contam_sec

    def test_mixed_hard_and_none_difficulty_in_console_and_html(self, monkeypatch):
        r_hard = _make_result("t_hard", "coding", 1.0, model_id="m1", difficulty="hard")
        r_none = _make_result("t_none", "coding", 0.0, model_id="m1")
        r_none["task"]["difficulty"] = None
        all_results = {"m1": [r_hard, r_none]}

        stream = StringIO()
        monkeypatch.setattr(reporter, "console", make_console(file=stream))
        reporter.print_report(all_results)
        console_out = stream.getvalue()
        assert "Accuracy by Difficulty" in console_out
        assert "Hard" in console_out
        assert "None" not in console_out

        html = render_html_report(all_results)
        diff_sec = html.split("<section id='difficulty'>", 1)[1].split("</section>", 1)[0]
        assert "Hard" in diff_sec
        assert "None" not in diff_sec
        assert "(1/1)" in diff_sec
