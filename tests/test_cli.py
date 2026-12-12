import json
import sys

import pytest

import benchmark.cli as cli
from benchmark.cli import _filter_tasks_by_ids, build_parser


def test_filter_tasks_by_ids_accepts_multiple_task_ids():
    tasks = [
        {"id": "a", "category": "coding"},
        {"id": "b", "category": "coding"},
        {"id": "c", "category": "coding"},
    ]

    assert _filter_tasks_by_ids(tasks, ["a", "c"]) == [tasks[0], tasks[2]]


def test_filter_tasks_by_ids_reports_missing_ids():
    tasks = [{"id": "a", "category": "coding"}]

    with pytest.raises(ValueError, match="Task ID\\(s\\) not found: b, c"):
        _filter_tasks_by_ids(tasks, ["b", "c"])


def test_html_report_flag_parsing_variants():
    parser = build_parser(["coding", "math"])

    default_args = parser.parse_args([])
    assert default_args.html_report is None
    assert default_args.report_from is None

    bare_flag = parser.parse_args(["--html-report"])
    assert bare_flag.html_report is True

    bare_before_other_flag = parser.parse_args(["--html-report", "--allow-code-exec"])
    assert bare_before_other_flag.html_report is True
    assert bare_before_other_flag.allow_code_exec is True

    with_path = parser.parse_args(["--html-report", "out/leaderboard.html"])
    assert with_path.html_report == "out/leaderboard.html"

    with_report_from = parser.parse_args([
        "--report-from", "a.json", "b.jsonl",
        "--html-report", "out/board.html",
    ])
    assert with_report_from.report_from == ["a.json", "b.jsonl"]
    assert with_report_from.html_report == "out/board.html"


def test_cli_report_from_generates_html_offline_without_backend_discovery(tmp_path, monkeypatch):
    saved_json = tmp_path / "results.json"
    saved_json.write_text(
        json.dumps({
            "model-one": [
                {
                    "model_id": "model-one",
                    "backend": "ollama",
                    "task_id": "math_001",
                    "category": "math",
                    "difficulty": "easy",
                    "score": 1.0,
                    "passed": True,
                    "tps": 72.0,
                    "ttft_ms": 50.0,
                    "total_ms": 400.0,
                    "response_preview": "4",
                }
            ],
            "model-two": [
                {
                    "model_id": "model-two",
                    "backend": "ollama",
                    "task_id": "math_001",
                    "category": "math",
                    "difficulty": "easy",
                    "score": 0.0,
                    "passed": False,
                    "tps": 30.0,
                    "ttft_ms": 110.0,
                    "total_ms": 900.0,
                    "response_preview": "5",
                }
            ],
        }),
        encoding="utf-8",
    )
    html_out = tmp_path / "custom" / "leaderboard.html"

    def _fail_discover(*args, **kwargs):
        raise AssertionError("discover_models should not be called for --report-from")

    monkeypatch.setattr(cli, "discover_models", _fail_discover)
    monkeypatch.setattr(
        sys,
        "argv",
        ["llm-bench", "--report-from", str(saved_json), "--html-report", str(html_out)],
    )

    cli.main()

    assert html_out.exists()
    content = html_out.read_text(encoding="utf-8")
    assert "Model Leaderboard" in content
    assert "model-one" in content
    assert "model-two" in content
    assert "results.json" in content
    tbody = content.split("<table id='leaderboard-table'", 1)[1].split("</tbody>", 1)[0]
    assert tbody.index("model-one") < tbody.index("model-two")


def test_cli_report_from_with_pdf_report_chains_html_to_pdf(tmp_path, monkeypatch):
    saved_json = tmp_path / "results.json"
    saved_json.write_text(
        json.dumps([
            {
                "model_id": "model-a",
                "task_id": "t1",
                "category": "math",
                "score": 1.0,
                "passed": True,
            }
        ]),
        encoding="utf-8",
    )
    pdf_calls = []
    monkeypatch.setattr(cli, "save_pdf_report", lambda path: pdf_calls.append(path))
    monkeypatch.setattr(
        sys,
        "argv",
        ["llm-bench", "--report-from", str(saved_json), "--output", str(tmp_path / "out"), "--pdf-report"],
    )

    cli.main()

    assert len(pdf_calls) == 1
    assert pdf_calls[0].exists()
    assert pdf_calls[0].suffix == ".html"


def test_cli_report_from_missing_file_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["llm-bench", "--report-from", str(tmp_path / "does_not_exist.json")],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_cli_report_from_directory_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["llm-bench", "--report-from", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
