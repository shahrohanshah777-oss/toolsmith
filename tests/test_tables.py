"""Results tables are generated from result files only."""

from __future__ import annotations

import json
from pathlib import Path

from toolsmith.data.generate import generate_track_a
from toolsmith.eval import cli
from toolsmith.eval.mock_server import serve_in_thread
from toolsmith.report.tables import bfcl_summary, build


def test_tables_from_cli_runs_and_bfcl(tmp_path: Path) -> None:
    data = tmp_path / "a.jsonl"
    data.write_text("".join(c.model_dump_json() + "\n" for c in generate_track_a("dev", 5, 7)))
    server = serve_in_thread()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    root = tmp_path / "baselines"
    try:
        for run in ("trackA_test", "trackA_dev"):
            out = str(root / "mock-model" / run)
            argv = ["--endpoint", url, "--model", "mock", "--track", "A", "--data", str(data),
                    "--out", out, "--meta", '{"gpu": "none"}']  # fmt: skip
            assert cli.main(argv) == 0
    finally:
        server.shutdown()
    cfg = json.loads((root / "mock-model" / "trackA_test" / "config.json").read_text())
    assert cfg["meta"] == {"gpu": "none"}

    bf = root / "mock-model" / "bfcl"
    (bf / "score" / "mock-FC" / "non_live").mkdir(parents=True)
    (bf / "test_ids.json").write_text(json.dumps({"simple_python": ["s_1", "s_2", "s_3", "s_4"]}))
    (bf / "score" / "mock-FC" / "non_live" / "BFCL_v4_simple_python_score.json").write_text(
        json.dumps({"accuracy": 0.75, "correct_count": 3, "total_count": 4})
        + "\n"
        + json.dumps({"id": "s_2", "valid": False})
        + "\n"
    )
    summary = bfcl_summary(bf)
    assert summary is not None and summary["overall"]["estimate"] == 0.75
    assert summary["per_category"]["simple_python"]["n"] == 4

    text = build(root)
    assert "| mock-model | test | 5 |" in text and "| mock-model | dev | 5 |" in text
    assert "Track A test, accuracy by primary behavior" in text
    assert "| mock-model | 75.0 [" in text
