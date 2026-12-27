"""Test logu predykcji."""

import json

from asi_project.api.logs import log_prediction


def test_prediction_is_logged_as_one_json_line(capsys):
    log_prediction(1, 0.75, "model:v0", "sql", 12.3456)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["prediction"] == 1
    assert entry["probability"] == 0.75
    assert entry["model_version"] == "model:v0"
    assert entry["persistence"] == "sql"
    assert entry["duration_ms"] == 12.35
