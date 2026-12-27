"""Testy integracyjne endpointów /healthz oraz /predict."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sqlalchemy import select
from sqlalchemy.orm import Session

from asi_project.api.app import app
from asi_project.api.repository import PredictionRecord
from asi_project.api.settings import Settings, get_settings
from asi_project.model_package import save_model_package

ALLOWED_FEATURES = [
    "Call Failure",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Age",
    "Complains",
    "Tariff Plan",
    "Status",
]

VALID_PAYLOAD = {
    "Call Failure": 8,
    "Subscription Length": 38,
    "Charge Amount": 0,
    "Seconds of Use": 4370,
    "Frequency of use": 71,
    "Frequency of SMS": 5,
    "Distinct Called Numbers": 17,
    "Age Group": 3,
    "Age": 30,
    "Complains": 0,
    "Tariff Plan": 1,
    "Status": 1,
}


@pytest.fixture
def dummy_package_dir(tmp_path):
    """Zapisuje mały pakiet modelu testowego bez łączenia z W&B."""
    import pandas as pd

    X = pd.DataFrame([VALID_PAYLOAD, {**VALID_PAYLOAD, "Complains": 1}])
    y = [0, 1]
    clf = DummyClassifier(strategy="prior")
    clf.fit(X, y)

    pkg_dir = tmp_path / "test_model"
    save_model_package(
        clf,
        pkg_dir,
        model_name="dummy_test",
        model_type="DummyClassifier",
        allowed_features=ALLOWED_FEATURES,
        target_column="Churn",
        positive_class=1,
        metrics={"f1": 0.5},
        data_fingerprint="test-fp",
    )
    return pkg_dir


def _build_client(monkeypatch, dummy_package_dir, db_path, mode="sql"):
    settings = Settings(
        _env_file=None,
        api_key="test-secret-key",
        persistence_mode=mode,
        database_url=f"sqlite:///{db_path.as_posix()}",
        model_dir=str(dummy_package_dir),
        model_version="dummy_test:v1",
    )
    monkeypatch.setattr("asi_project.api.app.get_settings", lambda: settings)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_healthz_works_without_api_key(monkeypatch, dummy_package_dir, tmp_path):
    db_path = tmp_path / "health.db"
    with _build_client(monkeypatch, dummy_package_dir, db_path, mode="sql") as client:
        res = client.get("/healthz")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_version"] == "dummy_test:v1"
        assert body["persistence"] == "sql"
    app.dependency_overrides.clear()


def test_predict_requires_valid_api_key(monkeypatch, dummy_package_dir, tmp_path):
    db_path = tmp_path / "auth.db"
    with _build_client(monkeypatch, dummy_package_dir, db_path) as client:
        assert client.post("/predict", json=VALID_PAYLOAD).status_code == 401
        assert (
            client.post(
                "/predict",
                json=VALID_PAYLOAD,
                headers={"X-API-Key": "wrong-key"},
            ).status_code
            == 401
        )
    app.dependency_overrides.clear()


def test_predict_invalid_payload_returns_422(monkeypatch, dummy_package_dir, tmp_path):
    db_path = tmp_path / "val.db"
    with _build_client(monkeypatch, dummy_package_dir, db_path) as client:
        res = client.post(
            "/predict",
            json={"Call Failure": "nie-liczba"},
            headers={"X-API-Key": "test-secret-key"},
        )
        assert res.status_code == 422
    app.dependency_overrides.clear()


def test_predict_sql_mode_saves_and_logs(monkeypatch, dummy_package_dir, tmp_path, capsys):
    db_path = tmp_path / "sql_mode.db"
    with _build_client(monkeypatch, dummy_package_dir, db_path, mode="sql") as client:
        res = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": "test-secret-key"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["probability"] <= 1.0
        assert body["model_version"] == "dummy_test:v1"

        # Sprawdzenie zapisu w SQLite
        with Session(app.state.repository.engine) as session:
            records = session.scalars(select(PredictionRecord)).all()
            assert len(records) == 1
            assert records[0].prediction == body["prediction"]
            assert records[0].payload["Call Failure"] == 8

        # Sprawdzenie logu JSON
        log_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert len(log_lines) == 1
        log_entry = json.loads(log_lines[0])
        assert log_entry["event"] == "prediction"
        assert log_entry["model_version"] == "dummy_test:v1"
        assert "test-secret-key" not in json.dumps(log_entry)
    app.dependency_overrides.clear()


def test_predict_disabled_mode_does_not_write_db(monkeypatch, dummy_package_dir, tmp_path):
    db_path = tmp_path / "disabled_mode.db"
    with _build_client(monkeypatch, dummy_package_dir, db_path, mode="disabled") as client:
        res = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": "test-secret-key"},
        )
        assert res.status_code == 200
        assert not db_path.exists()
    app.dependency_overrides.clear()


def test_model_is_loaded_only_once_across_requests(monkeypatch, dummy_package_dir, tmp_path):
    db_path = tmp_path / "once.db"
    load_calls = 0
    orig_loader = __import__(
        "asi_project.model_package", fromlist=["load_model_package"]
    ).load_model_package

    def counted_loader(pkg_dir):
        nonlocal load_calls
        load_calls += 1
        return orig_loader(pkg_dir)

    monkeypatch.setattr("asi_project.api.app.load_model_package", counted_loader)

    with _build_client(monkeypatch, dummy_package_dir, db_path, mode="disabled") as client:
        for _ in range(3):
            res = client.post(
                "/predict",
                json=VALID_PAYLOAD,
                headers={"X-API-Key": "test-secret-key"},
            )
            assert res.status_code == 200

    assert load_calls == 1
    app.dependency_overrides.clear()
