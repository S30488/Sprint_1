"""Testy zapisu predykcji na tymczasowej bazie SQLite."""

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from asi_project.api.repository import (
    DisabledRepository,
    PredictionRecord,
    SqlRepository,
    create_repository,
)
from asi_project.api.settings import Settings

PAYLOAD = {"Age": 30, "Charge Amount": 1}


@pytest.fixture
def database_path(tmp_path):
    return tmp_path / "test.db"


def make_settings(database_path, mode):
    return Settings(
        _env_file=None,
        api_key="test-key",
        persistence_mode=mode,
        database_url=f"sqlite:///{database_path.as_posix()}",
    )


def read_records(repository):
    with Session(repository.engine) as session:
        return session.scalars(select(PredictionRecord)).all()


def test_sql_mode_saves_prediction(database_path):
    repository = create_repository(make_settings(database_path, "sql"))
    assert isinstance(repository, SqlRepository)

    # typy numpy, bo takie zwraca model
    repository.save(PAYLOAD, np.int64(1), np.float64(0.75), "model:v0")

    records = read_records(repository)
    repository.engine.dispose()
    assert len(records) == 1
    assert records[0].payload == PAYLOAD
    assert records[0].prediction == 1
    assert records[0].probability == 0.75
    assert records[0].model_version == "model:v0"
    assert records[0].created_at is not None


def test_records_survive_restart(database_path):
    settings = make_settings(database_path, "sql")
    first = create_repository(settings)
    first.save(PAYLOAD, 0, 0.1, "model:v0")
    first.engine.dispose()

    # nowy obiekt = ponowne uruchomienie API na tej samej bazie
    second = create_repository(settings)
    second.save(PAYLOAD, 1, 0.9, "model:v0")
    records = read_records(second)
    second.engine.dispose()
    assert [record.prediction for record in records] == [0, 1]


def test_disabled_mode_does_not_save(database_path):
    repository = create_repository(make_settings(database_path, "disabled"))
    assert isinstance(repository, DisabledRepository)

    repository.save(PAYLOAD, 1, 0.75, "model:v0")
    assert not database_path.exists()
