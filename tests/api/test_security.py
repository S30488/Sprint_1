"""Testy tokenu API_KEY na małej aplikacji testowej."""

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from asi_project.api.security import verify_api_key
from asi_project.api.settings import Settings, get_settings


@pytest.fixture
def client():
    app = FastAPI()

    @app.get("/protected", dependencies=[Depends(verify_api_key)])
    def protected():
        return {"status": "ok"}

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, api_key="test-key")
    return TestClient(app)


def test_correct_token_is_accepted(client):
    response = client.get("/protected", headers={"X-API-Key": "test-key"})
    assert response.status_code == 200


def test_missing_token_returns_401(client):
    assert client.get("/protected").status_code == 401


@pytest.mark.parametrize("token", ["zly-token", "", "test-key2", "żółty".encode()])
def test_wrong_token_returns_401(client, token):
    assert client.get("/protected", headers={"X-API-Key": token}).status_code == 401
