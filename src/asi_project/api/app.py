"""Aplikacja FastAPI usługi predykcji (Sprint 4)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request

from asi_project.api.logs import log_prediction
from asi_project.api.repository import create_repository
from asi_project.api.schemas import HealthResponse, PredictRequest, PredictResponse
from asi_project.api.security import verify_api_key
from asi_project.api.settings import Settings, get_settings
from asi_project.data import normalize_input
from asi_project.model_package import load_model_package


def _resolve_model_version(settings: Settings, metadata: dict[str, Any]) -> str:
    """Ustala wersję modelu: z env (jeśli ustawiona) albo z metadata.json."""
    if settings.model_version and settings.model_version != "unknown":
        return settings.model_version
    return str(metadata.get("model_name") or settings.model_version)


def _predict_positive_proba(model: Any, features_df: pd.DataFrame, positive_class: Any) -> float:
    """Zwraca prawdopodobieństwo klasy pozytywnej (obsługuje sklearn oraz AutoGluon)."""
    if not hasattr(model, "predict_proba"):
        pred = model.predict(features_df)
        val = pred.iloc[0] if hasattr(pred, "iloc") else pred[0]
        return float(val)

    probas = model.predict_proba(features_df)

    # AutoGluon zwraca pandas.DataFrame z kolumnami odpowiadającymi klasom
    if isinstance(probas, pd.DataFrame):
        for candidate in (
            positive_class,
            int(positive_class) if str(positive_class).isdigit() else None,
            str(positive_class),
            1,
            "1",
        ):
            if candidate is not None and candidate in probas.columns:
                return float(probas[candidate].iloc[0])
        return float(probas.iloc[0, -1])

    # scikit-learn zwraca numpy.ndarray o kształcie (n_samples, n_classes)
    classes = list(getattr(model, "classes_", []))
    if classes:
        for candidate in (
            positive_class,
            int(positive_class) if str(positive_class).isdigit() else None,
            str(positive_class),
            1,
            "1",
        ):
            if candidate is not None and candidate in classes:
                idx = classes.index(candidate)
                return float(probas[0][idx])
    return float(probas[0][-1])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Ładuje model i konfiguruje repozytorium dokładnie raz przy starcie aplikacji."""
    settings = get_settings()
    model, metadata = load_model_package(settings.model_dir)
    repository = create_repository(settings)

    app.state.settings = settings
    app.state.model = model
    app.state.metadata = metadata
    app.state.model_version = _resolve_model_version(settings, metadata)
    app.state.repository = repository

    yield

    engine = getattr(repository, "engine", None)
    if engine is not None:
        engine.dispose()


app = FastAPI(title="ASI Prediction API", version="0.1.0", lifespan=lifespan)


@app.get("/healthz", response_model=HealthResponse)
def healthz(request: Request) -> HealthResponse:
    """Endpoint kontrolny — działa bez tokenu API."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    model_loaded = getattr(request.app.state, "model", None) is not None
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model nie został załadowany")

    model_version: str = getattr(request.app.state, "model_version", settings.model_version)
    return HealthResponse(
        status="ok",
        model_version=model_version,
        persistence=settings.persistence_mode,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Wykonuje predykcję dla pojedynczego rekordu, zapisuje wynik i loguje JSON."""
    t_start = time.perf_counter()

    settings: Settings = request.app.state.settings
    model: Any = request.app.state.model
    metadata: dict[str, Any] = request.app.state.metadata
    model_version: str = request.app.state.model_version
    repository = request.app.state.repository

    raw_dict = payload.to_feature_dict()
    df = pd.DataFrame([raw_dict])
    df_norm = normalize_input(df)

    allowed_features = metadata.get("allowed_features", list(raw_dict.keys()))
    X_input = df_norm[allowed_features]

    raw_pred = model.predict(X_input)
    pred_val = raw_pred.iloc[0] if hasattr(raw_pred, "iloc") else raw_pred[0]
    prediction = int(pred_val)

    positive_class = metadata.get("positive_class", 1)
    probability = round(_predict_positive_proba(model, X_input, positive_class), 6)

    repository.save(raw_dict, prediction, probability, model_version)

    duration_ms = (time.perf_counter() - t_start) * 1000.0
    log_prediction(
        prediction=prediction,
        probability=probability,
        model_version=model_version,
        persistence=settings.persistence_mode,
        duration_ms=duration_ms,
    )

    return PredictResponse(
        prediction=prediction,
        probability=probability,
        model_version=model_version,
    )
