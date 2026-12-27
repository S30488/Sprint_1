"""Log predykcji: jedna linia JSON na każdą predykcję."""

import json
from datetime import UTC, datetime


def log_prediction(
    prediction: int,
    probability: float,
    model_version: str,
    persistence: str,
    duration_ms: float,
) -> None:
    # nie logujemy API_KEY ani danych klienta
    entry = {
        "severity": "INFO",
        "event": "prediction",
        "timestamp": datetime.now(UTC).isoformat(),
        "prediction": int(prediction),
        "probability": round(float(probability), 4),
        "model_version": model_version,
        "persistence": persistence,
        "duration_ms": round(float(duration_ms), 2),
    }
    # flush: linia od razu trafia do logów kontenera
    print(json.dumps(entry, ensure_ascii=False), flush=True)
