"""Zapis predykcji: tryb sql (baza danych) albo disabled (bez zapisu)."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from asi_project.api.settings import Settings


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    """Jeden wiersz tabeli = jedna predykcja."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    prediction: Mapped[int]
    probability: Mapped[float]
    model_version: Mapped[str] = mapped_column(String(100))


class SqlRepository:
    def __init__(self, database_url: str) -> None:
        self.engine = create_engine(database_url)
        # tworzy tabelę, jeśli jeszcze jej nie ma
        Base.metadata.create_all(self.engine)

    def save(
        self, payload: dict[str, Any], prediction: int, probability: float, model_version: str
    ) -> None:
        record = PredictionRecord(
            payload=payload,
            # model zwraca typy numpy, a baza potrzebuje zwykłych liczb
            prediction=int(prediction),
            probability=float(probability),
            model_version=model_version,
        )
        with Session(self.engine) as session:
            session.add(record)
            session.commit()


class DisabledRepository:
    def save(
        self, payload: dict[str, Any], prediction: int, probability: float, model_version: str
    ) -> None:
        # celowo nic nie zapisujemy
        return None


def create_repository(settings: Settings) -> SqlRepository | DisabledRepository:
    if settings.persistence_mode == "disabled":
        return DisabledRepository()
    return SqlRepository(settings.database_url)
