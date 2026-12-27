"""Ustawienia API pobierane ze zmiennych środowiskowych albo z pliku .env."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # extra="ignore": w .env mogą być też inne zmienne, np. WANDB_PROJECT
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # brak wartości domyślnej: bez klucza API ma się nie uruchomić
    api_key: SecretStr = Field(min_length=1)
    persistence_mode: Literal["sql", "disabled"] = "sql"
    database_url: str = "sqlite:///data/predictions.db"
    model_dir: str = "data/06_models/autogluon_medium"
    model_version: str = "unknown"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    # cache: ustawienia czytamy raz, a nie przy każdym requeście
    return Settings()
