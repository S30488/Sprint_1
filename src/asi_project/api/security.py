"""Sprawdzanie tokenu API_KEY."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import APIKeyHeader

from asi_project.api.settings import Settings, get_settings

# auto_error=False: brak nagłówka obsługujemy sami, żeby zawsze zwrócić 401
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    token: Annotated[str | None, Depends(api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    expected = settings.api_key.get_secret_value()
    # compare_digest: czas porównania nie zdradza, ile znaków się zgadza
    if token is None or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Brak lub błędny token API")
