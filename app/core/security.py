from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from app.core.config import get_settings

settings = get_settings()
api_key_header = APIKeyHeader(name=settings.api_key_name, auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    """FastAPI dependency — validates the X-API-Key header."""
    if not api_key or api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key. Pass your key in the X-API-Key header.",
        )
    return api_key
