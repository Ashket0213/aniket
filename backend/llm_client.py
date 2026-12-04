# backend/llm_client.py
"""
Shared LLM client factory supporting Google Gemini (OpenAI-compatible endpoint)
and OpenAI API keys via environment variables.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_ENV_MTIME: int | None = None


def _env_mtime() -> int | None:
    try:
        return ENV_PATH.stat().st_mtime_ns
    except OSError:
        return None


def _reload_env_if_changed() -> None:
    """Reload .env only when it changes, so tests/env overrides are not clobbered."""
    global _ENV_MTIME
    current = _env_mtime()
    if current is not None and current != _ENV_MTIME:
        load_dotenv(ENV_PATH, override=True)
        _ENV_MTIME = current


def _sanitize_error(message: str) -> str:
    message = re.sub(r"AIza[0-9A-Za-z_-]+", "[REDACTED]", message)
    message = re.sub(r"sk-[0-9A-Za-z_-]+", "[REDACTED]", message)
    return re.sub(
        r'(api[_-]?key["\']?\s*[:=]\s*["\']?)[^"\'\s,]+',
        r"\1[REDACTED]",
        message,
        flags=re.IGNORECASE,
    )


_reload_env_if_changed()


def get_llm_client() -> tuple[Any | None, str, str | None]:
    """
    Return (client, model_name, provider) based on configured environment keys.
    Does not cache stale keys so tests/env overrides work dynamically.
    """
    _reload_env_if_changed()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if OpenAI is None:
        return None, os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL), None

    if gemini_key:
        client = OpenAI(api_key=gemini_key, base_url=GEMINI_BASE_URL)
        return client, os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL), "gemini"

    if openai_key:
        client = OpenAI(api_key=openai_key)
        return client, os.getenv("LLM_MODEL", DEFAULT_OPENAI_MODEL), "openai"

    return None, os.getenv("LLM_MODEL", DEFAULT_GEMINI_MODEL), None


def check_llm_connectivity(timeout: float = 20.0) -> dict[str, Any]:
    """Perform a minimal, secret-safe live LLM request for diagnostics."""
    client, model, provider = get_llm_client()
    result: dict[str, Any] = {
        "configured": client is not None,
        "provider": provider,
        "model": model,
        "ok": False,
    }
    if client is None:
        result["error"] = "No LLM API key is configured."
        return result

    started = time.monotonic()
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=64,
            temperature=0,
            timeout=timeout,
        )
        choice = completion.choices[0]
        content = (choice.message.content or "").strip()
        result.update(
            ok=True,
            latency_ms=round((time.monotonic() - started) * 1000),
            response=content[:100],
            finish_reason=getattr(choice, "finish_reason", None),
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must report provider errors
        result.update(
            latency_ms=round((time.monotonic() - started) * 1000),
            error=_sanitize_error(f"{type(exc).__name__}: {exc}")[:500],
        )
    return result
