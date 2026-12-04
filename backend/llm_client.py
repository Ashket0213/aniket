# backend/llm_client.py
"""
Shared LLM client factory supporting Google Gemini (OpenAI-compatible endpoint)
and OpenAI API keys via environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None


load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)


def get_llm_client() -> tuple[Any | None, str, str | None]:
    """
    Return (client, model_name, provider) based on configured environment keys.
    Does not cache stale keys so tests/env overrides work dynamically.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if OpenAI is None:
        return None, os.getenv("LLM_MODEL", "gemini-2.0-flash"), None

    if gemini_key:
        client = OpenAI(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        return client, os.getenv("LLM_MODEL", "gemini-2.0-flash"), "gemini"

    if openai_key:
        client = OpenAI(api_key=openai_key)
        return client, os.getenv("LLM_MODEL", "gpt-4o-mini"), "openai"

    return None, os.getenv("LLM_MODEL", "gemini-2.0-flash"), None
