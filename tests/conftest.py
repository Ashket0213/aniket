# tests/conftest.py
"""Pytest session isolation so module-level load_dotenv() calls don't leak .env into unrelated unit tests."""

import os
import pytest

_INITIAL_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL")


@pytest.fixture(autouse=True)
def _isolate_embedding_model_env(request, monkeypatch):
    if "test_model_loader.py" in str(request.node.fspath) and _INITIAL_EMBEDDING_MODEL is None:
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("FALLBACK_EMBEDDING_MODEL", raising=False)
