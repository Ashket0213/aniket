# tests/test_model_loader.py
"""Tests for Phase 2.2 model loading, dimension validation, and index provenance."""

from types import SimpleNamespace
import numpy as np
import pytest

from backend.model_loader import (
    ModelStatus,
    check_index_compatibility,
    compute_corpus_hash,
    detect_local_weights,
    load_embedding_model_with_status,
    save_embedding_index,
    validate_embedding_dimensions,
    validate_loaded_model,
)


class _DummyModel:
    def __init__(self, dim: int, arch: str = "BertModel"):
        self._dim = dim
        self._modules = [
            SimpleNamespace(
                auto_model=SimpleNamespace(
                    config=SimpleNamespace(architectures=[arch])
                )
            )
        ]

    def __getitem__(self, idx):
        return self._modules[idx]

    def get_sentence_embedding_dimension(self):
        return self._dim

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, **kwargs):
        arr = np.ones((len(texts), self._dim), dtype=np.float32)
        return arr


def test_detect_local_weights_missing_and_present(tmp_path):
    found, path = detect_local_weights(tmp_path)
    assert found is False
    assert path is None

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fake-weights-header")
    found2, path2 = detect_local_weights(tmp_path)
    assert found2 is True
    assert path2 == weights


def test_validate_loaded_model_dimension_and_arch():
    good = _DummyModel(768, "BertModel")
    ok, dim, arch, err = validate_loaded_model(good, expected_dim=768, expected_arch_substring="Bert")
    assert ok is True
    assert dim == 768
    assert arch == "BertModel"
    assert err is None

    wrong_dim = _DummyModel(384, "BertModel")
    ok2, dim2, _, err2 = validate_loaded_model(wrong_dim, expected_dim=768, expected_arch_substring="Bert")
    assert ok2 is False
    assert dim2 == 384
    assert "Expected embedding dimension 768" in err2

    wrong_arch = _DummyModel(768, "RobertaModel")
    ok3, _, _, err3 = validate_loaded_model(wrong_arch, expected_dim=768, expected_arch_substring="Bert")
    assert ok3 is False
    assert "Expected architecture" in err3


def test_fine_tuned_legalbert_loading_mocked(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"stub")
    monkeypatch.setattr(
        "backend.model_loader.SentenceTransformer",
        lambda name, device="cpu": _DummyModel(768, "BertModel"),
    )
    model, status = load_embedding_model_with_status(legalbert_dir=tmp_path, device="cpu")
    assert model is not None
    assert status.is_fine_tuned_legalbert is True
    assert status.model_source == "local_fine_tuned_legalbert"
    assert status.embedding_dimension == 768
    assert status.fallback_active is False


def test_fallback_model_loading_when_weights_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "backend.model_loader.SentenceTransformer",
        lambda name, device="cpu": _DummyModel(384, "BertModel"),
    )
    model, status = load_embedding_model_with_status(legalbert_dir=tmp_path, device="cpu")
    assert model is not None
    assert status.is_fine_tuned_legalbert is False
    assert status.model_source == "minilm_fallback"
    assert status.embedding_dimension == 384
    assert status.fallback_active is True


def test_tfidf_fallback_when_sentence_transformers_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.model_loader.SentenceTransformer", None)
    model, status = load_embedding_model_with_status(legalbert_dir=tmp_path, device="cpu")
    assert model is None
    assert status.retrieval_backend == "tfidf"
    assert status.model_source == "tfidf_fallback"
    assert status.is_fine_tuned_legalbert is False


def test_embedding_dimension_validation_and_index_reproducibility(tmp_path):
    q = np.ones((768,), dtype=np.float32)
    m_bad = np.ones((5, 384), dtype=np.float32)
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        validate_embedding_dimensions(q, m_bad)

    ids = ["IPC_420", "BNS_318"]
    texts = ["Cheating text", "BNS cheating text"]
    c_hash = compute_corpus_hash(ids, texts)
    status = ModelStatus(
        active_model="test-legalbert",
        model_source="local_fine_tuned_legalbert",
        retrieval_backend="sentence-transformers",
        is_fine_tuned_legalbert=True,
        local_weights_present=True,
        local_weights_path=str(tmp_path / "model.safetensors"),
        embedding_dimension=768,
        architecture="BertModel",
        device="cpu",
        fallback_active=False,
        verified_probe=True,
    )
    emb_path = tmp_path / "embs.npy"
    meta_path = tmp_path / "meta.json"
    save_embedding_index(emb_path, meta_path, np.ones((2, 768), dtype=np.float32), ids, status, c_hash)

    ok, reason = check_index_compatibility(emb_path, meta_path, "test-legalbert", 768, 2, c_hash)
    assert ok is True
    assert reason == "compatible"

    # Model change must invalidate index so embeddings are never mixed
    ok_diff, reason_diff = check_index_compatibility(emb_path, meta_path, "all-MiniLM-L6-v2", 384, 2, c_hash)
    assert ok_diff is False
    assert "mismatch" in reason_diff
