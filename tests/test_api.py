# tests/test_api.py
"""Integration tests for LawBot 2.0 Phase 2 FastAPI endpoints."""

from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from backend.model_loader import ModelStatus
from backend.retrieval import HybridLegalRetriever, build_statutory_corpus


class _StubEncoder:
    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, **kwargs):
        import numpy as np

        arr = np.full((len(texts), 8), 0.1, dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            if "cheat" in low or "420" in low or "318" in low:
                arr[i, 0] = 2.0
            if "theft" in low or "379" in low or "303" in low:
                arr[i, 1] = 2.0
            if "murder" in low or "302" in low or "103" in low:
                arr[i, 2] = 2.0
        return arr


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provs = build_statutory_corpus()
    retriever = HybridLegalRetriever(
        provisions=provs,
        emb_path=tmp_path / "provs.npy",
        meta_path=tmp_path / "provs_meta.json",
        ids_path=tmp_path / "provs_ids.txt",
        load_neural_model=False,
        enable_fact_pattern_index=False,
    )
    status = ModelStatus(
        active_model="sentence-transformers/all-MiniLM-L6-v2",
        model_source="minilm_fallback",
        retrieval_backend="sentence-transformers",
        is_fine_tuned_legalbert=False,
        local_weights_present=False,
        local_weights_path=None,
        embedding_dimension=8,
        architecture="BertModel",
        device="cpu",
        fallback_active=True,
        fallback_reason="Test fallback mode",
        verified_probe=True,
    )
    retriever.initialize_neural_model(model=_StubEncoder(), status=status)

    monkeypatch.setattr(main_mod, "RETRIEVER", retriever)
    monkeypatch.setattr(main_mod, "get_retriever", lambda: retriever)
    return TestClient(main_mod.app)


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["bns_sections_loaded"] == 358
    assert body["provisions_loaded"] == 403
    assert body["is_fine_tuned_legalbert"] is False


def test_legal_query_ipc_bns_and_missing_key(client):
    res = client.post("/legal/query", json={"query": "Explain IPC Section 420.", "act": "Both"})
    assert res.status_code == 200
    data = res.json()
    assert data["llm_used"] is False
    assert data["grounding_status"] == "deterministic_statutory_fallback"
    doc_ids = [r["doc_id"] for r in data["references"]]
    assert "IPC_420" in doc_ids
    assert "BNS_318" in doc_ids


def test_legal_query_validation_and_empty_error(client):
    res_empty = client.post("/legal/query", json={"query": "   "})
    assert res_empty.status_code == 400

    res_bad_act = client.post("/legal/query", json={"query": "theft", "act": "INVALID"})
    assert res_bad_act.status_code == 422


def test_section_and_cross_reference_endpoints(client):
    list_res = client.get("/legal/sections?act=BNS&search=snatching")
    assert list_res.status_code == 200
    assert list_res.json()["total"] >= 1
    assert any(s["section_number"] == "304" for s in list_res.json()["sections"])

    sec_ipc = client.get("/legal/sections/ipc/420")
    assert sec_ipc.status_code == 200
    assert sec_ipc.json()["cross_reference"]["bns_sections"] == ["318(4)"]

    sec_bns = client.get("/legal/bns/318")
    assert sec_bns.status_code == 200
    assert sec_bns.json()["section_title"] == "Cheating"
    assert len(sec_bns.json()["ipc_cross_references"]) >= 1

    xref_res = client.get("/legal/cross-reference/304A")
    assert xref_res.status_code == 200
    assert "106(1)" in xref_res.json()["bns_sections"]

    assert client.get("/legal/sections/unknown/100").status_code == 400
    assert client.get("/legal/bns/999").status_code == 404
    assert client.get("/legal/cross-reference/9999").status_code == 404


def test_evaluation_data_and_document_error_handling(client):
    eval_res = client.get("/evaluation/data")
    assert eval_res.status_code == 200
    assert "evaluation_metrics" in eval_res.json()

    bad_upload = client.post(
        "/documents/analyze",
        files={"file": ("unsupported.exe", b"MZhello", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    empty_pdf = client.post(
        "/documents/analyze",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_pdf.status_code == 400
