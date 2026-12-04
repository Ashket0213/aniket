# tests/test_retrieval_and_rag.py
"""Tests for Phase 2.5 Hybrid Retrieval and Phase 2.6 Grounded Legal RAG."""

from types import SimpleNamespace
import numpy as np
import pytest

from backend.model_loader import ModelStatus
from backend.rag import _verify_citations_in_output, generate_grounded_rag_response
from backend.retrieval import HybridLegalRetriever, build_statutory_corpus


class _KeywordAwareMockEncoder:
    """Fast deterministic mock SentenceTransformer encoder (zero network calls)."""

    LEGAL_TOPICS = [
        ("cheat", "cheating", "fraud", "deceiv", "deliver", "online", "mobile"),
        ("theft", "steal", "stolen", "snatch", "movable", "dwelling"),
        ("murder", "homicide", "death", "kill", "negligen", "rash", "driving"),
        ("cruelty", "husband", "dowry", "harass", "modesty", "woman"),
        ("trespass", "mischief", "intimidat", "threat", "forger", "trust", "embezzl"),
    ]

    def get_sentence_embedding_dimension(self):
        return 16

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False, **kwargs):
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            matched = False
            for t_idx, kws in enumerate(self.LEGAL_TOPICS):
                score = sum(1.0 for k in kws if k in low)
                if score > 0:
                    vecs[i, t_idx * 3] += score
                    matched = True
            if not matched:
                # Place unmatched queries on an orthogonal out-of-domain axis vs legal docs
                if any(w in low for w in ("earth", "mars", "cake", "weather", "kilometers")):
                    vecs[i, 15] = 1.0
                else:
                    vecs[i, 14] = 1.0
        return vecs


@pytest.fixture()
def hybrid_retriever(tmp_path):
    provisions = build_statutory_corpus()
    retriever = HybridLegalRetriever(
        provisions=provisions,
        emb_path=tmp_path / "provs.npy",
        meta_path=tmp_path / "provs_meta.json",
        ids_path=tmp_path / "provs_ids.txt",
        load_neural_model=False,
        enable_fact_pattern_index=False,
    )
    status = ModelStatus(
        active_model="mock-legalbert",
        model_source="local_fine_tuned_legalbert",
        retrieval_backend="sentence-transformers",
        is_fine_tuned_legalbert=True,
        local_weights_present=True,
        local_weights_path=None,
        embedding_dimension=16,
        architecture="BertModel",
        device="cpu",
        fallback_active=False,
        verified_probe=True,
    )
    retriever.initialize_neural_model(model=_KeywordAwareMockEncoder(), status=status)
    return retriever


def test_bm25_semantic_and_hybrid_modes(hybrid_retriever):
    q = "Whoever commits theft or dishonestly takes movable property"
    bm25_out = hybrid_retriever.retrieve(q, top_k=5, act="Both", mode="bm25")
    sem_out = hybrid_retriever.retrieve(q, top_k=5, act="Both", mode="semantic")
    hyb_out = hybrid_retriever.retrieve(q, top_k=5, act="Both", mode="hybrid")

    for out in (bm25_out, sem_out, hyb_out):
        ids = [r["doc_id"] for r in out["results"]]
        assert len(ids) == len(set(ids))  # no duplicate sections
        assert any(code in ids for code in ("BNS_303", "IPC_379", "BNS_304", "BNS_305"))


def test_act_filtering_and_exact_citation_lookup(hybrid_retriever):
    bns_only = hybrid_retriever.retrieve("Explain BNS Section 318.", top_k=5, act="BNS", mode="hybrid")
    assert all(r["act_short"] == "BNS" for r in bns_only["results"])
    assert bns_only["results"][0]["doc_id"] == "BNS_318"

    ipc_only = hybrid_retriever.retrieve("Explain IPC Section 420.", top_k=5, act="IPC", mode="hybrid")
    assert all(r["act_short"] == "IPC" for r in ipc_only["results"])
    assert ipc_only["results"][0]["doc_id"] == "IPC_420"

    both_xref = hybrid_retriever.retrieve(
        "What is the BNS equivalent of IPC Section 420?", top_k=5, act="Both", mode="hybrid"
    )
    doc_ids = [r["doc_id"] for r in both_xref["results"]]
    assert "IPC_420" in doc_ids
    assert "BNS_318" in doc_ids


def test_empty_and_unsupported_queries(hybrid_retriever):
    with pytest.raises(ValueError, match="empty"):
        hybrid_retriever.retrieve("   ")

    unrelated = hybrid_retriever.retrieve(
        "What is the distance between Earth and Mars in kilometers?",
        top_k=5,
        act="Both",
        mode="hybrid",
        min_semantic_score=0.65,
    )
    assert unrelated["results"] == []
    assert unrelated["retrieval_meta"]["status"] == "no_relevant_sections"


def test_grounded_rag_deterministic_fallback_without_api_key(hybrid_retriever, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    ret = hybrid_retriever.retrieve(
        "I purchased a mobile phone online for 25000, seller never delivered the product",
        top_k=5,
        act="Both",
        mode="hybrid",
    )
    rag = generate_grounded_rag_response(ret["query"], ret)
    assert rag["llm_used"] is False
    assert rag["grounding_status"] == "deterministic_statutory_fallback"
    assert "A. Understanding the Situation" in rag["answer"]
    assert "H. Disclaimer and Limitations" in rag["answer"]
    assert "civil breach of contract or consumer" in rag["answer"].lower()


def test_grounded_rag_with_mocked_llm_and_citation_guard(hybrid_retriever, monkeypatch):
    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                "A. Understanding the Situation\n"
                                "Based on Section 318 of BNS and Section 420 of IPC, dishonest inducement "
                                "must be proved. Also note unrelated fabricated Section 999."
                            )
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr("backend.rag.get_llm_client", lambda: (fake_client, "mock-gemini", "gemini"))

    ret = hybrid_retriever.retrieve("Explain IPC Section 420.", top_k=5, act="Both", mode="hybrid")
    rag = generate_grounded_rag_response(ret["query"], ret)
    assert rag["llm_used"] is True
    assert "999" in rag["unverified_citations_detected"]
    assert rag["grounding_status"] == "llm_grounded_with_citation_warning"
    assert "Grounding Verification Notice" in rag["answer"]

    assert _verify_citations_in_output("Section 420 and Section 318 apply.", ret["results"]) == []
