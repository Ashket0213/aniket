# backend/retrieval.py
"""
Modular Hybrid Legal Retrieval Engine for LawBot 2.0.
Combines dense semantic retrieval (LegalBERT / MiniLM fallback), BM25 keyword
search, colloquial fact-pattern projection (via IPC<->BNS cross-reference),
Reciprocal Rank Fusion (RRF), optional cross-encoder reranking, and TF-IDF
fallback across Indian Penal Code (IPC) and Bharatiya Nyaya Sanhita (BNS), 2023.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

from backend.bns_sections import get_all_bns_sections
from backend.cross_reference import (
    get_cross_reference_by_ipc,
    get_cross_references_by_bns,
    normalize_ipc_section_number,
)
from backend.legal_sections import IPC_SECTIONS
from backend.model_loader import (
    ModelStatus,
    check_index_compatibility,
    compute_corpus_hash,
    load_embedding_model_with_status,
    save_embedding_index,
    validate_embedding_dimensions,
)

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover - optional fallback to pure-python BM25
    BM25Okapi = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
except Exception:  # pragma: no cover
    TfidfVectorizer = None
    sklearn_cosine_similarity = None


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROVISIONS_EMB_PATH = DATA_DIR / "provisions_embs.npy"
PROVISIONS_META_PATH = DATA_DIR / "provisions_index_meta.json"
PROVISIONS_IDS_PATH = DATA_DIR / "provisions_ids.txt"

FACT_CSV_PATH = DATA_DIR / "sections_clean.csv"
FACT_EMB_PATH = DATA_DIR / "section_embs.npy"
FACT_META_PATH = DATA_DIR / "section_embs_meta.json"
FACT_IDS_PATH = DATA_DIR / "section_embs_ids.txt"

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "what", "which", "who", "whom", "whose",
    "can", "could", "should", "would", "shall", "may", "might", "do", "does",
    "did", "how", "when", "where", "why", "this", "these", "those", "if",
    "about", "under", "into", "between", "section", "sections", "act", "law",
    "explain", "tell", "me", "someone", "person", "committed", "happens",
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def cosine_sim_matrix(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and 2D matrix."""
    validate_embedding_dimensions(query_vec, matrix)
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    m_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    m_norm = matrix / m_norms
    return np.dot(m_norm, q_norm)


def preprocess_query(query: str) -> str:
    """Clean and normalize user query text while preserving section identifiers."""
    if not query or not isinstance(query, str):
        return ""
    return re.sub(r"\s+", " ", query).strip()


def tokenize_legal_text(text: str) -> list[str]:
    """Tokenize text for BM25 keyword retrieval, preserving section numbers."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())]


@dataclass
class QueryAnalysis:
    """Parsed act mentions, explicit section citations, and query intent."""

    cleaned_query: str
    requested_acts: list[str]
    explicit_ipc_sections: list[str]
    explicit_bns_sections: list[str]
    unqualified_sections: list[str]
    intent: str  # 'cross_reference', 'comparison', 'section_lookup', 'scenario'


def analyze_query(query: str) -> QueryAnalysis:
    """Extract act references, explicit section numbers, and user intent."""
    cleaned = preprocess_query(query)
    lower = cleaned.lower()

    mentions_ipc = bool(re.search(r"\bipc\b|indian\s+penal\s+code", lower))
    mentions_bns = bool(
        re.search(r"\bbns\b|bharatiya\s+nyaya\s+sanhita", lower)
    )

    requested_acts: list[str] = []
    if mentions_ipc:
        requested_acts.append("IPC")
    if mentions_bns:
        requested_acts.append("BNS")

    explicit_ipc: list[str] = []
    for m in re.finditer(
        r"\b(?:ipc|indian\s+penal\s+code)\s*(?:sec(?:tion)?\.?\s*)?(\d+[a-z]?)\b",
        cleaned,
        re.IGNORECASE,
    ):
        sec = m.group(1).upper()
        if sec not in explicit_ipc:
            explicit_ipc.append(sec)

    explicit_bns: list[str] = []
    for m in re.finditer(
        r"\b(?:bns|bharatiya\s+nyaya\s+sanhita)\s*(?:sec(?:tion)?\.?\s*)?(\d+[a-z]?)\b",
        cleaned,
        re.IGNORECASE,
    ):
        sec = m.group(1).upper()
        if sec not in explicit_bns:
            explicit_bns.append(sec)

    for m in re.finditer(r"\bIPC_(\d+[A-Z]?)\b", cleaned, re.IGNORECASE):
        sec = m.group(1).upper()
        if sec not in explicit_ipc:
            explicit_ipc.append(sec)
    for m in re.finditer(r"\bBNS_(\d+[A-Z]?)\b", cleaned, re.IGNORECASE):
        sec = m.group(1).upper()
        if sec not in explicit_bns:
            explicit_bns.append(sec)

    unqualified: list[str] = []
    for m in re.finditer(r"\bsec(?:tion)?\.?\s+(\d+[a-z]?)\b", cleaned, re.IGNORECASE):
        sec = m.group(1).upper()
        if sec not in explicit_ipc and sec not in explicit_bns and sec not in unqualified:
            unqualified.append(sec)

    is_cross_ref = bool(
        re.search(
            r"\b(equivalent|corresponding|replaced\s+by|corresponds?\s+to|new\s+section|old\s+section|cross[- ]?reference|mapping|instead\s+of)\b",
            lower,
        )
    )
    is_comparison = bool(
        re.search(r"\b(difference|compare|comparison|versus|vs\.?|changes?\s+between)\b", lower)
    )

    if is_cross_ref and (explicit_ipc or explicit_bns or unqualified or (mentions_ipc and mentions_bns)):
        intent = "cross_reference"
    elif is_comparison and (mentions_ipc or mentions_bns):
        intent = "comparison"
    elif explicit_ipc or explicit_bns or unqualified:
        intent = "section_lookup"
    else:
        intent = "scenario"

    return QueryAnalysis(
        cleaned_query=cleaned,
        requested_acts=requested_acts,
        explicit_ipc_sections=explicit_ipc,
        explicit_bns_sections=explicit_bns,
        unqualified_sections=unqualified,
        intent=intent,
    )


class _PurePythonBM25:
    """Lightweight BM25Okapi fallback if rank_bm25 is not installed."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        df: dict[str, int] = {}
        for doc in corpus_tokens:
            self.doc_lens.append(len(doc))
            freqs: dict[str, int] = {}
            for tok in doc:
                freqs[tok] = freqs.get(tok, 0) + 1
            self.doc_freqs.append(freqs)
            for tok in freqs:
                df[tok] = df.get(tok, 0) + 1
        self.avgdl = sum(self.doc_lens) / max(self.corpus_size, 1)
        self.idf = {
            tok: math.log((self.corpus_size - count + 0.5) / (count + 0.5) + 1.0)
            for tok, count in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
            s = 0.0
            for tok in query_tokens:
                if tok not in freqs or tok not in self.idf:
                    continue
                tf = freqs[tok]
                s += self.idf[tok] * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[idx] = s
        return scores


def load_clean_fact_patterns(csv_path: Path = FACT_CSV_PATH) -> pd.DataFrame | None:
    """Load the cleaned IPC fact-pattern corpus if available."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path, dtype=str)
    if "section" not in df.columns or "text" not in df.columns:
        return None
    cleaned = df[["section", "text"]].copy()
    cleaned["section"] = cleaned["section"].fillna("").astype(str).str.strip()
    cleaned["text"] = cleaned["text"].fillna("").astype(str).str.strip()
    cleaned = cleaned[
        ~cleaned["section"].str.lower().isin({"section_id", "section", ""})
        & ~cleaned["text"].str.lower().isin({"query_text", "queries", ""})
    ].reset_index(drop=True)
    # Normalize IP_326 -> IPC_326 in-memory while keeping CSV untouched
    cleaned["section"] = cleaned["section"].replace({"IP_326": "IPC_326"})
    return cleaned


def build_statutory_corpus() -> list[dict[str, Any]]:
    """
    Build the unified statutory corpus combining IPC (45 unique provisions)
    and BNS 2023 (358 provisions), preserving original statutory text and metadata.
    """
    provisions: list[dict[str, Any]] = []
    seen_ipc_nums: set[str] = set()

    for key, info in IPC_SECTIONS.items():
        if key == "IP_326":
            continue
        sec_num = str(info["section"]).strip()
        if sec_num in seen_ipc_nums:
            continue
        seen_ipc_nums.add(sec_num)

        title = info.get("title") or f"Section {sec_num}"
        legal_text = info.get("legal_text") or ""
        search_text = f"Indian Penal Code IPC Section {sec_num} {title}. {legal_text}".strip()

        provisions.append({
            "doc_id": f"IPC_{sec_num}",
            "act": "Indian Penal Code",
            "act_short": "IPC",
            "act_year": 1860,
            "section_code": f"IPC_{sec_num}",
            "section_number": sec_num,
            "title": title,
            "chapter_number": None,
            "chapter_title": None,
            "legal_text": legal_text,
            "offence_category": "Indian Penal Code Provision",
            "punishment": None,
            "keywords": [],
            "source_url": "https://www.indiacode.nic.in/handle/123456789/2263",
            "effective_date": "1862-01-01",
            "historical_note": (
                "IPC 1860 was repealed by BNS Section 358 effective 1 July 2024, "
                "but continues to apply to offences committed before 1 July 2024."
            ),
            "search_text": search_text,
        })

    for bns in get_all_bns_sections():
        sec_num = str(bns["section_number"]).strip()
        title = bns.get("section_title") or f"Section {sec_num}"
        legal_text = bns.get("full_statutory_text") or ""
        kw_str = ", ".join(bns.get("keywords") or [])
        search_text = (
            f"Bharatiya Nyaya Sanhita BNS 2023 Section {sec_num} {title}. "
            f"Chapter {bns.get('chapter_number')} {bns.get('chapter_title')}. "
            f"{legal_text} Keywords: {kw_str}"
        ).strip()

        provisions.append({
            "doc_id": f"BNS_{sec_num}",
            "act": "Bharatiya Nyaya Sanhita, 2023",
            "act_short": "BNS",
            "act_year": 2023,
            "section_code": f"BNS_{sec_num}",
            "section_number": sec_num,
            "title": title,
            "chapter_number": bns.get("chapter_number"),
            "chapter_title": bns.get("chapter_title"),
            "legal_text": legal_text,
            "offence_category": bns.get("offence_category"),
            "punishment": bns.get("punishment"),
            "keywords": bns.get("keywords") or [],
            "source_url": bns.get("source_url"),
            "effective_date": bns.get("effective_date"),
            "historical_note": (
                "In force from 1 July 2024; applies to offences committed on or after 1 July 2024."
            ),
            "search_text": search_text,
        })

    return provisions


class HybridLegalRetriever:
    """
    Modular hybrid retriever over IPC and BNS statutory provisions.
    Supports:
      - Dense Semantic Search over statutory texts (fine-tuned LegalBERT or MiniLM fallback)
      - BM25 Keyword Search over statutory texts
      - Fact-Pattern Semantic Bridge (projects colloquial IPC fact-pattern matches to IPC + BNS)
      - Reciprocal Rank Fusion (RRF)
      - Optional Cross-Encoder Reranking
      - TF-IDF Fallback
      - Act filtering ('IPC', 'BNS', 'Both')
    """

    def __init__(
        self,
        provisions: list[dict[str, Any]] | None = None,
        emb_path: Path = PROVISIONS_EMB_PATH,
        meta_path: Path = PROVISIONS_META_PATH,
        ids_path: Path = PROVISIONS_IDS_PATH,
        load_neural_model: bool = True,
        enable_fact_pattern_index: bool = True,
    ) -> None:
        self.provisions = provisions if provisions is not None else build_statutory_corpus()
        self.doc_ids = [p["doc_id"] for p in self.provisions]
        self.doc_texts = [p["search_text"] for p in self.provisions]
        self.doc_index_by_id = {p["doc_id"]: idx for idx, p in enumerate(self.provisions)}
        self.corpus_hash = compute_corpus_hash(self.doc_ids, self.doc_texts)

        self.emb_path = emb_path
        self.meta_path = meta_path
        self.ids_path = ids_path

        self.enable_fact_pattern_index = enable_fact_pattern_index
        self.fact_df: pd.DataFrame | None = (
            load_clean_fact_patterns() if enable_fact_pattern_index else None
        )
        self.fact_embs: np.ndarray | None = None
        self.fact_ids: list[str] = (
            self.fact_df["section"].tolist() if self.fact_df is not None else []
        )
        self.fact_texts: list[str] = (
            self.fact_df["text"].tolist() if self.fact_df is not None else []
        )
        self.fact_corpus_hash: str | None = (
            compute_corpus_hash(self.fact_ids, self.fact_texts)
            if self.fact_df is not None
            else None
        )
        self.fact_index_compatibility: str = "disabled"

        self.model = None
        self.model_status = ModelStatus(
            active_model=None,
            model_source="uninitialized",
            retrieval_backend="tfidf",
            is_fine_tuned_legalbert=False,
            local_weights_present=False,
            local_weights_path=None,
            embedding_dimension=None,
            architecture=None,
            device="cpu",
            fallback_active=True,
            fallback_reason="Model loading skipped or not yet initialized",
            verified_probe=False,
        )
        self.embeddings: np.ndarray | None = None
        self.index_compatibility: str = "not_checked"

        self.bm25 = None
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.cross_encoder = None
        self._lock = Lock()

        self._build_bm25_index()
        self._build_tfidf_index()

        if load_neural_model:
            self.initialize_neural_model()

    def _build_bm25_index(self) -> None:
        tokenized = [tokenize_legal_text(t) for t in self.doc_texts]
        if BM25Okapi is not None:
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = _PurePythonBM25(tokenized)

    def _build_tfidf_index(self) -> None:
        if TfidfVectorizer is None:
            return
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            stop_words="english",
        )
        self.tfidf_matrix = vec.fit_transform(self.doc_texts)
        self.tfidf_vectorizer = vec

    def initialize_neural_model(self, model=None, status: ModelStatus | None = None) -> None:
        """Load (or attach) the embedding model and validate/build indexes."""
        if model is not None and status is not None:
            self.model = model
            self.model_status = status
        else:
            self.model, self.model_status = load_embedding_model_with_status()

        if self.model is not None and self.model_status.retrieval_backend == "sentence-transformers":
            self.ensure_provision_embeddings()
            if self.enable_fact_pattern_index and self.fact_df is not None:
                self.ensure_fact_pattern_embeddings()
        else:
            self.embeddings = None
            self.fact_embs = None
            self.index_compatibility = "tfidf_fallback"
            self.fact_index_compatibility = "tfidf_fallback" if self.fact_df is not None else "disabled"

    def ensure_provision_embeddings(self, force_rebuild: bool = False) -> None:
        """Load cached statutory embeddings if model-compatible, else recompute cleanly."""
        if self.model is None:
            return

        with self._lock:
            if not force_rebuild and self.embeddings is not None:
                return

            if not force_rebuild:
                compat, reason = check_index_compatibility(
                    self.emb_path,
                    self.meta_path,
                    expected_model=self.model_status.active_model,
                    expected_dim=self.model_status.embedding_dimension,
                    expected_count=len(self.provisions),
                    expected_corpus_hash=self.corpus_hash,
                )
                if compat:
                    arr = np.load(self.emb_path)
                    self.embeddings = np.asarray(arr, dtype=np.float32)
                    self.index_compatibility = f"cached_compatible ({self.model_status.active_model})"
                    print(
                        f"[retrieval] Loaded compatible provision embeddings "
                        f"shape={self.embeddings.shape} for {self.model_status.active_model}."
                    )
                    return
                print(f"[retrieval] Rebuilding provision embeddings ({reason})...")

            embs = self.model.encode(
                self.doc_texts,
                batch_size=32,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            )
            self.embeddings = np.asarray(embs, dtype=np.float32)
            save_embedding_index(
                self.emb_path,
                self.meta_path,
                self.embeddings,
                self.doc_ids,
                self.model_status,
                self.corpus_hash,
                ids_path=self.ids_path,
            )
            self.index_compatibility = f"rebuilt ({self.model_status.active_model})"
            print(
                f"[retrieval] Built & saved provision embeddings "
                f"shape={self.embeddings.shape} -> {self.emb_path.name}"
            )

    def ensure_fact_pattern_embeddings(self, force_rebuild: bool = False) -> None:
        """
        Validate or build model-bound embeddings for sections_clean.csv.
        If an existing section_embs.npy lacks metadata or came from a different model,
        it is rebuilt rather than mixing incompatible model embeddings.
        """
        if self.model is None or self.fact_df is None or self.fact_corpus_hash is None:
            return

        with self._lock:
            if not force_rebuild and self.fact_embs is not None:
                return

            if not force_rebuild:
                compat, reason = check_index_compatibility(
                    FACT_EMB_PATH,
                    FACT_META_PATH,
                    expected_model=self.model_status.active_model,
                    expected_dim=self.model_status.embedding_dimension,
                    expected_count=len(self.fact_texts),
                    expected_corpus_hash=self.fact_corpus_hash,
                )
                if compat:
                    self.fact_embs = np.asarray(np.load(FACT_EMB_PATH), dtype=np.float32)
                    self.fact_index_compatibility = f"cached_compatible ({self.model_status.active_model})"
                    print(
                        f"[retrieval] Loaded compatible fact-pattern embeddings "
                        f"shape={self.fact_embs.shape}."
                    )
                    return
                print(f"[retrieval] Rebuilding fact-pattern embeddings ({reason})...")

            embs = self.model.encode(
                self.fact_texts,
                batch_size=64,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,
            )
            self.fact_embs = np.asarray(embs, dtype=np.float32)
            save_embedding_index(
                FACT_EMB_PATH,
                FACT_META_PATH,
                self.fact_embs,
                self.fact_ids,
                self.model_status,
                self.fact_corpus_hash,
                ids_path=FACT_IDS_PATH,
            )
            self.fact_index_compatibility = f"rebuilt ({self.model_status.active_model})"
            print(
                f"[retrieval] Built & saved fact-pattern embeddings "
                f"shape={self.fact_embs.shape} -> {FACT_EMB_PATH.name}"
            )

    def _get_cross_encoder(self):
        """Optionally load a local/configured CrossEncoder reranker when explicitly enabled."""
        if not _env_bool("ENABLE_CROSS_ENCODER", False):
            return None
        if self.cross_encoder is not None:
            return self.cross_encoder
        ce_model = os.getenv("CROSS_ENCODER_MODEL", "").strip()
        if not ce_model:
            return None
        try:
            from sentence_transformers import CrossEncoder

            self.cross_encoder = CrossEncoder(ce_model, device=self.model_status.device)
            return self.cross_encoder
        except Exception as exc:
            print(f"[retrieval] CrossEncoder unavailable ({exc}); skipping rerank.")
            return None

    def _allowed_indices(self, act_filter: str) -> set[int]:
        norm = (act_filter or "Both").strip().upper()
        if norm in ("IPC", "INDIAN PENAL CODE"):
            return {i for i, p in enumerate(self.provisions) if p["act_short"] == "IPC"}
        if norm in ("BNS", "BHARATIYA NYAYA SANHITA", "BNS 2023"):
            return {i for i, p in enumerate(self.provisions) if p["act_short"] == "BNS"}
        return set(range(len(self.provisions)))

    def _semantic_scores(self, query: str) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Return (provision_sem_scores, query_emb_or_None, backend)."""
        if (
            self.model is not None
            and self.model_status.retrieval_backend == "sentence-transformers"
            and self.embeddings is not None
        ):
            q_emb = self.model.encode(
                [query],
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
            return cosine_sim_matrix(q_emb, self.embeddings), q_emb, "sentence-transformers"

        if self.tfidf_vectorizer is not None and self.tfidf_matrix is not None:
            q_vec = self.tfidf_vectorizer.transform([query])
            sims = sklearn_cosine_similarity(q_vec, self.tfidf_matrix)[0]
            return sims, None, "tfidf"

        return np.zeros(len(self.provisions), dtype=np.float64), None, "none"

    def _fact_pattern_projection(
        self,
        q_emb: np.ndarray | None,
        allowed_idx: set[int],
        min_fact_score: float = 0.55,
    ) -> tuple[dict[int, int], dict[int, float], dict[int, str]]:
        """
        Match colloquial user scenarios against 23,981 real-world fact patterns
        and symmetrically project top IPC section matches onto both the IPC
        provision and its verified BNS counterpart(s) via cross-reference.
        Returns (rank_map, best_score_map, matched_snippet_map) keyed by provision index.
        """
        if q_emb is None or self.fact_embs is None or not self.fact_ids:
            return {}, {}, {}

        sims = cosine_sim_matrix(q_emb, self.fact_embs)
        sorted_fact_idx = np.argsort(-sims)

        per_ipc_score: dict[str, float] = {}
        per_ipc_snippet: dict[str, str] = {}
        for f_idx in sorted_fact_idx[:200]:
            score = float(sims[f_idx])
            if score < min_fact_score:
                break
            ipc_code = self.fact_ids[f_idx]
            if ipc_code not in per_ipc_score:
                per_ipc_score[ipc_code] = score
                per_ipc_snippet[ipc_code] = self.fact_texts[f_idx]
            if len(per_ipc_score) >= 15:
                break

        if not per_ipc_score:
            return {}, {}, {}

        prov_scores: dict[int, float] = {}
        prov_snippets: dict[int, str] = {}
        for ipc_code, score in per_ipc_score.items():
            snippet = per_ipc_snippet[ipc_code]
            ipc_idx = self.doc_index_by_id.get(ipc_code)
            if ipc_idx is not None and ipc_idx in allowed_idx:
                if score > prov_scores.get(ipc_idx, 0.0):
                    prov_scores[ipc_idx] = score
                    prov_snippets[ipc_idx] = snippet

            # Project symmetrically to verified BNS counterpart(s)
            ipc_num = normalize_ipc_section_number(ipc_code)
            xref = get_cross_reference_by_ipc(ipc_num)
            if xref:
                for bns_base in xref.get("bns_base_sections", []):
                    bns_idx = self.doc_index_by_id.get(f"BNS_{bns_base}")
                    if bns_idx is not None and bns_idx in allowed_idx:
                        if score > prov_scores.get(bns_idx, 0.0):
                            prov_scores[bns_idx] = score
                            prov_snippets[bns_idx] = snippet

        ranked_provs = sorted(prov_scores.items(), key=lambda x: x[1], reverse=True)
        rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(ranked_provs)}
        return rank_map, prov_scores, prov_snippets

    def _bm25_scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            return np.zeros(len(self.provisions), dtype=np.float64)
        tokens = tokenize_legal_text(query)
        if not tokens:
            return np.zeros(len(self.provisions), dtype=np.float64)
        return np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)

    def _exact_citation_matches(
        self, analysis: QueryAnalysis, allowed_idx: set[int]
    ) -> dict[int, float]:
        """Identify exact section citations mentioned in the query."""
        matches: dict[int, float] = {}

        def add_doc(doc_id: str, boost: float = 1.0) -> None:
            idx = self.doc_index_by_id.get(doc_id)
            if idx is not None and idx in allowed_idx:
                matches[idx] = max(matches.get(idx, 0.0), boost)

        for sec in analysis.explicit_ipc_sections:
            add_doc(f"IPC_{sec}", 1.0)
            xref = get_cross_reference_by_ipc(sec)
            if xref:
                for bns_base in xref.get("bns_base_sections", []) + xref.get("related_bns_sections", []):
                    add_doc(f"BNS_{bns_base}", 0.90)

        for sec in analysis.explicit_bns_sections:
            add_doc(f"BNS_{sec}", 1.0)
            for xref in get_cross_references_by_bns(sec):
                add_doc(f"IPC_{xref['ipc_section']}", 0.90)

        for sec in analysis.unqualified_sections:
            if not analysis.requested_acts or "BNS" in analysis.requested_acts:
                add_doc(f"BNS_{sec}", 0.95)
            if not analysis.requested_acts or "IPC" in analysis.requested_acts:
                add_doc(f"IPC_{sec}", 0.95)

        return matches

    def _attach_cross_reference(self, prov: dict[str, Any]) -> dict[str, Any] | None:
        if prov["act_short"] == "IPC":
            xref = get_cross_reference_by_ipc(prov["section_number"])
            if not xref:
                return None
            return {
                "direction": "IPC_to_BNS",
                "ipc_section": xref["ipc_section"],
                "bns_sections": xref["bns_sections"],
                "related_bns_sections": xref.get("related_bns_sections", []),
                "relationship_type": xref["relationship_type"],
                "explanation": xref["explanation"],
                "historical_note": xref.get("historical_note"),
                "bns_details": xref.get("bns_details", []),
                "official_source": xref["official_source"],
                "verification_status": xref["verification_status"],
            }

        xrefs = get_cross_references_by_bns(prov["section_number"])
        if not xrefs:
            return None
        return {
            "direction": "BNS_to_IPC",
            "bns_section": prov["section_number"],
            "mapped_ipc_sections": [
                {
                    "ipc_section": x["ipc_section"],
                    "ipc_title": x.get("ipc_title"),
                    "bns_sections": x["bns_sections"],
                    "relationship_type": x["relationship_type"],
                    "explanation": x["explanation"],
                    "verification_status": x["verification_status"],
                }
                for x in xrefs
            ],
            "repeal_and_savings": xrefs[0].get("repeal_and_savings"),
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        act: str = "Both",
        mode: str = "hybrid",
        semantic_weight: float | None = None,
        bm25_weight: float | None = None,
        fact_pattern_weight: float | None = None,
        min_semantic_score: float | None = None,
        rrf_k: int | None = None,
    ) -> dict[str, Any]:
        """
        Execute retrieval over IPC/BNS statutory provisions.
        mode: 'hybrid' | 'semantic' | 'bm25'
        act: 'IPC' | 'BNS' | 'Both'
        """
        cleaned = preprocess_query(query)
        if not cleaned:
            raise ValueError("Query cannot be empty.")

        k = max(1, top_k if top_k is not None else _env_int("TOP_K", 5))
        w_sem = semantic_weight if semantic_weight is not None else _env_float("SEMANTIC_WEIGHT", 1.0)
        w_bm25 = bm25_weight if bm25_weight is not None else _env_float("BM25_WEIGHT", 1.0)
        w_fact = fact_pattern_weight if fact_pattern_weight is not None else _env_float("FACT_PATTERN_WEIGHT", 0.9)
        k_rrf = rrf_k if rrf_k is not None else _env_int("RRF_K", 60)

        analysis = analyze_query(cleaned)
        allowed_idx = self._allowed_indices(act)

        sem_scores, q_emb, sem_backend = self._semantic_scores(cleaned)
        bm25_scores = self._bm25_scores(cleaned)
        fact_ranks, fact_scores, fact_snippets = (
            self._fact_pattern_projection(q_emb, allowed_idx)
            if (mode == "hybrid" and w_fact > 0 and self.enable_fact_pattern_index)
            else ({}, {}, {})
        )

        if min_semantic_score is None:
            if sem_backend == "sentence-transformers":
                default_thresh = 0.34 if self.model_status.fallback_active else _env_float("MIN_RELEVANCE_SCORE", 0.35)
            else:
                default_thresh = _env_float("TFIDF_MIN_RELEVANCE_SCORE", 0.08)
            min_sem_thresh = default_thresh
        else:
            min_sem_thresh = min_semantic_score

        allowed_list = sorted(allowed_idx)
        sem_ranked = sorted(allowed_list, key=lambda i: float(sem_scores[i]), reverse=True)
        bm25_ranked = sorted(allowed_list, key=lambda i: float(bm25_scores[i]), reverse=True)

        exact_matches = self._exact_citation_matches(analysis, allowed_idx)

        pool_limit = max(k * 6, 40)
        sem_ranks = {
            idx: rank + 1
            for rank, idx in enumerate(sem_ranked[:pool_limit])
            if sem_scores[idx] >= 0.20
        }
        bm25_ranks = {
            idx: rank + 1
            for rank, idx in enumerate(bm25_ranked[:pool_limit])
            if bm25_scores[idx] >= 2.0
        }

        candidate_indices = (
            set(sem_ranks.keys())
            | set(bm25_ranks.keys())
            | set(fact_ranks.keys())
            | set(exact_matches.keys())
        )

        # For explicit section lookups / cross-references, avoid returning unrelated low-scoring noise
        has_exact_citation = bool(exact_matches) and analysis.intent in ("section_lookup", "cross_reference")

        scored_candidates: list[tuple[int, float]] = []
        max_rrf_possible = (
            (w_sem / (k_rrf + 1))
            + (w_bm25 / (k_rrf + 1))
            + ((w_fact / (k_rrf + 1)) if fact_ranks else 0.0)
        )

        for idx in candidate_indices:
            s_score = float(sem_scores[idx])
            b_score = float(bm25_scores[idx])
            f_score = float(fact_scores.get(idx, 0.0))
            exact_boost = exact_matches.get(idx, 0.0)

            if has_exact_citation and exact_boost == 0.0 and s_score < 0.70 and b_score < 14.0:
                continue

            if mode == "semantic":
                combined = s_score
            elif mode == "bm25":
                combined = b_score
            else:
                rrf = 0.0
                if idx in sem_ranks:
                    rrf += w_sem / (k_rrf + sem_ranks[idx])
                if idx in bm25_ranks:
                    rrf += w_bm25 / (k_rrf + bm25_ranks[idx])
                if idx in fact_ranks:
                    rrf += w_fact / (k_rrf + fact_ranks[idx])
                norm_rrf = rrf / max(max_rrf_possible, 1e-9)
                combined = norm_rrf + (1.5 * exact_boost)

            passes_filter = (
                exact_boost > 0.0
                or (mode == "bm25" and b_score >= 4.0)
                or (mode == "semantic" and s_score >= min_sem_thresh)
                or (
                    mode == "hybrid"
                    and (
                        s_score >= min_sem_thresh
                        or f_score >= 0.58
                        or (b_score >= 10.0 and s_score >= 0.25)
                    )
                )
            )
            if passes_filter:
                scored_candidates.append((idx, combined))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)

        reranker = self._get_cross_encoder()
        reranked = False
        if reranker is not None and scored_candidates and not exact_matches:
            top_cand = scored_candidates[: min(len(scored_candidates), max(k * 3, 15))]
            pairs = [[cleaned, self.provisions[idx]["search_text"][:1500]] for idx, _ in top_cand]
            ce_scores = reranker.predict(pairs)
            scored_candidates = sorted(
                [(top_cand[i][0], float(ce_scores[i])) for i in range(len(top_cand))],
                key=lambda item: item[1],
                reverse=True,
            )
            reranked = True

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, rank_score in scored_candidates:
            prov = self.provisions[idx]
            if prov["doc_id"] in seen_ids:
                continue
            seen_ids.add(prov["doc_id"])

            s_score = float(sem_scores[idx])
            b_score = float(bm25_scores[idx])
            f_score = float(fact_scores.get(idx, 0.0))
            exact_boost = exact_matches.get(idx, 0.0)

            if exact_boost >= 0.99 or s_score >= 0.70 or b_score >= 12.0 or f_score >= 0.75:
                confidence = "High"
            elif exact_boost > 0 or s_score >= max(min_sem_thresh, 0.45) or b_score >= 5.0 or f_score >= 0.60:
                confidence = "Medium"
            else:
                confidence = "Low"

            results.append({
                "doc_id": prov["doc_id"],
                "act": prov["act"],
                "act_short": prov["act_short"],
                "act_year": prov["act_year"],
                "section_code": prov["section_code"],
                "section": prov["section_number"],
                "section_number": prov["section_number"],
                "title": prov["title"],
                "chapter_number": prov["chapter_number"],
                "chapter_title": prov["chapter_title"],
                "legal_text": prov["legal_text"],
                "offence_category": prov["offence_category"],
                "punishment": prov["punishment"],
                "source_url": prov["source_url"],
                "effective_date": prov["effective_date"],
                "historical_note": prov["historical_note"],
                "matched_fact_pattern": fact_snippets.get(idx),
                "score": round(float(rank_score), 6),
                "semantic_score": round(s_score, 6),
                "bm25_score": round(b_score, 6),
                "fact_pattern_score": round(f_score, 6),
                "exact_citation_match": exact_boost > 0.0,
                "confidence": confidence,
                "text": prov["legal_text"][:320],
                "cross_reference": self._attach_cross_reference(prov),
            })

            if len(results) >= k:
                break

        return {
            "query": cleaned,
            "query_analysis": {
                "intent": analysis.intent,
                "requested_acts": analysis.requested_acts,
                "explicit_ipc_sections": analysis.explicit_ipc_sections,
                "explicit_bns_sections": analysis.explicit_bns_sections,
                "unqualified_sections": analysis.unqualified_sections,
            },
            "results": results,
            "retrieval_meta": {
                "mode": mode,
                "act_filter": act,
                "top_k": k,
                "semantic_backend": sem_backend,
                "active_model": self.model_status.active_model,
                "model_source": self.model_status.model_source,
                "is_fine_tuned_legalbert": self.model_status.is_fine_tuned_legalbert,
                "embedding_dimension": self.model_status.embedding_dimension,
                "reranked": reranked,
                "weights": {
                    "semantic": w_sem,
                    "bm25": w_bm25,
                    "fact_pattern": w_fact,
                    "rrf_k": k_rrf,
                },
                "min_semantic_score": min_sem_thresh,
                "total_provisions_indexed": len(self.provisions),
                "fact_patterns_indexed": len(self.fact_texts),
                "status": "ok" if results else "no_relevant_sections",
            },
        }
