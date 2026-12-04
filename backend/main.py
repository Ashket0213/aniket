# backend/main.py
"""
LawBot 2.0 — AI-Powered Legal Assistance Backend
Unified FastAPI server supporting IPC (1860) & BNS (2023) hybrid retrieval,
grounded RAG legal Q&A, IPC-BNS cross-references, PDF analysis, Lawyer Connect,
and Phase 2 evaluation benchmarks.
"""
print("=== LawBot 2.0 main.py (unified Phase 2 backend) ===")

from pathlib import Path
from typing import Literal
import os

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from backend.bns_sections import get_all_bns_sections, get_bns_section, get_bns_summary_stats
from backend.cross_reference import (
    get_all_cross_references,
    get_cross_reference_by_ipc,
    get_cross_references_by_bns,
    normalize_ipc_section_number,
)
from backend.database import init_db
from backend.document_analysis import analyze_document, extract_text_from_pdf
from backend.evaluation import get_evaluation_data
from backend.lawyer_connect import (
    create_consultation_request,
    get_consultation_requests,
    get_filter_options,
    get_lawyer_by_id,
    get_lawyers as db_get_lawyers,
)
from backend.legal_sections import get_section_info
from backend.llm_client import get_llm_client
from backend.rag import DISCLAIMER_TEXT, generate_grounded_rag_response
from backend.retrieval import (
    HybridLegalRetriever,
    cosine_sim_matrix,
)

# ---------------------------------------
# PATH & CONFIG
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent
DATA_DIR = MODEL_PATH / "data"
FRONTEND_DIR = MODEL_PATH / "frontend"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return value if 0.0 <= value <= 1.0 else default
    except (TypeError, ValueError):
        return default


TOP_K = max(1, _env_int("TOP_K", 5))
MIN_RELEVANCE_SCORE = _env_float("MIN_RELEVANCE_SCORE", 0.35)

# ---------------------------------------
# APP SETUP
# ---------------------------------------

app = FastAPI(title="LawBot 2.0 API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------
# REQUEST MODELS
# ---------------------------------------


class QueryIn(BaseModel):
    query: str | None = None
    text: str | None = None


class LegalQueryIn(BaseModel):
    query: str
    act: Literal["IPC", "BNS", "Both"] = "Both"
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"


class ConsultationIn(BaseModel):
    name: str
    legal_issue: str
    preferred_language: str | None = None
    preferred_date: str | None = None
    contact_info: str
    description: str | None = None
    lawyer_id: int | None = None


# ---------------------------------------
# GLOBAL RETRIEVER STATE
# ---------------------------------------

RETRIEVER: HybridLegalRetriever | None = None


def get_retriever() -> HybridLegalRetriever:
    """Lazy-safe getter for the unified HybridLegalRetriever."""
    global RETRIEVER
    if RETRIEVER is None:
        RETRIEVER = HybridLegalRetriever(load_neural_model=True)
    return RETRIEVER


def _generate_legacy_section_explanation(section_code: str, example_text: str) -> str:
    """Legacy single-section explanation helper preserved for /predict compatibility."""
    client, llm_model, _ = get_llm_client()
    if client is None:
        return (
            "Explanation service is not configured. "
            "Please set GEMINI_API_KEY or OPENAI_API_KEY in .env."
        )

    sec_info = get_section_info(section_code)
    section_label = section_code
    legal_text_context = ""
    if sec_info:
        section_label = f"{sec_info['act']} Section {sec_info['section']}"
        if sec_info.get("title"):
            section_label += f" ({sec_info['title']})"
        if sec_info.get("legal_text"):
            legal_text_context = f'\nActual legal provision: "{sec_info["legal_text"]}"\n'

    prompt = f"""Explain {section_label} clearly and simply.
{legal_text_context}
Example fact pattern: "{example_text}"

Requirements:
- 5 to 7 sentences.
- Describe what this section generally covers.
- Explain how it applies to the example.
- Add a final sentence that this is general information, not legal advice.
- Write as one continuous paragraph, no bullet points, no headings.
"""
    try:
        completion = client.chat.completions.create(
            model=llm_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a legal assistant specialized in Indian criminal law. "
                               "You explain sections in simple, accurate language.",
                },
                {"role": "user", "content": prompt.strip()},
            ],
            max_tokens=350,
        )
        return completion.choices[0].message.content or ""
    except Exception as exc:
        return f"Explanation service error: {type(exc).__name__}: {exc}"


# ---------------------------------------
# STARTUP
# ---------------------------------------


@app.on_event("startup")
def startup_initialize():
    global RETRIEVER
    init_db()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RETRIEVER = HybridLegalRetriever(load_neural_model=True)
    bns_stats = get_bns_summary_stats()
    print(
        f"[startup] Ready: {len(RETRIEVER.provisions)} statutory provisions "
        f"(BNS={bns_stats['total_sections']}), {len(RETRIEVER.fact_texts)} IPC fact patterns, "
        f"{len(get_all_cross_references())} IPC-BNS mappings."
    )


# =======================================
# ROUTES
# =======================================


# --- API: Legal Q&A (Phase 2 Hybrid RAG) ---


@app.post("/legal/query")
def legal_query(inp: LegalQueryIn):
    """
    Phase 2 Grounded Hybrid RAG pipeline across IPC (1860) and BNS (2023):
    1. Preprocess & analyze query (detect act citations, cross-ref intent)
    2. Retrieve top-K provisions via Hybrid RRF (Semantic + BM25 + Fact-Pattern Bridge)
    3. Generate structured, citation-grounded explanation (LLM or deterministic statutory fallback)
    """
    raw_query = (inp.query or "").strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="Empty query")

    try:
        retriever = get_retriever()
        retrieval_out = retriever.retrieve(
            query=raw_query,
            top_k=inp.top_k or TOP_K,
            act=inp.act,
            mode=inp.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval index is not available: {type(exc).__name__}: {exc}",
        ) from exc

    rag = generate_grounded_rag_response(raw_query, retrieval_out)
    references = retrieval_out["results"]
    meta = retrieval_out["retrieval_meta"]

    return {
        "answer": rag["answer"],
        "references": references,
        "query_analysis": retrieval_out["query_analysis"],
        "structured_explanation": rag["structured_explanation"],
        "grounding_status": rag["grounding_status"],
        "llm_used": rag["llm_used"],
        "unverified_citations_detected": rag["unverified_citations_detected"],
        "retrieval": {
            "backend": meta["semantic_backend"],
            "mode": meta["mode"],
            "act_filter": meta["act_filter"],
            "model": meta["active_model"],
            "model_source": meta["model_source"],
            "is_fine_tuned_legalbert": meta["is_fine_tuned_legalbert"],
            "embedding_dimension": meta["embedding_dimension"],
            "top_k": meta["top_k"],
            "min_relevance_score": meta["min_semantic_score"],
            "top_score": references[0]["score"] if references else None,
            "status": meta["status"],
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


# --- API: Statutory Sections & Cross-Reference Endpoints ---


@app.get("/legal/sections")
def list_legal_sections(
    act: Literal["IPC", "BNS", "Both"] = Query(default="Both"),
    search: str | None = Query(default=None),
    chapter: int | None = Query(default=None, ge=1, le=20),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """Search or browse indexed IPC and BNS 2023 statutory provisions."""
    retriever = get_retriever()
    provs = retriever.provisions

    filtered = []
    q_lower = search.strip().lower() if search else None
    for p in provs:
        if act != "Both" and p["act_short"] != act:
            continue
        if chapter is not None and p.get("chapter_number") != chapter:
            continue
        if q_lower:
            haystack = f"{p['section_code']} {p['section_number']} {p['title']} {p['legal_text']}".lower()
            if q_lower not in haystack:
                continue
        filtered.append({
            "doc_id": p["doc_id"],
            "act": p["act"],
            "act_short": p["act_short"],
            "act_year": p["act_year"],
            "section_code": p["section_code"],
            "section_number": p["section_number"],
            "title": p["title"],
            "chapter_number": p.get("chapter_number"),
            "chapter_title": p.get("chapter_title"),
            "offence_category": p.get("offence_category"),
            "punishment": p.get("punishment"),
            "source_url": p.get("source_url"),
            "effective_date": p.get("effective_date"),
        })

    total = len(filtered)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "sections": filtered[offset : offset + limit],
    }


@app.get("/legal/sections/{act}/{section_number}")
def get_legal_section_detail(act: str, section_number: str):
    """Retrieve a specific statutory section by Act ('ipc' or 'bns') and section number."""
    act_norm = act.strip().upper()
    if act_norm in ("IPC", "INDIAN_PENAL_CODE", "INDIAN PENAL CODE"):
        sec_num = normalize_ipc_section_number(section_number)
        info = get_section_info(f"IPC_{sec_num}")
        if not info or not info.get("legal_text"):
            raise HTTPException(
                status_code=404,
                detail=f"IPC Section '{section_number}' was not found in the indexed IPC database.",
            )
        return {
            "act": info["act"],
            "act_short": "IPC",
            "act_year": 1860,
            "section_code": f"IPC_{info['section']}",
            "section_number": info["section"],
            "title": info.get("title"),
            "legal_text": info.get("legal_text"),
            "source_url": "https://www.indiacode.nic.in/handle/123456789/2263",
            "effective_date": "1862-01-01",
            "historical_note": (
                "IPC 1860 was repealed by BNS Section 358 effective 1 July 2024, "
                "but continues to apply to offences committed before 1 July 2024."
            ),
            "cross_reference": get_cross_reference_by_ipc(info["section"]),
        }

    if act_norm in ("BNS", "BHARATIYA_NYAYA_SANHITA", "BHARATIYA NYAYA SANHITA"):
        bns = get_bns_section(section_number)
        if not bns:
            raise HTTPException(
                status_code=404,
                detail=f"BNS Section '{section_number}' was not found (BNS 2023 contains Sections 1–358).",
            )
        return {
            **bns,
            "act": "Bharatiya Nyaya Sanhita, 2023",
            "act_short": "BNS",
            "ipc_cross_references": get_cross_references_by_bns(bns["section_number"]),
        }

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported act '{act}'. Use 'ipc' or 'bns'.",
    )


@app.get("/legal/cross-reference/{ipc_section}")
def get_ipc_bns_cross_reference(ipc_section: str):
    """Look up verified BNS 2023 correspondence and legal-change details for an IPC section."""
    mapping = get_cross_reference_by_ipc(ipc_section)
    if not mapping:
        raise HTTPException(
            status_code=404,
            detail=f"No verified IPC-to-BNS mapping found for IPC Section '{ipc_section}'.",
        )
    return mapping


@app.get("/legal/bns/{section_number}")
def get_bns_provision(section_number: str):
    """Retrieve a BNS 2023 section by number along with reverse IPC cross-references."""
    bns = get_bns_section(section_number)
    if not bns:
        raise HTTPException(
            status_code=404,
            detail=f"BNS Section '{section_number}' not found (valid range: 1–358).",
        )
    return {
        **bns,
        "ipc_cross_references": get_cross_references_by_bns(bns["section_number"]),
    }


# --- API: Legacy predict (preserved) ---


@app.post("/predict")
def predict(inp: QueryIn):
    """Legacy endpoint preserved for backward compatibility."""
    raw_query = (inp.query or inp.text or "").strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="Empty query")

    retriever = get_retriever()
    status = retriever.model_status

    try:
        if (
            retriever.model is not None
            and status.retrieval_backend == "sentence-transformers"
            and retriever.fact_embs is not None
        ):
            q_emb = retriever.model.encode(
                [raw_query], convert_to_numpy=True, show_progress_bar=False
            )[0]
            sims = cosine_sim_matrix(q_emb, retriever.fact_embs)
            thresh = _env_float("MIN_RELEVANCE_SCORE", 0.55)
            sorted_idx = np.argsort(-sims)
            if float(sims[sorted_idx[0]]) < thresh:
                return {
                    "results": [],
                    "best_explanation": None,
                    "retrieval": {
                        "backend": status.retrieval_backend,
                        "model": status.active_model,
                        "status": "no_relevant_sections",
                    },
                }

            results = []
            seen_sections: set[str] = set()
            for idx in sorted_idx:
                score = float(sims[idx])
                if score < thresh:
                    break
                sec = retriever.fact_ids[idx]
                if sec in seen_sections:
                    continue
                seen_sections.add(sec)
                results.append({
                    "section": sec,
                    "score": round(score, 6),
                    "confidence": "High" if score >= 0.80 else "Medium",
                    "text": retriever.fact_texts[idx],
                })
                if len(results) >= 3:
                    break
        else:
            out = retriever.retrieve(raw_query, top_k=3, act="IPC", mode="hybrid")
            results = [
                {
                    "section": r["section_code"],
                    "score": r["score"],
                    "confidence": r["confidence"],
                    "text": r["text"],
                }
                for r in out["results"]
            ]
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval index is not available: {type(exc).__name__}: {exc}",
        ) from exc

    if not results:
        return {
            "results": [],
            "best_explanation": None,
            "retrieval": {
                "backend": status.retrieval_backend,
                "model": status.active_model,
                "status": "no_relevant_sections",
            },
        }

    best = results[0]
    explanation = _generate_legacy_section_explanation(best["section"], best["text"])
    best["explanation"] = explanation

    return {
        "results": results,
        "best_explanation": explanation,
        "retrieval": {
            "backend": status.retrieval_backend,
            "model": status.active_model,
            "status": "ok",
        },
    }


# --- API: Document Analysis ---


@app.post("/documents/analyze")
async def analyze_doc(file: UploadFile = File(...)):
    """Upload and analyze a legal document (PDF)."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Error reading file: {exc}")

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        text, page_count = extract_text_from_pdf(file_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Error extracting text from PDF: {exc}",
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from this PDF. It may be a scanned document.",
        )

    analysis = analyze_document(text, file.filename)

    return {
        "filename": file.filename,
        "page_count": page_count,
        "summary": analysis["summary"],
        "clauses": analysis["clauses"],
        "metadata": analysis["metadata"],
    }


# --- API: Lawyer Connect ---


@app.get("/lawyers")
def get_lawyers(
    specialization: str = Query(default=None),
    location: str = Query(default=None),
    language: str = Query(default=None),
):
    """Get lawyers with optional filters."""
    lawyers = db_get_lawyers(specialization, location, language)
    return {"lawyers": lawyers}


@app.get("/lawyers/filters")
def get_lawyer_filters():
    """Get available filter options for dropdowns."""
    return get_filter_options()


@app.get("/lawyers/{lawyer_id}")
def get_lawyer(lawyer_id: int):
    """Get a single lawyer by ID."""
    lawyer = get_lawyer_by_id(lawyer_id)
    if not lawyer:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return lawyer


@app.post("/consultations")
def submit_consultation(data: ConsultationIn):
    """Submit a consultation request."""
    return create_consultation_request(data.model_dump())


@app.get("/consultations")
def list_consultations():
    """List all consultation requests (demo)."""
    return {"requests": get_consultation_requests()}


# --- API: Evaluation ---


@app.get("/evaluation/data")
def evaluation_data():
    """Get evaluation metrics, model info, and Phase 2 comparison benchmarks."""
    status = get_retriever().model_status.to_dict() if RETRIEVER is not None else None
    return get_evaluation_data(runtime_status=status)


# --- API: Health / readiness ---


@app.get("/health")
def health():
    """Readiness probe reporting model, index, BNS/IPC corpus, and LLM status."""
    retriever = RETRIEVER
    status = retriever.model_status if retriever is not None else None
    llm_client, llm_model, llm_provider = get_llm_client()
    bns_stats = get_bns_summary_stats()

    return {
        "status": "ok" if retriever is not None else "starting",
        "retrieval_backend": status.retrieval_backend if status else "uninitialized",
        "model": status.active_model if status else None,
        "model_source": status.model_source if status else None,
        "is_fine_tuned_legalbert": status.is_fine_tuned_legalbert if status else False,
        "local_model_weights": status.local_weights_present if status else False,
        "embedding_dimension": status.embedding_dimension if status else None,
        "device": status.device if status else None,
        "fallback_active": status.fallback_active if status else True,
        "index_compatibility": retriever.index_compatibility if retriever else "not_initialized",
        "fact_index_compatibility": retriever.fact_index_compatibility if retriever else "not_initialized",
        "provisions_loaded": len(retriever.provisions) if retriever else 0,
        "bns_sections_loaded": bns_stats["total_sections"],
        "cross_references_loaded": len(get_all_cross_references()),
        "sections_loaded": len(retriever.fact_texts) if retriever else 0,
        "unique_sections": len({p["section_code"] for p in retriever.provisions if p["act_short"] == "IPC"})
        if retriever
        else 0,
        "llm_configured": llm_client is not None,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "top_k": TOP_K,
        "min_relevance_score": MIN_RELEVANCE_SCORE,
    }


# --- Static Frontend Serving ---

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    print(f"[startup] Static frontend mounted from: {FRONTEND_DIR}")


if __name__ == "__main__":
    import uvicorn

    print("\n=== STARTING LawBot 2.0 SERVER ===")
    print("Open this in your browser:  http://127.0.0.1:8000\n")

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info",
    )
