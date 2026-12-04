# backend/main.py
"""
LawBot 2.0 — AI-Powered Legal Assistance Backend
Unified FastAPI server supporting IPC (1860) & BNS (2023) hybrid retrieval,
grounded RAG legal Q&A, IPC-BNS cross-references, PDF analysis, Lawyer Connect,
and Phase 2 evaluation benchmarks.
"""
print("=== LawBot 2.0 main.py (unified Phase 2 backend) ===")

from pathlib import Path
from typing import Any, Literal
import json
import os
import uuid

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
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
from backend.database import dict_from_row, get_db, init_db
from backend.document_analysis import (
    DOCUMENT_DISCLAIMER,
    chat_with_document,
    compare_documents,
    generate_analysis_pdf_report,
    run_full_document_analysis,
)
from backend.document_ocr import (
    DocumentExtractionError,
    DocumentValidationError,
    _resolve_tesseract_cmd,
    get_max_document_pages,
    get_max_upload_bytes,
)
from backend.document_schemas import NOT_SPECIFIED, DocumentChatRequest
from backend.evaluation import get_evaluation_data
from backend.lawyer_connect import (
    admin_add_availability_slot,
    admin_create_lawyer,
    admin_list_lawyers,
    admin_update_lawyer,
    admin_update_verification,
    classify_legal_intake,
    create_consultation_request,
    get_consultation_requests,
    get_consultation_status_for_user,
    get_filter_options,
    get_lawyer_availability,
    get_lawyer_by_id,
    get_lawyers as db_get_lawyers,
    list_registered_sources,
    prepare_consultation_summary,
    recommend_lawyers,
    update_consultation_status,
)
from backend.lawyer_sources import (
    AuthorizedJsonDirectoryAdapter,
    BarDirectoryInspectionAdapter,
    LawFirmJsonLdAdapter,
    import_from_adapter,
    import_lawyers_from_csv,
    upsert_source_record,
)
from backend.legal_sections import get_section_info
from backend.llm_client import check_llm_connectivity, get_llm_client
from backend.rag import DISCLAIMER_TEXT, generate_grounded_rag_response
from backend.retrieval import (
    HybridLegalRetriever,
    cosine_sim_matrix,
)
from backend.security import (
    PRIVACY_NOTICE,
    enforce_ai_rate_limit,
    require_admin_auth,
    sanitize_filename,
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

_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins != "*" else ["*"]

app = FastAPI(title="LawBot 2.0 API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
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
    name: str = Field(..., min_length=1, max_length=160)
    legal_issue: str = Field(..., min_length=2, max_length=300)
    preferred_language: str | None = Field(default=None, max_length=60)
    preferred_date: str | None = Field(default=None, max_length=40)
    contact_info: str = Field(..., min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    lawyer_id: int | None = None
    consultation_mode: str | None = Field(default=None, max_length=60)
    user_email: str | None = Field(default=None, max_length=160)
    user_phone: str | None = Field(default=None, max_length=40)
    urgency: str | None = Field(default="Normal", max_length=30)
    case_summary: dict[str, Any] | None = None
    consent_given: bool = False


class LawyerIntakeIn(BaseModel):
    message: str = Field(..., min_length=2, max_length=2000)
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    existing_context: dict[str, Any] = Field(default_factory=dict)


class LawyerRecommendationIn(BaseModel):
    legal_category: str = ""
    issue: str = ""
    specializations: list[str] = Field(default_factory=list)
    location: str | None = None
    consultation_mode: str | None = None
    language: str | None = None
    urgency: str | None = "Normal"
    top_k: int = Field(default=5, ge=1, le=10)
    use_llm_explanations: bool = True


class ConsultationPrepIn(BaseModel):
    legal_issue: str = Field(default="", max_length=500)
    facts: str = Field(default="", max_length=4000)
    important_dates: str = Field(default="", max_length=400)
    intake_context: dict[str, Any] = Field(default_factory=dict)


class AdminLawyerCreateIn(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    designation: str = Field(default="Advocate", max_length=100)
    practice_areas: list[str] | str
    city: str = Field(default="", max_length=100)
    state: str = Field(default="", max_length=100)
    law_firm: str = Field(default="", max_length=160)
    qualifications: str = Field(default="", max_length=240)
    experience_years: int = Field(default=0, ge=0, le=80)
    is_verified_experience: bool = False
    languages: list[str] | str = Field(default_factory=list)
    consultation_modes: list[str] | str = Field(default_factory=list)
    public_contact: str = Field(default="", max_length=240)
    profile_url: str = Field(default="", max_length=400)
    data_source: str = Field(default="admin_manual_entry", max_length=120)
    profile: str = Field(default="", max_length=3000)
    consultation_fee: str | None = Field(default=None, max_length=120)
    photo_url: str | None = Field(default=None, max_length=400)
    verification_status: str = Field(default="Pending Verification")
    verification_reason: str = Field(default="Administrator profile creation", max_length=400)
    availability_notes: str = Field(default="", max_length=400)


class AdminLawyerUpdateIn(BaseModel):
    name: str | None = None
    designation: str | None = None
    practice_areas: list[str] | str | None = None
    city: str | None = None
    state: str | None = None
    law_firm: str | None = None
    qualifications: str | None = None
    experience_years: int | None = Field(default=None, ge=0, le=80)
    is_verified_experience: bool | None = None
    languages: list[str] | str | None = None
    consultation_modes: list[str] | str | None = None
    public_contact: str | None = None
    profile_url: str | None = None
    data_source: str | None = None
    profile: str | None = None
    consultation_fee: str | None = None
    photo_url: str | None = None
    availability_notes: str | None = None


class AdminVerificationIn(BaseModel):
    verification_status: Literal[
        "Pending Verification", "Verified", "Rejected", "Needs Reverification"
    ]
    reason: str = Field(default="", max_length=500)
    source_url: str | None = Field(default=None, max_length=400)
    verify_experience: bool | None = None


class AdminAvailabilitySlotIn(BaseModel):
    day_of_week: str = Field(..., min_length=2, max_length=40)
    start_time: str = Field(..., min_length=2, max_length=20)
    end_time: str = Field(..., min_length=2, max_length=20)
    timezone: str = Field(default="IST", max_length=20)
    consultation_mode: str = Field(default="Video", max_length=40)
    notes: str = Field(default="", max_length=200)


class AdminConsultationStatusIn(BaseModel):
    status: Literal["Pending", "Accepted", "Rejected", "Completed", "Cancelled"]
    admin_notes: str = Field(default="", max_length=500)


class LawyerImportIn(BaseModel):
    import_type: Literal["csv", "law_firm_url", "authorized_json_api", "bar_directory_audit"]
    csv_text: str | None = None
    url: str | None = None
    firm_name: str | None = ""
    attribution: str | None = "Authorized Public Legal Source"
    source_name: str | None = "Administrator CSV Import"


class SourceInspectIn(BaseModel):
    source_type: Literal["bar_directory", "law_firm_website", "authorized_directory_api"]
    url: str = Field(..., min_length=5, max_length=400)
    attribution: str = Field(default="Public Legal Source", max_length=240)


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


def _build_legacy_metadata(structured_summary: dict[str, Any]) -> dict[str, str]:
    return {
        "document_type": structured_summary.get("document_type") or NOT_SPECIFIED,
        "parties": "; ".join(structured_summary.get("parties_involved") or []) or NOT_SPECIFIED,
        "key_dates": "; ".join(structured_summary.get("important_dates") or []) or NOT_SPECIFIED,
        "jurisdiction": structured_summary.get("governing_law_and_jurisdiction") or NOT_SPECIFIED,
    }


def _persist_document_analysis(doc_id: str, analysis: dict[str, Any]) -> None:
    conn = get_db()
    conn.execute(
        """
        INSERT INTO document_analyses (
            id, filename, file_type, file_size_bytes, page_count,
            ocr_used, ocr_pages_json, warnings_json, summary_json,
            clauses_json, risks_json, chunks_json, pages_json, llm_used
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc_id,
            analysis["filename"],
            analysis["file_type"],
            int(analysis["file_size_bytes"]),
            int(analysis["page_count"]),
            1 if analysis.get("ocr_used") else 0,
            json.dumps(analysis.get("ocr_pages") or []),
            json.dumps(analysis.get("warnings") or []),
            json.dumps(analysis.get("summary") or {}),
            json.dumps(analysis.get("clauses") or []),
            json.dumps(analysis.get("risks") or []),
            json.dumps(analysis.get("chunks") or []),
            json.dumps(
                [
                    {
                        "page_number": p["page_number"],
                        "extraction_method": p["extraction_method"],
                        "char_count": p["char_count"],
                        "ocr_applied": p["ocr_applied"],
                        "excerpt": p["text"][:600],
                    }
                    for p in (analysis.get("pages") or [])
                ]
            ),
            1 if analysis.get("llm_used") else 0,
        ),
    )
    conn.commit()
    conn.close()


def _load_document_analysis(doc_id: str) -> dict[str, Any] | None:
    conn = get_db()
    row = conn.execute("SELECT * FROM document_analyses WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict_from_row(row)
    summary = json.loads(d["summary_json"] or "{}")
    return {
        "document_id": d["id"],
        "filename": d["filename"],
        "file_type": d["file_type"],
        "file_size_bytes": d["file_size_bytes"],
        "page_count": d["page_count"],
        "ocr_used": bool(d["ocr_used"]),
        "ocr_pages": json.loads(d["ocr_pages_json"] or "[]"),
        "warnings": json.loads(d["warnings_json"] or "[]"),
        "summary": summary.get("executive_summary") or "",
        "structured_summary": summary,
        "clauses": json.loads(d["clauses_json"] or "[]"),
        "risks": json.loads(d["risks_json"] or "[]"),
        "chunks": json.loads(d["chunks_json"] or "[]"),
        "pages": json.loads(d["pages_json"] or "[]"),
        "metadata": _build_legacy_metadata(summary),
        "llm_used": bool(d["llm_used"]),
        "created_at": d["created_at"],
        "privacy_notice": PRIVACY_NOTICE,
        "disclaimer": DOCUMENT_DISCLAIMER,
    }


@app.get("/documents/config")
def get_document_config():
    """Return configured upload limits, supported formats, OCR status, and privacy notice."""
    return {
        "supported_formats": ["pdf", "docx", "txt"],
        "max_upload_bytes": get_max_upload_bytes(),
        "max_upload_mb": round(get_max_upload_bytes() / (1024 * 1024), 1),
        "max_pages": get_max_document_pages(),
        "tesseract_available": _resolve_tesseract_cmd() is not None,
        "privacy_notice": PRIVACY_NOTICE,
    }


@app.post("/documents/analyze")
async def analyze_doc(request: Request, file: UploadFile = File(...)):
    """Upload, validate, extract (with selective OCR), and analyze a legal document (PDF, DOCX, TXT)."""
    enforce_ai_rate_limit(request, scope="doc_analyze")

    try:
        file_bytes = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Error reading uploaded file.")

    try:
        result = run_full_document_analysis(
            file_bytes,
            file.filename,
            content_type=file.content_type,
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Document analysis failed due to an internal processing error.")

    doc_id = str(uuid.uuid4())
    _persist_document_analysis(doc_id, result)

    structured_summary = result["summary"]
    return {
        "document_id": doc_id,
        "filename": result["filename"],
        "file_type": result["file_type"],
        "file_size_bytes": result["file_size_bytes"],
        "page_count": result["page_count"],
        "ocr_used": result["ocr_used"],
        "ocr_pages": result["ocr_pages"],
        "warnings": result["warnings"],
        "summary": result["executive_summary_text"],
        "structured_summary": structured_summary,
        "clauses": result["clauses"],
        "risks": result["risks"],
        "metadata": _build_legacy_metadata(structured_summary),
        "pages": [
            {
                "page_number": p["page_number"],
                "extraction_method": p["extraction_method"],
                "char_count": p["char_count"],
                "ocr_applied": p["ocr_applied"],
                "excerpt": p["text"][:600],
            }
            for p in result["pages"]
        ],
        "llm_used": result["llm_used"],
        "analyzed_at": result["analyzed_at"],
        "privacy_notice": PRIVACY_NOTICE,
        "disclaimer": result["disclaimer"],
    }


@app.post("/documents/compare")
async def compare_uploaded_documents(
    request: Request,
    original_file: UploadFile = File(...),
    revised_file: UploadFile = File(...),
):
    """Compare two uploaded legal documents (PDF, DOCX, or TXT) side by side."""
    enforce_ai_rate_limit(request, scope="doc_compare")

    try:
        orig_bytes = await original_file.read()
        rev_bytes = await revised_file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Error reading uploaded comparison files.")

    try:
        comparison = compare_documents(
            orig_bytes,
            sanitize_filename(original_file.filename),
            rev_bytes,
            sanitize_filename(revised_file.filename),
            orig_content_type=original_file.content_type,
            rev_content_type=revised_file.content_type,
        )
        return comparison.model_dump()
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Document comparison failed due to an internal processing error.")


@app.get("/documents/{document_id}/analysis")
def get_stored_document_analysis(document_id: str):
    """Retrieve a previously analyzed document session (without raw binary file)."""
    record = _load_document_analysis(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document analysis session not found.")
    record.pop("chunks", None)
    return record


@app.delete("/documents/{document_id}")
def delete_document_session(document_id: str):
    """Delete a stored document analysis session and its chat history."""
    conn = get_db()
    cur = conn.execute("DELETE FROM document_analyses WHERE id = ?", (document_id,))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document analysis session not found.")
    return {"deleted": True, "document_id": document_id}


@app.get("/documents/{document_id}/chat")
def get_document_chat_history(document_id: str):
    """Get conversation history for a specific analyzed document."""
    record = _load_document_analysis(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document analysis session not found.")
    conn = get_db()
    rows = conn.execute(
        "SELECT id, role, content, citations_json, created_at FROM document_chat_messages "
        "WHERE document_id = ? ORDER BY id ASC",
        (document_id,),
    ).fetchall()
    conn.close()
    messages = []
    for r in rows:
        d = dict_from_row(r)
        d["citations"] = json.loads(d.pop("citations_json") or "[]")
        messages.append(d)
    return {"document_id": document_id, "messages": messages}


@app.post("/documents/{document_id}/chat")
def chat_about_document(document_id: str, req: DocumentChatRequest, request: Request):
    """Answer document-specific questions strictly grounded in the uploaded document."""
    enforce_ai_rate_limit(request, scope="doc_chat")

    record = _load_document_analysis(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document analysis session not found.")

    conn = get_db()
    hist_rows = conn.execute(
        "SELECT role, content FROM document_chat_messages WHERE document_id = ? ORDER BY id ASC",
        (document_id,),
    ).fetchall()
    history = [dict_from_row(r) for r in hist_rows]

    try:
        response = chat_with_document(
            document_id=document_id,
            question=req.question,
            chunks=record["chunks"],
            summary=record["structured_summary"],
            history=history,
        )
    except ValueError as exc:
        conn.close()
        raise HTTPException(status_code=400, detail=str(exc))

    conn.execute(
        "INSERT INTO document_chat_messages (document_id, role, content, citations_json) VALUES (?, 'user', ?, '[]')",
        (document_id, req.question.strip()),
    )
    conn.execute(
        "INSERT INTO document_chat_messages (document_id, role, content, citations_json) VALUES (?, 'assistant', ?, ?)",
        (document_id, response.answer, json.dumps([c.model_dump() for c in response.citations])),
    )
    conn.commit()
    conn.close()
    return response.model_dump()


@app.get("/documents/{document_id}/report")
def export_document_report(document_id: str):
    """Export a downloadable PDF report matching the stored analysis results."""
    record = _load_document_analysis(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="Document analysis session not found.")

    pdf_bytes = generate_analysis_pdf_report(
        {
            "filename": record["filename"],
            "file_type": record["file_type"],
            "page_count": record["page_count"],
            "ocr_used": record["ocr_used"],
            "ocr_pages": record["ocr_pages"],
            "summary": record["structured_summary"],
            "executive_summary_text": record["summary"],
            "clauses": record["clauses"],
            "risks": record["risks"],
            "analyzed_at": record["created_at"],
            "disclaimer": record["disclaimer"],
        }
    )
    safe_stem = sanitize_filename(Path(record["filename"]).stem)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_stem}_analysis_report.pdf"'},
    )


# --- API: Lawyer Connect (Public Discovery, AI Intake, Recommendations & Consultations) ---


@app.get("/lawyers")
def get_lawyers(
    specialization: str = Query(default=None),
    location: str = Query(default=None),
    language: str = Query(default=None),
    search: str = Query(default=None),
    city: str = Query(default=None),
    state: str = Query(default=None),
    consultation_mode: str = Query(default=None),
    min_experience: int = Query(default=None, ge=0, le=80),
    max_experience: int = Query(default=None, ge=0, le=80),
    available_only: bool = Query(default=False),
    verified_only: bool = Query(default=True),
    sort_by: str = Query(default="experience_desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=50),
):
    """Search and filter lawyers dynamically from SQLite with sorting and pagination."""
    return db_get_lawyers(
        specialization=specialization,
        location=location,
        language=language,
        search=search,
        city=city,
        state=state,
        consultation_mode=consultation_mode,
        min_experience=min_experience,
        max_experience=max_experience,
        available_only=available_only,
        verified_only=verified_only,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
    )


@app.get("/lawyers/filters")
def get_lawyer_filters(verified_only: bool = Query(default=True)):
    """Get available filter options for dropdowns."""
    return get_filter_options(verified_only=verified_only)


@app.post("/lawyers/ai/intake")
def lawyer_ai_intake(inp: LawyerIntakeIn, request: Request):
    """Classify user's legal issue into structured practice categories & follow-up questions."""
    enforce_ai_rate_limit(request, scope="lawyer_intake")
    try:
        return classify_legal_intake(
            message=inp.message,
            conversation_history=inp.conversation_history,
            existing_context=inp.existing_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/lawyers/recommendations")
def lawyer_recommendations(inp: LawyerRecommendationIn, request: Request):
    """Rank verified lawyers deterministically and generate database-grounded explanations."""
    enforce_ai_rate_limit(request, scope="lawyer_recommend")
    return recommend_lawyers(
        intake=inp.model_dump(),
        top_k=inp.top_k,
        use_llm_explanations=inp.use_llm_explanations,
    )


@app.post("/lawyers/ai/prepare-consultation")
def prepare_consultation(inp: ConsultationPrepIn, request: Request):
    """Prepare an editable structured case summary for user review and consent."""
    enforce_ai_rate_limit(request, scope="lawyer_prep")
    try:
        return prepare_consultation_summary(
            legal_issue=inp.legal_issue,
            facts=inp.facts,
            important_dates=inp.important_dates,
            intake_context=inp.intake_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/lawyers/{lawyer_id}/availability")
def lawyer_availability(lawyer_id: int):
    """Return maintained availability slots or an explicit statement if not maintained."""
    avail = get_lawyer_availability(lawyer_id)
    if not avail:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return avail


@app.get("/lawyers/{lawyer_id}")
def get_lawyer(lawyer_id: int):
    """Get a single lawyer by ID."""
    lawyer = get_lawyer_by_id(lawyer_id, include_unverified=True)
    if not lawyer:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return lawyer


@app.post("/consultations")
def submit_consultation(data: ConsultationIn):
    """Submit a consent-gated consultation request (always starts as Pending)."""
    try:
        return create_consultation_request(data.model_dump())
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/consultations/status")
def check_consultation_status(
    request_id: int = Query(..., ge=1),
    contact: str = Query(..., min_length=3, max_length=200),
):
    """Privacy-safe user consultation status lookup requiring matching request_id and contact."""
    status_info = get_consultation_status_for_user(request_id=request_id, contact_info=contact)
    if not status_info:
        raise HTTPException(
            status_code=404,
            detail="No matching consultation request found for that Request ID and contact info.",
        )
    return status_info


@app.get("/consultations")
def list_consultations(
    status: str | None = Query(default=None),
    _admin: str = Depends(require_admin_auth),
):
    """Protected endpoint: list consultation requests for authorized administrators only."""
    return {"requests": get_consultation_requests(status=status)}


# --- API: Lawyer Connect Administrator & Source Ingestion Workflow ---


@app.get("/admin/lawyers")
def admin_get_all_lawyers(
    verification_status: str | None = Query(default=None),
    _admin: str = Depends(require_admin_auth),
):
    """List all lawyer records including Pending Verification / Rejected / Needs Reverification."""
    return {"lawyers": admin_list_lawyers(verification_status=verification_status)}


@app.post("/admin/lawyers")
def admin_add_lawyer(
    payload: AdminLawyerCreateIn,
    admin_user: str = Depends(require_admin_auth),
):
    """Create a new lawyer profile via administrator entry."""
    try:
        return admin_create_lawyer(payload.model_dump(), actor=admin_user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.patch("/admin/lawyers/{lawyer_id}")
def admin_edit_lawyer(
    lawyer_id: int,
    payload: AdminLawyerUpdateIn,
    admin_user: str = Depends(require_admin_auth),
):
    """Update an existing lawyer profile."""
    updated = admin_update_lawyer(lawyer_id, payload.model_dump(exclude_unset=True), actor=admin_user)
    if not updated:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return updated


@app.patch("/admin/lawyers/{lawyer_id}/verification")
def admin_verify_lawyer(
    lawyer_id: int,
    payload: AdminVerificationIn,
    admin_user: str = Depends(require_admin_auth),
):
    """Approve, reject, or flag a lawyer profile for reverification with audit trail."""
    try:
        updated = admin_update_verification(
            lawyer_id=lawyer_id,
            new_status=payload.verification_status,
            reason=payload.reason,
            source_url=payload.source_url,
            verify_experience=payload.verify_experience,
            actor=admin_user,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not updated:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return updated


@app.post("/admin/lawyers/{lawyer_id}/availability")
def admin_create_availability(
    lawyer_id: int,
    slot: AdminAvailabilitySlotIn,
    _admin: str = Depends(require_admin_auth),
):
    """Add a maintained availability slot for a lawyer."""
    created = admin_add_availability_slot(lawyer_id, slot.model_dump())
    if not created:
        raise HTTPException(status_code=404, detail="Lawyer not found.")
    return created


@app.get("/admin/sources")
def admin_list_sources(_admin: str = Depends(require_admin_auth)):
    """List inspected external lawyer data sources and their access policies."""
    return {"sources": list_registered_sources()}


@app.post("/admin/sources/inspect")
def admin_inspect_source(
    payload: SourceInspectIn,
    _admin: str = Depends(require_admin_auth),
):
    """Inspect an external directory or law firm URL for robots.txt/API/CAPTCHA restrictions."""
    if payload.source_type == "bar_directory":
        adapter = BarDirectoryInspectionAdapter(payload.url)
    elif payload.source_type == "law_firm_website":
        adapter = LawFirmJsonLdAdapter(payload.url)
    else:
        adapter = AuthorizedJsonDirectoryAdapter(payload.url, attribution=payload.attribution)

    inspection = adapter.inspect_source()
    upsert_source_record(inspection)
    return inspection.to_dict()


@app.post("/lawyers/import")
def admin_import_lawyers(
    payload: LawyerImportIn,
    admin_user: str = Depends(require_admin_auth),
):
    """Import lawyer records via CSV or an authorized, robots-permitted external source."""
    if payload.import_type == "csv":
        if not payload.csv_text or not payload.csv_text.strip():
            raise HTTPException(status_code=400, detail="csv_text is required for CSV import.")
        try:
            return import_lawyers_from_csv(
                payload.csv_text,
                source_name=payload.source_name or "Administrator CSV Import",
                imported_by=admin_user,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if payload.import_type == "bar_directory_audit":
        adapter = BarDirectoryInspectionAdapter(payload.url or "https://www.barcouncilofindia.org/")
        return import_from_adapter(adapter, imported_by=admin_user)

    if not payload.url or not payload.url.strip():
        raise HTTPException(status_code=400, detail="url is required for external source import.")

    if payload.import_type == "law_firm_url":
        adapter = LawFirmJsonLdAdapter(payload.url, firm_name=payload.firm_name or "")
    else:
        adapter = AuthorizedJsonDirectoryAdapter(
            payload.url, attribution=payload.attribution or "Authorized Public Legal Directory"
        )
    return import_from_adapter(adapter, imported_by=admin_user)


@app.get("/admin/consultations")
def admin_list_consultations(
    status: str | None = Query(default=None),
    _admin: str = Depends(require_admin_auth),
):
    """List consultation requests for administrator review."""
    return {"requests": get_consultation_requests(status=status)}


@app.patch("/admin/consultations/{consultation_id}")
def admin_update_consultation(
    consultation_id: int,
    payload: AdminConsultationStatusIn,
    admin_user: str = Depends(require_admin_auth),
):
    """Accept, reject, complete, or cancel a pending consultation request."""
    try:
        updated = update_consultation_status(
            consultation_id=consultation_id,
            new_status=payload.status,
            admin_notes=payload.admin_notes,
            actor=admin_user,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not updated:
        raise HTTPException(status_code=404, detail="Consultation request not found.")
    return updated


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


@app.get("/ai/status")
def ai_status(request: Request, probe: bool = True):
    """Report LLM configuration and optionally run a safe live connectivity probe."""
    enforce_ai_rate_limit(request, scope="ai_status")
    if probe:
        return check_llm_connectivity()
    client, model, provider = get_llm_client()
    return {
        "configured": client is not None,
        "provider": provider,
        "model": model,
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
