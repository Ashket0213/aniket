# backend/document_schemas.py
"""
Pydantic schemas, constants, and LLM JSON validation helpers for
AI-Powered Legal Document Intelligence.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

NOT_SPECIFIED = "Not specified in document."

CLAUSE_CATEGORIES = [
    "Parties and definitions",
    "Scope of agreement",
    "Payment terms",
    "Rights and obligations",
    "Confidentiality",
    "Indemnity",
    "Liability",
    "Termination",
    "Renewal",
    "Dispute resolution",
    "Jurisdiction",
    "Governing law",
    "Penalties and damages",
    "Force majeure",
    "Intellectual property",
    "Non-compete and non-solicitation",
    "General provisions",
]


class PageSegment(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str
    extraction_method: Literal["pymupdf", "ocr", "docx", "txt"]
    char_count: int = Field(..., ge=0)
    ocr_applied: bool = False


class ExtractedDocument(BaseModel):
    filename: str
    file_type: Literal["pdf", "docx", "txt"]
    file_size_bytes: int = Field(..., ge=0)
    page_count: int = Field(..., ge=1)
    full_text: str
    pages: list[PageSegment]
    ocr_used: bool = False
    ocr_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    document_title: str = NOT_SPECIFIED
    document_type: str = NOT_SPECIFIED
    parties_involved: list[str] = Field(default_factory=list)
    purpose_of_agreement: str = NOT_SPECIFIED
    important_dates: list[str] = Field(default_factory=list)
    financial_terms: str = NOT_SPECIFIED
    main_obligations: list[str] = Field(default_factory=list)
    rights_of_each_party: list[str] = Field(default_factory=list)
    important_conditions: list[str] = Field(default_factory=list)
    confidentiality_provisions: str = NOT_SPECIFIED
    termination_conditions: str = NOT_SPECIFIED
    dispute_resolution: str = NOT_SPECIFIED
    governing_law_and_jurisdiction: str = NOT_SPECIFIED
    missing_or_ambiguous_provisions: list[str] = Field(default_factory=list)
    executive_summary: str = ""
    grounding_notes: list[str] = Field(default_factory=list)


class ExtractedClause(BaseModel):
    clause_id: str
    title: str
    category: str
    original_text: str
    explanation: str
    legal_significance: str = ""
    potential_concerns: str = ""
    suggested_questions: list[str] = Field(default_factory=list)
    importance: Literal["High", "Medium", "Low"] = "Medium"
    page_number: int = Field(..., ge=1)
    char_start: int | None = None
    char_end: int | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    grounding_verified: bool = True


class RiskFinding(BaseModel):
    risk_id: str
    title: str
    category: str
    risk_level: Literal["Low", "Medium", "High"]
    supporting_text: str
    page_number: int | None = None
    explanation: str
    why_attention_deserved: str
    potential_impact: str = ""
    suggested_lawyer_question: str
    suggested_action: str = ""
    detection_source: Literal["deterministic_rule", "llm_interpretation", "hybrid"]
    confirmed_document_fact: str
    ai_interpretation: str
    professional_review_note: str


class DocumentChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class DocumentCitation(BaseModel):
    page_number: int
    excerpt: str
    score: float = 0.0


class DocumentChatResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    grounded: bool
    found_in_document: bool
    citations: list[DocumentCitation] = Field(default_factory=list)
    llm_used: bool = False
    disclaimer: str


class ClauseComparisonItem(BaseModel):
    change_type: Literal["added", "removed", "modified"]
    category: str
    title: str
    original_text: str = ""
    revised_text: str = ""
    original_page: int | None = None
    revised_page: int | None = None
    diff_summary: str = ""
    semantic_impact: str = ""
    risk_implication: str = ""


class DocumentCompareResponse(BaseModel):
    original_filename: str
    revised_filename: str
    original_pages: int
    revised_pages: int
    summary_of_changes: list[str] = Field(default_factory=list)
    added_clauses: list[ClauseComparisonItem] = Field(default_factory=list)
    removed_clauses: list[ClauseComparisonItem] = Field(default_factory=list)
    modified_clauses: list[ClauseComparisonItem] = Field(default_factory=list)
    changed_financial_terms: list[str] = Field(default_factory=list)
    changed_dates: list[str] = Field(default_factory=list)
    changed_responsibilities: list[str] = Field(default_factory=list)
    changed_termination_conditions: list[str] = Field(default_factory=list)
    newly_introduced_risks: list[str] = Field(default_factory=list)
    removed_protections: list[str] = Field(default_factory=list)
    llm_used: bool = False
    disclaimer: str


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Safely extract the first valid JSON object from an LLM response."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None
