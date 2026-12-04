# backend/document_analysis.py
"""
AI-Powered Legal Document Intelligence for LawBot 2.0.
Provides:
- Grounded 12-field structured summarization
- Traceable clause extraction with page & offset grounding
- Hybrid deterministic + LLM legal risk analysis
- Document-scoped chunking and conversational Q&A (completely separate from global LegalBERT)
- Side-by-side document comparison
- ReportLab PDF report generation
"""

from __future__ import annotations

import difflib
import re
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.document_ocr import extract_document_content, extract_text_from_pdf
from backend.document_schemas import (
    CLAUSE_CATEGORIES,
    NOT_SPECIFIED,
    ClauseComparisonItem,
    DocumentChatResponse,
    DocumentCitation,
    DocumentCompareResponse,
    DocumentSummary,
    ExtractedClause,
    ExtractedDocument,
    RiskFinding,
    extract_json_object,
)
from backend.llm_client import get_llm_client

DOCUMENT_DISCLAIMER = (
    "This AI-generated document analysis is provided for informational and educational "
    "purposes only. It is not legal advice, and risk indicators are not definitive legal "
    "judgments. Please consult a qualified legal professional before relying on or signing "
    "any legal agreement."
)


def _get_llm_client():
    """Get the configured LLM client (Gemini or OpenAI) via the shared factory."""
    client, model, _provider = get_llm_client()
    return client, model


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _locate_supporting_span(
    snippet: str,
    extracted: ExtractedDocument,
    preferred_page: int | None = None,
) -> tuple[int, int | None, int | None, str] | None:
    """
    Verify that a clause or risk snippet actually exists in the extracted document text.
    Returns (page_number, char_start, char_end, verified_text) or None if unverified.
    """
    clean_snip = _normalize_ws(snippet)
    if len(clean_snip) < 12:
        return None

    ordered_pages = list(extracted.pages)
    if preferred_page:
        ordered_pages.sort(key=lambda p: 0 if p.page_number == preferred_page else 1)

    # 1. Exact or case-insensitive substring check
    for page in ordered_pages:
        idx = page.text.find(snippet.strip())
        if idx != -1:
            return page.page_number, idx, idx + len(snippet.strip()), page.text[idx : idx + len(snippet.strip())]
        low_idx = page.text.lower().find(clean_snip.lower())
        if low_idx != -1:
            matched = page.text[low_idx : low_idx + len(clean_snip)]
            return page.page_number, low_idx, low_idx + len(matched), matched

    # 2. Anchor prefix/suffix match in whitespace-normalized page text
    probe = clean_snip[:70].lower()
    for page in ordered_pages:
        norm_page = _normalize_ws(page.text)
        pos = norm_page.lower().find(probe)
        if pos != -1:
            segment = norm_page[pos : pos + min(len(clean_snip), 450)]
            return page.page_number, None, None, segment

    # 3. Token overlap fallback against sentences/paragraphs in pages
    snip_tokens = set(re.findall(r"[a-z0-9]{3,}", clean_snip.lower()))
    if len(snip_tokens) < 4:
        return None
    best_score = 0.0
    best_match: tuple[int, str] | None = None
    for page in ordered_pages:
        for para in re.split(r"\n\s*\n|(?<=[.!?])\s+", page.text):
            p_clean = _normalize_ws(para)
            if len(p_clean) < 20:
                continue
            p_tokens = set(re.findall(r"[a-z0-9]{3,}", p_clean.lower()))
            if not p_tokens:
                continue
            overlap = len(snip_tokens & p_tokens) / max(len(snip_tokens), 1)
            if overlap > best_score:
                best_score = overlap
                best_match = (page.page_number, p_clean[:500])

    if best_match and best_score >= 0.55:
        return best_match[0], None, None, best_match[1]
    return None


# ---------------------------------------------------------------------------
# Deterministic Legal NLP Helpers (Grounded Fallbacks & Hybrid Rules)
# ---------------------------------------------------------------------------

_CLAUSE_KEYWORD_MAP: list[tuple[str, str, list[str], str]] = [
    ("Parties and definitions", "Medium", ["party", "parties", "hereinafter", "between", "definitions", "means"], "Identifies the contracting parties and defined terms used across the document."),
    ("Scope of agreement", "Medium", ["scope", "services", "purpose", "subject matter", "deliverables", "engaged to"], "Defines the scope of work, deliverables, or subject matter covered by the agreement."),
    ("Payment terms", "High", ["payment", "fee", "fees", "consideration", "rent", "salary", "invoice", "rs.", "inr", "usd", "$", "₹"], "Sets out payment amounts, billing schedule, currency, or invoicing obligations."),
    ("Rights and obligations", "Medium", ["shall", "obligation", "obligations", "rights", "duties", "responsibilities", "covenant"], "Specifies enforceable duties, rights, and operational responsibilities of the parties."),
    ("Confidentiality", "High", ["confidential", "confidentiality", "non-disclosure", "proprietary", "trade secret"], "Restricts unauthorized disclosure or misuse of confidential or proprietary information."),
    ("Indemnity", "High", ["indemnify", "indemnification", "hold harmless", "indemnity"], "Allocates responsibility for compensating losses, third-party claims, or legal costs."),
    ("Liability", "High", ["liability", "liable", "limitation of liability", "consequential damages", "cap on liability", "unlimited liability"], "Defines limits, exclusions, or exposure for contractual and legal liability."),
    ("Termination", "High", ["terminate", "termination", "cancel", "notice period", "breach", "cure period", "expiry"], "Specifies when and how either party may end the agreement and any required notice."),
    ("Renewal", "Medium", ["renew", "renewal", "auto-renew", "automatic renewal", "extension", "term of this agreement"], "Governs the initial duration and how the agreement renews or extends."),
    ("Dispute resolution", "High", ["arbitration", "mediation", "conciliation", "dispute resolution", "arbitrator"], "Establishes the mechanism (such as arbitration or mediation) to resolve disputes."),
    ("Jurisdiction", "High", ["jurisdiction", "courts at", "courts of", "exclusive jurisdiction", "venue"], "Designates which courts have authority to hear disputes arising under the agreement."),
    ("Governing law", "Medium", ["governed by", "governing law", "laws of india", "applicable law", "construed in accordance"], "Identifies the legal system or statutory law governing interpretation of the contract."),
    ("Penalties and damages", "High", ["penalty", "liquidated damages", "forfeit", "forfeiture", "interest at", "fine", "default interest"], "Describes financial penalties, liquidated damages, or forfeiture triggered by breach or delay."),
    ("Force majeure", "Low", ["force majeure", "act of god", "beyond reasonable control", "natural disaster", "pandemic"], "Excuses non-performance caused by extraordinary events outside the parties' control."),
    ("Intellectual property", "High", ["intellectual property", "copyright", "trademark", "patent", "ownership of work", "ip rights"], "Allocates ownership and licensing rights over created works, trademarks, or inventions."),
    ("Non-compete and non-solicitation", "High", ["non-compete", "non compete", "non-solicitation", "non solicitation", "restraint of trade", "solicit"], "Restricts competitive business activity or solicitation of clients and employees."),
]


_CLAUSE_INTERPRETATION_META: dict[str, tuple[str, str, str]] = {
    "Payment terms": (
        "Establishes enforceable consideration and payment timing.",
        "Ambiguous milestones or steep late-interest rates can create financial disputes.",
        "Are invoice approval criteria, due dates, and late-payment charges clearly capped?",
    ),
    "Liability": (
        "Allocates maximum financial exposure in case of breach or third-party claims.",
        "Uncapped or consequential liability can exceed the contract's value.",
        "Should liability be capped at fees paid and exclude indirect damages?",
    ),
    "Indemnity": (
        "Shifts defense costs and losses from third-party claims onto one party.",
        "Broad unilateral indemnities can cover losses beyond your direct fault.",
        "Is indemnification mutual and limited to third-party claims from gross negligence or willful breach?",
    ),
    "Termination": (
        "Controls how and when either party can exit the legal relationship.",
        "One-sided immediate termination or missing cure periods creates operational risk.",
        "Are notice periods, cure windows, and post-termination payment rights balanced?",
    ),
    "Confidentiality": (
        "Protects sensitive business, technical, or personal information from disclosure.",
        "Missing survival duration or overly broad exclusions can weaken protection.",
        "How long do confidentiality obligations survive after termination, and are standard exceptions included?",
    ),
    "Dispute resolution": (
        "Sets the forum and procedure (arbitration/mediation/court) for resolving conflicts.",
        "Unclear seat of arbitration or unilateral arbitrator appointment can raise litigation costs.",
        "Is the arbitration seat, governing rules, and cost-sharing mechanism acceptable?",
    ),
}


def _clause_interpretation_details(cat: str) -> tuple[str, str, list[str]]:
    if cat in _CLAUSE_INTERPRETATION_META:
        sig, concern, q = _CLAUSE_INTERPRETATION_META[cat]
        return sig, concern, [q]
    return (
        f"Defines operative terms under {cat}.",
        "Verify wording reflects the commercial intent and balances obligations between parties.",
        [f"Does this {cat.lower()} clause require clarification or mutual balance before signing?"],
    )


def _classify_clause_category(text: str) -> tuple[str, str, str]:
    low = text.lower()
    best_cat = "General provisions"
    best_imp = "Medium"
    best_exp = "Contains general contractual terms extracted from the document."
    best_hits = 0
    for cat, imp, kws, exp in _CLAUSE_KEYWORD_MAP:
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
            best_imp = imp
            best_exp = exp
    return best_cat, best_imp, best_exp


def extract_clauses_deterministic(extracted: ExtractedDocument) -> list[ExtractedClause]:
    """Deterministically segment and classify traceable clauses with page & offset spans."""
    clauses: list[ExtractedClause] = []
    seen_snippets: set[str] = set()

    heading_pattern = re.compile(
        r"^(?:(?:\d+(?:\.\d+)*\.?|[A-Z]\.|Clause\s+\d+|Section\s+\d+|Article\s+\d+)[\s:.\-]+)(.+)$",
        re.IGNORECASE,
    )

    clause_split_re = re.compile(
        r"\n\s*\n|\n(?=\s*(?:\d+(?:\.\d+)*\.|[A-Z]\.|Clause\s+\d+|Section\s+\d+|Article\s+\d+)\s+)",
        re.IGNORECASE,
    )

    clause_idx = 1
    for page in extracted.pages:
        raw_blocks = clause_split_re.split(page.text)
        search_cursor = 0
        for block in raw_blocks:
            block_clean = block.strip()
            if len(block_clean) < 35:
                continue

            pos = page.text.find(block_clean, search_cursor)
            if pos == -1:
                pos = page.text.find(block_clean)
            char_start = pos if pos != -1 else None
            char_end = (pos + len(block_clean)) if pos != -1 else None
            if pos != -1:
                search_cursor = pos + len(block_clean)

            first_line = block_clean.splitlines()[0].strip()
            cat, imp, default_exp = _classify_clause_category(block_clean)
            if cat == "General provisions" and not heading_pattern.match(first_line):
                continue

            norm_key = _normalize_ws(block_clean)[:140].lower()
            if norm_key in seen_snippets:
                continue
            seen_snippets.add(norm_key)

            m = heading_pattern.match(first_line)
            if m and len(first_line) <= 110:
                title = first_line[:90]
            else:
                title = f"{cat} (Page {page.page_number})"

            sig, concern, sug_qs = _clause_interpretation_details(cat)
            clauses.append(
                ExtractedClause(
                    clause_id=f"C-{clause_idx:02d}",
                    title=title,
                    category=cat,
                    original_text=block_clean[:1200],
                    explanation=default_exp,
                    legal_significance=sig,
                    potential_concerns=concern,
                    suggested_questions=sug_qs,
                    importance=imp,  # type: ignore[arg-type]
                    page_number=page.page_number,
                    char_start=char_start,
                    char_end=char_end,
                    confidence=0.78 if cat != "General provisions" else 0.62,
                    grounding_verified=True,
                )
            )
            clause_idx += 1
            if len(clauses) >= 24:
                return clauses

    return clauses


def _extract_dates_from_text(text: str) -> list[str]:
    patterns = [
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?),?\s+\d{4}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b\d{4}-\d{2}-\d{2}\b",
    ]
    found: list[str] = []
    for pat in patterns:
        for m in re.findall(pat, text, flags=re.IGNORECASE):
            val = _normalize_ws(m)
            if val not in found:
                found.append(val)
    return found[:12]


def _extract_financial_snippets(text: str) -> str:
    matches = re.findall(
        r"[^.\n]*(?:INR|Rs\.?|₹|USD|\$|EUR|€)\s*[\d,]+(?:\.\d+)?[^.\n]*",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = [_normalize_ws(m) for m in matches[:4]]
    return "; ".join(cleaned) if cleaned else NOT_SPECIFIED


def _extract_parties_deterministic(text: str) -> list[str]:
    parties: list[str] = []
    head = _normalize_ws(text[:3500])
    # Match "between <Party A> [(Role)] and <Party B> [(Role)]" using case-sensitive party starts
    pair_pat = re.compile(
        r"\b(?:[Bb]etween|[Bb]y\s+and\s+[Bb]etween)\s+"
        r"([A-Z][A-Za-z0-9 &.,'-]{2,70}?)\s*(?:\([^)]+\))?\s+"
        r"(?:and|AND)\s+"
        r"([A-Z][A-Za-z0-9 &.,'-]{2,70}?)\s*(?:\([^)]+\)|,|hereinafter|called|referred|\.|;)"
    )
    for m in pair_pat.findall(head):
        for raw_party in m:
            candidate = _normalize_ws(raw_party).strip(",.;")
            if 3 <= len(candidate) <= 80 and candidate not in parties:
                parties.append(candidate)

    if not parties:
        single_pat = re.compile(
            r"\b(?:[Bb]etween|[Bb]y\s+and\s+[Bb]etween)\s+([A-Z][A-Za-z0-9 &.,'-]{2,70}?)\s*(?:\([^)]+\)|,|hereinafter)"
        )
        for m in single_pat.findall(head):
            candidate = _normalize_ws(m).strip(",.;")
            if 3 <= len(candidate) <= 80 and candidate not in parties:
                parties.append(candidate)
    return parties[:6]


def _first_matching_sentence(text: str, keywords: list[str]) -> str:
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        s_clean = _normalize_ws(sent)
        if len(s_clean) < 15:
            continue
        low = s_clean.lower()
        if any(kw in low for kw in keywords):
            return s_clean[:400]
    return NOT_SPECIFIED


def build_deterministic_summary(
    extracted: ExtractedDocument,
    clauses: list[ExtractedClause],
) -> DocumentSummary:
    """Grounded extractive summary used when no LLM API key is configured or as validation base."""
    text = extracted.full_text
    lines = [l.strip() for l in extracted.pages[0].text.splitlines() if l.strip()]
    first_heading = lines[0][:140] if lines else NOT_SPECIFIED
    if first_heading.startswith("--- Page"):
        first_heading = lines[1][:140] if len(lines) > 1 else NOT_SPECIFIED

    doc_type = NOT_SPECIFIED
    low_head = text[:1200].lower()
    for label, kws in [
        ("Non-Disclosure Agreement (NDA)", ["non-disclosure", "nda", "confidentiality agreement"]),
        ("Lease / Rental Agreement", ["lease agreement", "rent agreement", "landlord", "tenant", "lessor", "lessee"]),
        ("Service Agreement", ["master services", "service agreement", "software agreement", "statement of work"]),
        ("Employment Agreement", ["employment agreement", "offer of employment", "appointment letter", "annual ctc"]),
        ("Legal Notice", ["legal notice", "under instructions from my client"]),
        ("Affidavit", ["affidavit", "solemnly affirm", "deponent"]),
        ("Agreement / Contract", ["agreement", "contract", "memorandum of understanding"]),
    ]:
        if any(kw in low_head for kw in kws):
            doc_type = label
            break

    parties = _extract_parties_deterministic(text)
    dates = _extract_dates_from_text(text)
    financial = _extract_financial_snippets(text)
    termination = _first_matching_sentence(text, ["terminate", "termination", "notice period"])
    dispute = _first_matching_sentence(text, ["arbitration", "mediation", "dispute resolution"])
    governing = _first_matching_sentence(text, ["governed by", "governing law", "jurisdiction", "courts at", "courts of"])
    purpose = _first_matching_sentence(text, ["whereas", "purpose of this", "engaged to", "agrees to provide", "lease"])

    obligations = [
        c.original_text[:240]
        for c in clauses
        if c.category in {"Rights and obligations", "Payment terms", "Scope of agreement", "Confidentiality"}
    ][:4]
    rights = [
        c.original_text[:240]
        for c in clauses
        if "right" in c.original_text.lower() or "entitled" in c.original_text.lower()
    ][:4]
    conditions = [
        c.original_text[:240]
        for c in clauses
        if c.category in {"Termination", "Renewal", "Force majeure", "Penalties and damages"}
    ][:4]

    confidentiality = _first_matching_sentence(text, ["confidential", "non-disclosure", "proprietary information"])
    missing_or_ambiguous: list[str] = []
    full_low = text.lower()
    if confidentiality == NOT_SPECIFIED:
        missing_or_ambiguous.append("Confidentiality / non-disclosure provision not located.")
    if financial == NOT_SPECIFIED and "payment" not in full_low:
        missing_or_ambiguous.append("Explicit payment terms or monetary amounts not located.")
    if termination == NOT_SPECIFIED:
        missing_or_ambiguous.append("Termination notice or exit conditions not located.")
    if dispute == NOT_SPECIFIED:
        missing_or_ambiguous.append("Dispute resolution mechanism (arbitration/mediation) not located.")
    if governing == NOT_SPECIFIED:
        missing_or_ambiguous.append("Governing law and court jurisdiction not located.")
    if not dates:
        missing_or_ambiguous.append("Specific execution or effective calendar dates not located.")

    exec_summary = (
        f"Extracted {extracted.page_count} page(s) from {extracted.filename} "
        f"({extracted.file_type.upper()}"
        + (f", OCR applied on pages {extracted.ocr_pages}" if extracted.ocr_used else "")
        + "). "
        f"Document type identified as {doc_type}. "
        f"Identified {len(clauses)} traceable clause(s) grounded in the uploaded text."
    )

    return DocumentSummary(
        document_title=first_heading or NOT_SPECIFIED,
        document_type=doc_type,
        parties_involved=parties,
        purpose_of_agreement=purpose,
        important_dates=dates,
        financial_terms=financial,
        main_obligations=obligations,
        rights_of_each_party=rights,
        important_conditions=conditions,
        confidentiality_provisions=confidentiality,
        termination_conditions=termination,
        dispute_resolution=dispute,
        governing_law_and_jurisdiction=governing,
        missing_or_ambiguous_provisions=missing_or_ambiguous,
        executive_summary=exec_summary,
        grounding_notes=[
            "Summary generated directly from extracted document text (deterministic extractive mode)."
        ],
    )


def summarize_document_with_ai(
    extracted: ExtractedDocument,
    clauses: list[ExtractedClause],
) -> tuple[DocumentSummary, bool]:
    """
    Generate a grounded 12-field structured summary via the configured LLM,
    falling back to deterministic grounded extraction when no API key is configured.
    """
    base_summary = build_deterministic_summary(extracted, clauses)
    client, model = _get_llm_client()
    if client is None:
        return base_summary, False

    max_chars = 28000
    doc_excerpt = extracted.full_text[:max_chars]
    truncated_note = " [TRUNCATED FOR CONTEXT]" if len(extracted.full_text) > max_chars else ""

    prompt = f"""Analyze the uploaded legal document and return a STRICT JSON object with these exact keys:
- "document_title": string (or "{NOT_SPECIFIED}")
- "document_type": string (or "{NOT_SPECIFIED}")
- "parties_involved": array of strings (empty array [] if absent)
- "purpose_of_agreement": string (or "{NOT_SPECIFIED}")
- "important_dates": array of strings (empty array [] if absent)
- "financial_terms": string (or "{NOT_SPECIFIED}")
- "main_obligations": array of strings (empty array [] if absent)
- "rights_of_each_party": array of strings (empty array [] if absent)
- "important_conditions": array of strings (empty array [] if absent)
- "confidentiality_provisions": string (or "{NOT_SPECIFIED}")
- "termination_conditions": string (or "{NOT_SPECIFIED}")
- "dispute_resolution": string (or "{NOT_SPECIFIED}")
- "governing_law_and_jurisdiction": string (or "{NOT_SPECIFIED}")
- "missing_or_ambiguous_provisions": array of strings noting absent or vague clauses
- "executive_summary": 2-4 factual paragraphs grounded strictly in the document text.

CRITICAL GROUNDING RULES:
1. Only state facts explicitly present in the document text below.
2. NEVER invent dates, amounts, party names, statutes, or jurisdictions.
3. If any field is not stated in the document, use "{NOT_SPECIFIED}" (or [] for list fields).

Filename: {extracted.filename}{truncated_note}
Document text:
\"\"\"
{doc_excerpt}
\"\"\""""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise legal document analyst. Output valid JSON only, strictly grounded in the provided document.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=1800,
            temperature=0.1,
        )
        raw = completion.choices[0].message.content or ""
        parsed = extract_json_object(raw)
        if not parsed:
            base_summary.grounding_notes.append(
                "AI output was not valid JSON; reverted to deterministic grounded summary."
            )
            return base_summary, False

        def _str_field(k: str, fallback: str) -> str:
            val = parsed.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
            return fallback or NOT_SPECIFIED

        def _list_field(k: str) -> list[str]:
            val = parsed.get(k)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip() and val.strip() != NOT_SPECIFIED:
                return [val.strip()]
            return []

        summary = DocumentSummary(
            document_title=_str_field("document_title", base_summary.document_title),
            document_type=_str_field("document_type", base_summary.document_type),
            parties_involved=_list_field("parties_involved") or base_summary.parties_involved,
            purpose_of_agreement=_str_field("purpose_of_agreement", NOT_SPECIFIED),
            important_dates=_list_field("important_dates") or base_summary.important_dates,
            financial_terms=_str_field("financial_terms", NOT_SPECIFIED),
            main_obligations=_list_field("main_obligations"),
            rights_of_each_party=_list_field("rights_of_each_party"),
            important_conditions=_list_field("important_conditions"),
            confidentiality_provisions=_str_field("confidentiality_provisions", base_summary.confidentiality_provisions),
            termination_conditions=_str_field("termination_conditions", NOT_SPECIFIED),
            dispute_resolution=_str_field("dispute_resolution", NOT_SPECIFIED),
            governing_law_and_jurisdiction=_str_field("governing_law_and_jurisdiction", NOT_SPECIFIED),
            missing_or_ambiguous_provisions=_list_field("missing_or_ambiguous_provisions") or base_summary.missing_or_ambiguous_provisions,
            executive_summary=_str_field("executive_summary", base_summary.executive_summary),
            grounding_notes=[
                "Structured summary generated from extracted document text using configured LLM and validated against schema."
            ],
        )
        return summary, True
    except Exception as exc:
        base_summary.grounding_notes.append(
            f"LLM summarization unavailable ({type(exc).__name__}); used deterministic grounded summary."
        )
        return base_summary, False


def extract_clauses_with_ai(extracted: ExtractedDocument) -> tuple[list[ExtractedClause], bool]:
    """
    Hybrid clause extraction:
    - Uses LLM to identify & explain clauses when configured, then strictly verifies
      each clause's original_text against extracted document pages.
    - Merges / falls back to deterministic traceable clauses so no clause is ever fabricated.
    """
    det_clauses = extract_clauses_deterministic(extracted)
    client, model = _get_llm_client()
    if client is None:
        return det_clauses, False

    prompt = f"""Extract the key legal clauses from the document below and return a STRICT JSON object:
{{
  "clauses": [
    {{
      "title": "short clause title",
      "category": "one of: {', '.join(CLAUSE_CATEGORIES)}",
      "original_text": "EXACT verbatim quote copied from the document (max 600 chars)",
      "explanation": "simple-English explanation of what this clause does",
      "legal_significance": "why this clause matters legally",
      "potential_concerns": "practical concern or ambiguity, if any",
      "suggested_questions": ["1-2 questions to ask a lawyer about this clause"],
      "importance": "High | Medium | Low",
      "page_number": 1,
      "confidence": 0.9
    }}
  ]
}}

STRICT GROUNDING RULES:
- "original_text" MUST be copied verbatim from the document text.
- NEVER invent a clause that does not appear in the document.
- Return at most 18 clauses.

Document text:
\"\"\"
{extracted.full_text[:28000]}
\"\"\""""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You extract legal clauses verbatim and output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=2200,
            temperature=0.1,
        )
        parsed = extract_json_object(completion.choices[0].message.content or "")
        raw_clauses = parsed.get("clauses") if parsed else None
        if not isinstance(raw_clauses, list):
            return det_clauses, False

        verified: list[ExtractedClause] = []
        seen_spans: set[str] = set()
        for idx, item in enumerate(raw_clauses, start=1):
            if not isinstance(item, dict):
                continue
            orig = str(item.get("original_text") or "").strip()
            pref_page = item.get("page_number")
            pref_page_int = int(pref_page) if isinstance(pref_page, int) and pref_page >= 1 else None
            span = _locate_supporting_span(orig, extracted, preferred_page=pref_page_int)
            if not span:
                # Reject unverified/hallucinated clauses
                continue
            page_num, c_start, c_end, verified_text = span
            key = _normalize_ws(verified_text)[:120].lower()
            if key in seen_spans:
                continue
            seen_spans.add(key)

            imp = str(item.get("importance") or "Medium").strip().title()
            if imp not in ("High", "Medium", "Low"):
                imp = "Medium"
            cat = str(item.get("category") or "").strip()
            if cat not in CLAUSE_CATEGORIES:
                cat, _, _ = _classify_clause_category(verified_text)

            try:
                conf = float(item.get("confidence", 0.85))
            except (TypeError, ValueError):
                conf = 0.85
            conf = max(0.0, min(1.0, conf))

            sig_def, concern_def, qs_def = _clause_interpretation_details(cat)
            raw_qs = item.get("suggested_questions")
            sug_qs = [str(q).strip() for q in raw_qs if str(q).strip()][:3] if isinstance(raw_qs, list) and raw_qs else qs_def
            verified.append(
                ExtractedClause(
                    clause_id=f"C-{len(verified) + 1:02d}",
                    title=str(item.get("title") or cat)[:120],
                    category=cat,
                    original_text=verified_text,
                    explanation=str(item.get("explanation") or "Extracted and verified against document text.").strip(),
                    legal_significance=str(item.get("legal_significance") or sig_def).strip(),
                    potential_concerns=str(item.get("potential_concerns") or concern_def).strip(),
                    suggested_questions=sug_qs,
                    importance=imp,  # type: ignore[arg-type]
                    page_number=page_num,
                    char_start=c_start,
                    char_end=c_end,
                    confidence=round(conf, 2),
                    grounding_verified=True,
                )
            )

        return (verified if verified else det_clauses), bool(verified)
    except Exception:
        return det_clauses, False


# ---------------------------------------------------------------------------
# Hybrid Risk Analysis (Deterministic Rules + Optional LLM Interpretation)
# ---------------------------------------------------------------------------

_DETERMINISTIC_RISK_RULES: list[dict[str, Any]] = [
    {
        "id": "R-UNLIMITED-LIAB",
        "title": "Potentially Unlimited or Uncapped Liability",
        "category": "Liability",
        "risk_level": "High",
        "pattern": re.compile(
            r"(?:unlimited\s+liability|without\s+any\s+limit(?:ation)?\s+of\s+liability|"
            r"liable\s+for\s+all\s+(?:direct,\s*indirect,?\s*and\s*)?consequential\s+damages|"
            r"no\s+cap\s+on\s+liability)",
            re.IGNORECASE,
        ),
        "explanation": "The clause appears to impose uncapped or consequential damages liability without a stated monetary limit.",
        "why": "Without a liability cap, a party may face financial exposure disproportionate to the contract value.",
        "question": "Can we add a mutual monetary cap on liability (for example, fees paid over 12 months) and exclude indirect/consequential damages?",
    },
    {
        "id": "R-BROAD-INDEMNITY",
        "title": "Broad or One-Sided Indemnification Clause",
        "category": "Indemnity",
        "risk_level": "High",
        "pattern": re.compile(
            r"(?:indemnify\s+and\s+hold\s+harmless[^.]{0,180}(?:any\s+and\s+all|whatsoever|indirect|third[\s-]party|regardless\s+of\s+fault))",
            re.IGNORECASE,
        ),
        "explanation": "The indemnity wording covers broad categories of claims or losses without clear fault or notice boundaries.",
        "why": "Overly broad indemnity can shift third-party, legal, or counterparty losses onto one party even outside its direct breach.",
        "question": "Should this indemnity be mutual, capped, and limited to third-party claims arising from gross negligence or willful misconduct?",
    },
    {
        "id": "R-ONESIDED-TERM",
        "title": "Potentially One-Sided Termination Right",
        "category": "Termination",
        "risk_level": "Medium",
        "pattern": re.compile(
            r"(?:(?:company|licensor|landlord|employer|provider|client)\s+may\s+terminate[^.]{0,160}(?:at\s+any\s+time|without\s+cause|sole\s+discretion|without\s+notice|immediately))",
            re.IGNORECASE,
        ),
        "explanation": "One named party appears to hold immediate or convenience termination rights that may not be reciprocal.",
        "why": "Asymmetric termination rights can leave the other party exposed to abrupt cancellation after investing time or resources.",
        "question": "Are termination notice periods and termination-for-convenience rights reciprocal for both parties, and are accrued fees protected?",
    },
    {
        "id": "R-PENALTY",
        "title": "Substantial Penalty, Forfeiture, or Default Interest",
        "category": "Penalties and damages",
        "risk_level": "High",
        "pattern": re.compile(
            r"(?:forfeit(?:ure)?\s+of\s+(?:the\s+)?(?:entire|full|security)\s+deposit|"
            r"liquidated\s+damages\s+of[^.]{0,120}|"
            r"penalty\s+of[^.]{0,120}|"
            r"interest\s+at\s+(?:2[0-9]|3[0-9]|[4-9]\d)%)",
            re.IGNORECASE,
        ),
        "explanation": "The text contains forfeiture, liquidated damages, or high default interest provisions.",
        "why": "Excessive penalties or blanket deposit forfeitures may be disputed or create steep financial consequences for minor delays.",
        "question": "Is this penalty or forfeiture proportional to actual loss, and is there a cure period before it applies?",
    },
    {
        "id": "R-AUTO-RENEWAL",
        "title": "Automatic Renewal or Lock-In Term",
        "category": "Renewal",
        "risk_level": "Medium",
        "pattern": re.compile(
            r"(?:automatically\s+renew(?:ed)?|auto[\s-]?renewal|lock[\s-]?in\s+period)[^.]{0,160}",
            re.IGNORECASE,
        ),
        "explanation": "The agreement contains an automatic renewal or lock-in commitment.",
        "why": "Missing an opt-out notice window can unintentionally bind a party to another full term.",
        "question": "What is the exact deadline and notice method required to opt out of automatic renewal or exit a lock-in period?",
    },
    {
        "id": "R-NON-COMPETE",
        "title": "Restrictive Non-Compete / Non-Solicitation Covenant",
        "category": "Non-compete and non-solicitation",
        "risk_level": "High",
        "pattern": re.compile(
            r"(?:non[\s-]?compete|shall\s+not\s+(?:directly\s+or\s+indirectly\s+)?(?:compete|engage\s+in\s+any\s+similar\s+business)|non[\s-]?solicitation)[^.]{0,180}",
            re.IGNORECASE,
        ),
        "explanation": "The document includes post-term or ongoing restrictions on competition or solicitation.",
        "why": "Post-termination restraints of trade face strict enforceability scrutiny under Indian law (e.g., Section 27, Indian Contract Act) and overly broad terms create risk.",
        "question": "Are the duration, geographic scope, and post-termination restrictions enforceable and narrowly tailored?",
    },
    {
        "id": "R-PAYMENT-AMBIG",
        "title": "Unclear Payment Schedule or Withholding Discretion",
        "category": "Payment terms",
        "risk_level": "Medium",
        "pattern": re.compile(
            r"(?:payment[^.]{0,120}(?:sole\s+discretion|subject\s+to\s+satisfaction|as\s+may\s+be\s+decided)|"
            r"deduct\s+any\s+amount\s+without\s+notice)",
            re.IGNORECASE,
        ),
        "explanation": "Payment or deduction conditions appear tied to subjective discretion or unnotified set-offs.",
        "why": "Subjective payment triggers can delay compensation or enable unilateral deductions.",
        "question": "Can payment milestones be tied to objective acceptance criteria and clear invoice due dates?",
    },
    {
        "id": "R-AMBIGUOUS-LANG",
        "title": "Ambiguous or Open-Ended Performance Language",
        "category": "Rights and obligations",
        "risk_level": "Low",
        "pattern": re.compile(
            r"(?:within\s+a\s+reasonable\s+time|from\s+time\s+to\s+time\s+as\s+may\s+be\s+(?:decided|determined)|"
            r"at\s+(?:its|their)\s+sole\s+and\s+absolute\s+discretion)",
            re.IGNORECASE,
        ),
        "explanation": "The clause relies on open-ended phrases such as 'reasonable time' or 'sole discretion' without measurable standards.",
        "why": "Undefined timelines or unilateral discretion make compliance and breach harder to verify objectively.",
        "question": "Can open-ended timeframes or unilateral discretion be replaced with exact day counts and objective criteria?",
    },
]


def analyze_risks_hybrid(
    extracted: ExtractedDocument,
    clauses: list[ExtractedClause],
    summary: DocumentSummary,
) -> tuple[list[RiskFinding], bool]:
    """
    Hybrid risk detection:
    1. Deterministic pattern rules anchored to exact supporting text and page numbers.
    2. Transparent informational check for absent protective provisions (never treated as legal violations).
    3. Optional LLM contextual interpretation anchored to verified document excerpts.
    """
    findings: list[RiskFinding] = []
    seen_titles: set[str] = set()

    for page in extracted.pages:
        for rule in _DETERMINISTIC_RISK_RULES:
            m = rule["pattern"].search(page.text)
            if not m:
                continue
            # Grab surrounding sentence for clear grounded context
            start = max(0, page.text.rfind(".", 0, m.start()) + 1)
            end = page.text.find(".", m.end())
            if end == -1:
                end = min(len(page.text), m.end() + 180)
            else:
                end += 1
            supporting = _normalize_ws(page.text[start:end])[:500]
            if not supporting:
                supporting = _normalize_ws(m.group(0))
            if rule["title"] in seen_titles:
                continue
            seen_titles.add(rule["title"])

            findings.append(
                RiskFinding(
                    risk_id=rule["id"],
                    title=rule["title"],
                    category=rule["category"],
                    risk_level=rule["risk_level"],
                    supporting_text=supporting,
                    page_number=page.page_number,
                    explanation=rule["explanation"],
                    why_attention_deserved=rule["why"],
                    potential_impact=rule["why"],
                    suggested_lawyer_question=rule["question"],
                    suggested_action=f"Ask counsel: {rule['question']}",
                    detection_source="deterministic_rule",
                    confirmed_document_fact=f'Page {page.page_number} states: "{supporting}"',
                    ai_interpretation=rule["explanation"],
                    professional_review_note=(
                        "Automated risk indicator for review only; not a definitive legal determination."
                    ),
                )
            )

    # Check for absent protective clauses WITHOUT calling them legal violations
    full_low = extracted.full_text.lower()
    if "confidential" not in full_low and "non-disclosure" not in full_low:
        findings.append(
            RiskFinding(
                risk_id="R-ABSENT-CONFIDENTIALITY",
                title="Confidentiality Provision Not Located",
                category="Confidentiality",
                risk_level="Low",
                supporting_text="No confidentiality or non-disclosure clause matched in extracted pages.",
                page_number=None,
                explanation="The uploaded text does not appear to contain an explicit confidentiality or non-disclosure provision.",
                why_attention_deserved="Depending on the transaction, omitting confidentiality terms is not a legal violation, but it may leave sensitive business or personal data unprotected.",
                potential_impact="Sensitive business or client data shared during performance may lack explicit contractual non-disclosure protection.",
                suggested_lawyer_question="Does this transaction require a mutual confidentiality clause to protect sensitive information?",
                suggested_action="Confirm with counsel whether a mutual confidentiality clause should be added.",
                detection_source="deterministic_rule",
                confirmed_document_fact="Keyword scan across all extracted pages found no confidentiality/NDA section.",
                ai_interpretation="Absence of confidentiality language may reflect an intentional short-form document or an omission worth confirming.",
                professional_review_note="Informational gap check — absence of a clause is not a legal violation.",
            )
        )

    if summary.financial_terms == NOT_SPECIFIED and "payment" not in full_low and "fee" not in full_low and "rent" not in full_low:
        findings.append(
            RiskFinding(
                risk_id="R-ABSENT-PAYMENT",
                title="Payment Terms Not Located",
                category="Payment terms",
                risk_level="Medium",
                supporting_text="No explicit payment schedule, fee, or consideration clause was matched in extracted pages.",
                page_number=None,
                explanation="The uploaded text does not state explicit payment amounts, invoicing timelines, or consideration.",
                why_attention_deserved="If this is a commercial or service contract, missing payment mechanics can lead to billing or enforceability disputes.",
                potential_impact="Parties may disagree over pricing, due dates, taxes, or payment conditions.",
                suggested_lawyer_question="Should explicit payment amounts, schedules, and invoicing terms be added or attached as a schedule?",
                suggested_action="Verify whether commercial fees are defined in an attached schedule or need to be added.",
                detection_source="deterministic_rule",
                confirmed_document_fact="Monetary and payment keyword scan found no explicit payment clause.",
                ai_interpretation="May be an intentional non-monetary document (such as an NDA) or a draft missing commercial terms.",
                professional_review_note="Informational gap check — absence of payment terms is not a legal violation.",
            )
        )

    if summary.dispute_resolution == NOT_SPECIFIED and "arbitration" not in full_low and "mediation" not in full_low:
        findings.append(
            RiskFinding(
                risk_id="R-ABSENT-DISPUTE",
                title="Dispute Resolution Mechanism Not Specified",
                category="Dispute resolution",
                risk_level="Low",
                supporting_text="No arbitration, mediation, or formal dispute resolution procedure was located.",
                page_number=None,
                explanation="The document does not specify pre-litigation mediation or arbitration procedures.",
                why_attention_deserved="Without an agreed dispute resolution clause, parties default to ordinary civil court litigation.",
                potential_impact="Disputes may require formal court litigation without structured escalation or arbitration.",
                suggested_lawyer_question="Would a mediation-first or arbitration clause be beneficial for this agreement?",
                suggested_action="Discuss with counsel whether arbitration or mediation is preferable for this contract value.",
                detection_source="deterministic_rule",
                confirmed_document_fact="No arbitration or mediation wording was matched across extracted pages.",
                ai_interpretation="Ordinary courts remain available by default, though ADR terms can save time.",
                professional_review_note="Informational gap check — absence of ADR wording is not a legal violation.",
            )
        )

    if summary.governing_law_and_jurisdiction == NOT_SPECIFIED and "jurisdiction" not in full_low:
        findings.append(
            RiskFinding(
                risk_id="R-ABSENT-JURISDICTION",
                title="Governing Law / Jurisdiction Not Explicitly Stated",
                category="Jurisdiction",
                risk_level="Medium",
                supporting_text="No explicit governing law or court jurisdiction clause was located in the extracted text.",
                page_number=None,
                explanation="The document does not appear to specify which state courts or governing law apply if a dispute arises.",
                why_attention_deserved="While not unlawful, omitting jurisdiction can create uncertainty and added cost over where a dispute may be filed.",
                potential_impact="Cross-city or cross-state parties may face threshold disputes over proper court venue.",
                suggested_lawyer_question="Which courts and governing law should be specified to avoid venue disputes?",
                suggested_action="Confirm applicable Indian state court jurisdiction with legal counsel.",
                detection_source="deterministic_rule",
                confirmed_document_fact="No governing law or court venue clause was identified in the extracted pages.",
                ai_interpretation="Adding an explicit governing law and venue clause often prevents threshold procedural disputes.",
                professional_review_note="Informational gap check — consult a lawyer if cross-city or cross-state parties are involved.",
            )
        )

    if not summary.important_dates:
        findings.append(
            RiskFinding(
                risk_id="R-MISSING-DATES",
                title="No Specific Effective or Execution Dates Identified",
                category="Dates and Term",
                risk_level="Low",
                supporting_text="No standard calendar dates (e.g., effective date, deadline, or expiry date) were detected.",
                page_number=None,
                explanation="Important effective dates, payment deadlines, or expiry dates may be blank or omitted.",
                why_attention_deserved="Missing dates can create ambiguity around when obligations start, renew, or expire.",
                potential_impact="Contract start dates, notice deadlines, or term expiry may be unenforceable or unclear.",
                suggested_lawyer_question="Are all effective dates, notice timelines, and expiry dates properly filled in before execution?",
                suggested_action="Ensure all dates and schedules are completed before signing.",
                detection_source="deterministic_rule",
                confirmed_document_fact="Date extraction did not detect concrete calendar dates in the document text.",
                ai_interpretation="This may be a blank template or draft requiring final dates prior to signing.",
                professional_review_note="Verify execution dates before signing.",
            )
        )

    # Optional LLM contextual risk enrichment (must still verify supporting text!)
    client, model = _get_llm_client()
    llm_used = False
    if client is not None:
        prompt = f"""Review the legal document below and identify up to 5 notable contractual risk points.
Return STRICT JSON:
{{
  "risks": [
    {{
      "title": "concise risk title",
      "category": "one of {', '.join(CLAUSE_CATEGORIES)}",
      "risk_level": "Low | Medium | High",
      "supporting_text": "EXACT quote copied verbatim from the document",
      "page_number": 1,
      "explanation": "what this clause says in plain language",
      "why_attention_deserved": "practical reason a party may want to review or negotiate this",
      "suggested_lawyer_question": "specific question to ask an advocate"
    }}
  ]
}}

RULES:
- Every finding MUST include an exact "supporting_text" copied from the document.
- Do NOT state risk findings as definitive legal judgments or statutory violations.
- Never fabricate quotes.

Document text:
\"\"\"
{extracted.full_text[:24000]}
\"\"\""""
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a cautious legal document reviewer. Output valid JSON only and anchor every finding to exact text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1600,
                temperature=0.1,
            )
            parsed = extract_json_object(completion.choices[0].message.content or "")
            raw_risks = parsed.get("risks") if parsed else None
            if isinstance(raw_risks, list):
                llm_used = True
                for item in raw_risks:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or "").strip()
                    supp = str(item.get("supporting_text") or "").strip()
                    if not title or title in seen_titles:
                        continue
                    pref_p = item.get("page_number")
                    span = _locate_supporting_span(
                        supp,
                        extracted,
                        preferred_page=int(pref_p) if isinstance(pref_p, int) else None,
                    )
                    if not span:
                        continue
                    page_num, _, _, verified_text = span
                    level = str(item.get("risk_level") or "Medium").strip().title()
                    if level not in ("Low", "Medium", "High"):
                        level = "Medium"
                    seen_titles.add(title)
                    expl = str(item.get("explanation") or "").strip()
                    findings.append(
                        RiskFinding(
                            risk_id=f"R-AI-{len(findings) + 1:02d}",
                            title=title[:120],
                            category=str(item.get("category") or "General provisions")[:80],
                            risk_level=level,  # type: ignore[arg-type]
                            supporting_text=verified_text,
                            page_number=page_num,
                            explanation=expl,
                            why_attention_deserved=str(item.get("why_attention_deserved") or "May warrant clarification before signing.").strip(),
                            potential_impact=str(item.get("why_attention_deserved") or "May increase contractual exposure or ambiguity.").strip(),
                            suggested_lawyer_question=str(item.get("suggested_lawyer_question") or "Should this provision be clarified or balanced?").strip(),
                            suggested_action=f"Review with counsel: {str(item.get('suggested_lawyer_question') or 'Clarify this provision.').strip()}",
                            detection_source="llm_interpretation",
                            confirmed_document_fact=f'Page {page_num} states: "{verified_text}"',
                            ai_interpretation=expl,
                            professional_review_note="AI interpretation for review only; not a definitive legal judgment.",
                        )
                    )
        except Exception:
            pass

    return findings, llm_used


# ---------------------------------------------------------------------------
# Document-Specific Chunking & Conversational Q&A (Isolated from LegalBERT)
# ---------------------------------------------------------------------------


def chunk_document_pages(
    extracted: ExtractedDocument,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split extracted pages into overlapping chunks while preserving page references."""
    chunks: list[dict[str, Any]] = []
    idx = 0
    for page in extracted.pages:
        text = page.text.strip()
        if not text:
            continue
        if len(text) <= chunk_size:
            chunks.append(
                {
                    "chunk_id": f"CH-{idx:04d}",
                    "page_number": page.page_number,
                    "text": text,
                    "extraction_method": page.extraction_method,
                }
            )
            idx += 1
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            # Snap to sentence/newline boundary when practical
            if end < len(text):
                snap = max(text.rfind("\n", start + 200, end), text.rfind(". ", start + 200, end))
                if snap > start + 200:
                    end = snap + 1
            slice_text = text[start:end].strip()
            if slice_text:
                chunks.append(
                    {
                        "chunk_id": f"CH-{idx:04d}",
                        "page_number": page.page_number,
                        "text": slice_text,
                        "extraction_method": page.extraction_method,
                    }
                )
                idx += 1
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks


_DOC_STOPWORDS = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "the", "a", "an", "and", "or", "but", "if", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "about", "as", "into", "this", "that", "these",
    "those", "it", "its", "my", "your", "our", "their", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "has",
    "have", "had", "there", "here", "any", "all",
})


def retrieve_document_chunks(
    question: str,
    chunks: list[dict[str, Any]],
    top_k: int = 4,
) -> list[tuple[dict[str, Any], float]]:
    """
    Retrieve the most relevant chunks strictly from the uploaded document.
    Uses TF-IDF + non-stopword lexical overlap so it never touches or alters global LegalBERT.
    """
    if not chunks or not question.strip():
        return []

    texts = [c["text"] for c in chunks]
    raw_tokens = set(re.findall(r"[a-z0-9]{2,}", question.lower()))
    q_tokens = {t for t in raw_tokens if t not in _DOC_STOPWORDS}
    if not q_tokens:
        q_tokens = raw_tokens

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vec.fit_transform(texts + [question])
        sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
    except ValueError:
        sims = [0.0] * len(chunks)

    scored: list[tuple[dict[str, Any], float]] = []
    for chunk, sim in zip(chunks, sims):
        c_tokens = set(re.findall(r"[a-z0-9]{2,}", chunk["text"].lower())) - _DOC_STOPWORDS
        overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        combined = 0.7 * float(sim) + 0.3 * float(overlap)
        scored.append((chunk, round(combined, 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def chat_with_document(
    document_id: str,
    question: str,
    chunks: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> DocumentChatResponse:
    """
    Answer a user question grounded strictly in the uploaded document's chunks.
    Clearly states when the requested information is not present in the document.
    """
    q_clean = question.strip()
    if not q_clean:
        raise ValueError("Question cannot be empty.")

    retrieved = retrieve_document_chunks(q_clean, chunks, top_k=4)
    relevant = [(ch, sc) for ch, sc in retrieved if sc >= 0.08]

    if not relevant:
        return DocumentChatResponse(
            document_id=document_id,
            question=q_clean,
            answer=(
                "The uploaded document does not appear to contain information answering this question. "
                "No supporting passage matched in the extracted pages."
            ),
            grounded=True,
            found_in_document=False,
            citations=[],
            llm_used=False,
            disclaimer=DOCUMENT_DISCLAIMER,
        )

    citations = [
        DocumentCitation(
            page_number=int(ch["page_number"]),
            excerpt=_normalize_ws(ch["text"])[:320],
            score=sc,
        )
        for ch, sc in relevant
    ]

    context_block = "\n\n".join(
        f"[Page {ch['page_number']}]\n{ch['text']}" for ch, _sc in relevant
    )

    client, model = _get_llm_client()
    if client is None:
        bullets = "\n".join(
            f"- Page {c.page_number}: \"{c.excerpt}\"" for c in citations[:3]
        )
        answer = (
            "Based on the relevant passages extracted from your uploaded document "
            "(LLM API key not configured, showing grounded document excerpts):\n\n"
            f"{bullets}"
        )
        return DocumentChatResponse(
            document_id=document_id,
            question=q_clean,
            answer=answer,
            grounded=True,
            found_in_document=True,
            citations=citations,
            llm_used=False,
            disclaimer=DOCUMENT_DISCLAIMER,
        )

    recent_history = (history or [])[-6:]
    history_lines = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
        for m in recent_history
        if m.get("content")
    )
    summary_hint = ""
    if summary and summary.get("document_type"):
        summary_hint = f"Document type: {summary.get('document_type')}\n"

    prompt = f"""Answer the user's question strictly using ONLY the document excerpts provided below.
{summary_hint}
{f"Recent conversation context:{chr(10)}{history_lines}{chr(10)}" if history_lines else ""}
Document excerpts:
\"\"\"
{context_block}
\"\"\"

User question: {q_clean}

Rules:
1. Cite page numbers inline like [Page 2] for every factual claim.
2. If the provided excerpts do not contain the answer, state clearly: "This is not specified in the uploaded document."
3. Do NOT cite external IPC/BNS statutes or outside legal rules unless they appear inside the uploaded document itself."""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a document-grounded legal Q&A assistant. Answer strictly from the uploaded document passages and cite page numbers.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=700,
            temperature=0.1,
        )
        ans = (completion.choices[0].message.content or "").strip()
        not_found_phrases = (
            "not specified in the uploaded document",
            "does not contain information",
            "not mentioned in the document",
        )
        found = not any(p in ans.lower() for p in not_found_phrases)
        return DocumentChatResponse(
            document_id=document_id,
            question=q_clean,
            answer=ans,
            grounded=True,
            found_in_document=found,
            citations=citations,
            llm_used=True,
            disclaimer=DOCUMENT_DISCLAIMER,
        )
    except Exception as exc:
        bullets = "\n".join(f"- Page {c.page_number}: \"{c.excerpt}\"" for c in citations[:3])
        return DocumentChatResponse(
            document_id=document_id,
            question=q_clean,
            answer=(
                f"AI provider unavailable ({type(exc).__name__}); grounded passages from the document:\n\n{bullets}"
            ),
            grounded=True,
            found_in_document=True,
            citations=citations,
            llm_used=False,
            disclaimer=DOCUMENT_DISCLAIMER,
        )


# ---------------------------------------------------------------------------
# Document Comparison (Normalization, Clause Alignment, Diff & Semantic Check)
# ---------------------------------------------------------------------------


def _clause_similarity(a: ExtractedClause, b: ExtractedClause) -> float:
    t1 = _normalize_ws(a.original_text).lower()
    t2 = _normalize_ws(b.original_text).lower()
    seq_ratio = difflib.SequenceMatcher(None, t1[:800], t2[:800]).ratio()
    if (
        a.category != "General provisions"
        and b.category != "General provisions"
        and a.category != b.category
        and seq_ratio < 0.72
    ):
        return 0.0
    cat_bonus = 0.25 if a.category == b.category else 0.0
    title_ratio = difflib.SequenceMatcher(None, a.title.lower(), b.title.lower()).ratio()
    return 0.55 * seq_ratio + 0.20 * title_ratio + cat_bonus


def _extract_money_tokens(text: str) -> list[str]:
    return [
        _normalize_ws(m)
        for m in re.findall(r"(?:INR|Rs\.?|₹|USD|\$|EUR|€)\s*[\d,]+(?:\.\d+)?", text, flags=re.IGNORECASE)
    ]


def compare_documents(
    orig_bytes: bytes,
    orig_filename: str,
    rev_bytes: bytes,
    rev_filename: str,
    orig_content_type: str | None = None,
    rev_content_type: str | None = None,
) -> DocumentCompareResponse:
    """
    Compare two uploaded documents (or versions of an agreement):
    normalizes text, aligns clauses, runs text diffs, identifies changed amounts/dates/
    responsibilities/termination/risks/protections, and uses LLM semantic comparison when configured.
    """
    orig_doc = extract_document_content(orig_bytes, orig_filename, content_type=orig_content_type)
    rev_doc = extract_document_content(rev_bytes, rev_filename, content_type=rev_content_type)

    orig_clauses = extract_clauses_deterministic(orig_doc)
    rev_clauses = extract_clauses_deterministic(rev_doc)

    # Fallback paragraph blocks if formal clauses are sparse
    if not orig_clauses:
        orig_clauses = [
            ExtractedClause(
                clause_id=f"O-{i+1}",
                title=f"Section {i+1}",
                category="General provisions",
                original_text=p.text[:1000],
                explanation="",
                importance="Medium",
                page_number=p.page_number,
                confidence=0.6,
            )
            for i, p in enumerate(orig_doc.pages)
        ]
    if not rev_clauses:
        rev_clauses = [
            ExtractedClause(
                clause_id=f"R-{i+1}",
                title=f"Section {i+1}",
                category="General provisions",
                original_text=p.text[:1000],
                explanation="",
                importance="Medium",
                page_number=p.page_number,
                confidence=0.6,
            )
            for i, p in enumerate(rev_doc.pages)
        ]

    matched_rev: set[int] = set()
    added: list[ClauseComparisonItem] = []
    removed: list[ClauseComparisonItem] = []
    modified: list[ClauseComparisonItem] = []

    for oc in orig_clauses:
        best_idx = -1
        best_score = 0.0
        for r_idx, rc in enumerate(rev_clauses):
            if r_idx in matched_rev:
                continue
            sc = _clause_similarity(oc, rc)
            if sc > best_score:
                best_score = sc
                best_idx = r_idx

        if best_idx != -1 and best_score >= 0.45:
            matched_rev.add(best_idx)
            rc = rev_clauses[best_idx]
            norm_o = _normalize_ws(oc.original_text)
            norm_r = _normalize_ws(rc.original_text)
            if norm_o != norm_r:
                diff_lines = list(
                    difflib.unified_diff(
                        norm_o.split(),
                        norm_r.split(),
                        lineterm="",
                        n=2,
                    )
                )
                added_words = [d[1:] for d in diff_lines if d.startswith("+") and not d.startswith("+++")]
                removed_words = [d[1:] for d in diff_lines if d.startswith("-") and not d.startswith("---")]
                diff_summary = (
                    f"Removed tokens: {' '.join(removed_words[:15]) or 'none'}; "
                    f"Added tokens: {' '.join(added_words[:15]) or 'none'}."
                )
                modified.append(
                    ClauseComparisonItem(
                        change_type="modified",
                        category=rc.category,
                        title=rc.title,
                        original_text=oc.original_text,
                        revised_text=rc.original_text,
                        original_page=oc.page_number,
                        revised_page=rc.page_number,
                        diff_summary=diff_summary,
                        semantic_impact="Clause wording changed; review carefully rather than assuming legal equivalence.",
                    )
                )
        else:
            removed.append(
                ClauseComparisonItem(
                    change_type="removed",
                    category=oc.category,
                    title=oc.title,
                    original_text=oc.original_text,
                    revised_text="",
                    original_page=oc.page_number,
                    revised_page=None,
                    diff_summary="Clause present in original document was not matched in revised version.",
                )
            )

    for r_idx, rc in enumerate(rev_clauses):
        if r_idx not in matched_rev:
            added.append(
                ClauseComparisonItem(
                    change_type="added",
                    category=rc.category,
                    title=rc.title,
                    original_text="",
                    revised_text=rc.original_text,
                    original_page=None,
                    revised_page=rc.page_number,
                    diff_summary="New clause introduced in revised document.",
                )
            )

    # Financial, Date, Responsibility, Termination, Risk & Protection deltas
    orig_money = set(_extract_money_tokens(orig_doc.full_text))
    rev_money = set(_extract_money_tokens(rev_doc.full_text))
    changed_financial = []
    if orig_money != rev_money:
        for amt in sorted(orig_money - rev_money):
            changed_financial.append(f"Removed/changed original amount: {amt}")
        for amt in sorted(rev_money - orig_money):
            changed_financial.append(f"Added/new revised amount: {amt}")

    orig_dates = set(_extract_dates_from_text(orig_doc.full_text))
    rev_dates = set(_extract_dates_from_text(rev_doc.full_text))
    changed_dates = []
    for dt in sorted(orig_dates - rev_dates):
        changed_dates.append(f"Original date no longer present: {dt}")
    for dt in sorted(rev_dates - orig_dates):
        changed_dates.append(f"New/updated date in revised version: {dt}")

    changed_responsibilities = [
        f"{m.title}: wording changed between Page {m.original_page} and Page {m.revised_page}."
        for m in modified
        if m.category in {"Rights and obligations", "Scope of agreement", "Indemnity", "Liability"}
    ]
    changed_termination = [
        f"{m.title}: termination/renewal wording modified."
        for m in modified + added + removed
        if m.category in {"Termination", "Renewal"}
    ]

    orig_risks, _ = analyze_risks_hybrid(orig_doc, orig_clauses, build_deterministic_summary(orig_doc, orig_clauses))
    rev_risks, _ = analyze_risks_hybrid(rev_doc, rev_clauses, build_deterministic_summary(rev_doc, rev_clauses))
    orig_risk_titles = {r.title for r in orig_risks}
    rev_risk_titles = {r.title for r in rev_risks}

    newly_introduced_risks = [
        f"{r.title} ({r.risk_level}): {r.explanation}"
        for r in rev_risks
        if r.title not in orig_risk_titles
    ]
    removed_protections = [
        f"Removed {item.category} clause: {item.title}"
        for item in removed
        if item.category in {"Confidentiality", "Liability", "Indemnity", "Termination", "Dispute resolution", "Force majeure"}
    ]

    summary_of_changes = [
        f"{len(added)} added clause(s), {len(removed)} removed clause(s), {len(modified)} modified clause(s)."
    ]

    # Optional LLM semantic comparison on modified/added/removed clauses
    llm_used = False
    client, model = _get_llm_client()
    if client is not None and (added or removed or modified):
        comp_payload = {
            "modified": [
                {"title": m.title, "original": m.original_text[:500], "revised": m.revised_text[:500]}
                for m in modified[:6]
            ],
            "added": [{"title": a.title, "revised": a.revised_text[:400]} for a in added[:4]],
            "removed": [{"title": r.title, "original": r.original_text[:400]} for r in removed[:4]],
        }
        prompt = f"""Compare the original and revised legal clauses below and return STRICT JSON:
{{
  "summary_of_changes": ["bullet 1", "bullet 2"],
  "modified_impacts": [{{"title": "...", "semantic_impact": "...", "risk_implication": "..."}}],
  "newly_introduced_risks": ["..."],
  "removed_protections": ["..."]
}}
CRITICAL RULE: Never claim two differently worded clauses are legally equivalent solely because they look similar. Explain concrete substantive differences.

Clauses:
{comp_payload}"""
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You compare two versions of a legal agreement. Output valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=1400,
                temperature=0.1,
            )
            parsed = extract_json_object(completion.choices[0].message.content or "")
            if parsed:
                llm_used = True
                if isinstance(parsed.get("summary_of_changes"), list):
                    llm_bullets = [str(b).strip() for b in parsed["summary_of_changes"] if str(b).strip()]
                    if llm_bullets:
                        summary_of_changes.extend(llm_bullets[:5])
                if isinstance(parsed.get("modified_impacts"), list):
                    impact_by_title = {
                        str(x.get("title") or "").strip(): x
                        for x in parsed["modified_impacts"]
                        if isinstance(x, dict)
                    }
                    for item in modified:
                        if item.title in impact_by_title:
                            info = impact_by_title[item.title]
                            if info.get("semantic_impact"):
                                item.semantic_impact = str(info["semantic_impact"]).strip()
                            if info.get("risk_implication"):
                                item.risk_implication = str(info["risk_implication"]).strip()
                if isinstance(parsed.get("newly_introduced_risks"), list):
                    for nr in parsed["newly_introduced_risks"]:
                        s = str(nr).strip()
                        if s and s not in newly_introduced_risks:
                            newly_introduced_risks.append(s)
                if isinstance(parsed.get("removed_protections"), list):
                    for rp in parsed["removed_protections"]:
                        s = str(rp).strip()
                        if s and s not in removed_protections:
                            removed_protections.append(s)
        except Exception:
            pass

    return DocumentCompareResponse(
        original_filename=orig_doc.filename,
        revised_filename=rev_doc.filename,
        original_pages=orig_doc.page_count,
        revised_pages=rev_doc.page_count,
        summary_of_changes=summary_of_changes,
        added_clauses=added,
        removed_clauses=removed,
        modified_clauses=modified,
        changed_financial_terms=changed_financial,
        changed_dates=changed_dates,
        changed_responsibilities=changed_responsibilities,
        changed_termination_conditions=changed_termination,
        newly_introduced_risks=newly_introduced_risks,
        removed_protections=removed_protections,
        llm_used=llm_used,
        disclaimer=DOCUMENT_DISCLAIMER,
    )


# ---------------------------------------------------------------------------
# Full Document Analysis Orchestrator + PDF Report Export
# ---------------------------------------------------------------------------


def run_full_document_analysis(
    file_bytes: bytes,
    filename: str | None,
    content_type: str | None = None,
) -> dict[str, Any]:
    """
    Execute the complete Document Intelligence pipeline:
    validation -> extraction/OCR -> clause extraction -> grounded summarization
    -> hybrid risk analysis -> document-scoped chunking.
    """
    extracted = extract_document_content(file_bytes, filename, content_type=content_type)
    clauses, clauses_llm = extract_clauses_with_ai(extracted)
    summary, summary_llm = summarize_document_with_ai(extracted, clauses)
    risks, risks_llm = analyze_risks_hybrid(extracted, clauses, summary)
    chunks = chunk_document_pages(extracted)

    return {
        "filename": extracted.filename,
        "file_type": extracted.file_type,
        "file_size_bytes": extracted.file_size_bytes,
        "page_count": extracted.page_count,
        "ocr_used": extracted.ocr_used,
        "ocr_pages": extracted.ocr_pages,
        "warnings": extracted.warnings,
        "pages": [p.model_dump() for p in extracted.pages],
        "summary": summary.model_dump(),
        "executive_summary_text": summary.executive_summary,
        "clauses": [c.model_dump() for c in clauses],
        "risks": [r.model_dump() for r in risks],
        "chunks": chunks,
        "llm_used": bool(clauses_llm or summary_llm or risks_llm),
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DOCUMENT_DISCLAIMER,
    }


def analyze_document(text: str, filename: str) -> dict[str, Any]:
    """
    Backward-compatible helper matching the earlier signature for callers that pass raw text.
    """
    extracted = ExtractedDocument(
        filename=filename,
        file_type="txt",
        file_size_bytes=len(text.encode("utf-8", errors="ignore")),
        page_count=1,
        full_text=text,
        pages=[
            {
                "page_number": 1,
                "text": text,
                "extraction_method": "txt",
                "char_count": len(text),
                "ocr_applied": False,
            }
        ],
    )
    clauses, _ = extract_clauses_with_ai(extracted)
    summary, _ = summarize_document_with_ai(extracted, clauses)
    return {
        "summary": summary.executive_summary,
        "clauses": [
            {
                "title": c.title,
                "content": c.explanation,
                "importance": c.importance,
                "category": c.category,
                "page_number": c.page_number,
                "original_text": c.original_text,
            }
            for c in clauses
        ],
        "metadata": {
            "document_type": summary.document_type,
            "parties": "; ".join(summary.parties_involved) if summary.parties_involved else NOT_SPECIFIED,
            "key_dates": "; ".join(summary.important_dates) if summary.important_dates else NOT_SPECIFIED,
            "jurisdiction": summary.governing_law_and_jurisdiction,
        },
    }


def generate_analysis_pdf_report(analysis_record: dict[str, Any]) -> bytes:
    """
    Generate a downloadable, structured PDF report matching the actual stored analysis results.
    Uses ReportLab.
    """
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"LawBot 2.0 Document Analysis - {analysis_record.get('filename', 'Document')}",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#1a2744")
    gold = colors.HexColor("#b8860b")
    slate = colors.HexColor("#475569")
    border = colors.HexColor("#cbd5e1")
    tint = colors.HexColor("#f8fafc")

    h1 = ParagraphStyle("LawH1", parent=styles["Heading1"], textColor=navy, fontSize=17, spaceAfter=6)
    h2 = ParagraphStyle("LawH2", parent=styles["Heading2"], textColor=navy, fontSize=12.5, spaceBefore=12, spaceAfter=5)
    body = ParagraphStyle("LawBody", parent=styles["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1e293b"))
    small = ParagraphStyle("LawSmall", parent=styles["BodyText"], fontSize=8.5, leading=11.5, textColor=slate)

    story: list[Any] = []
    story.append(Paragraph("LawBot 2.0 (LawLens) — Legal Document Intelligence Report", h1))
    story.append(
        Paragraph(
            f"Generated: {escape(str(analysis_record.get('analyzed_at') or analysis_record.get('created_at') or ''))}",
            small,
        )
    )
    story.append(Spacer(1, 6))

    # 1. Document Details
    story.append(Paragraph("1. Document Details", h2))
    summary = analysis_record.get("summary") or {}
    details_rows = [
        ["Filename", str(analysis_record.get("filename", "—"))],
        ["File Type", str(analysis_record.get("file_type", "—")).upper()],
        ["Total Pages", str(analysis_record.get("page_count", "—"))],
        ["OCR Applied", f"Yes (Pages {analysis_record.get('ocr_pages')})" if analysis_record.get("ocr_used") else "No"],
        ["Document Title", str(summary.get("document_title", NOT_SPECIFIED))],
        ["Document Type", str(summary.get("document_type", NOT_SPECIFIED))],
    ]
    tbl = Table(details_rows, colWidths=[45 * mm, 130 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), tint),
                ("TEXTCOLOR", (0, 0), (0, -1), navy),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, border),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)

    # 2. Executive Summary
    story.append(Paragraph("2. Executive Summary", h2))
    exec_sum = summary.get("executive_summary") or analysis_record.get("executive_summary_text") or NOT_SPECIFIED
    for para in str(exec_sum).split("\n\n"):
        if para.strip():
            story.append(Paragraph(escape(para.strip()), body))
            story.append(Spacer(1, 4))

    # 3. Parties, Important Dates, Financial Terms & Obligations
    story.append(Paragraph("3. Key Parties, Dates & Terms", h2))
    kv_items = [
        ("Parties Involved", ", ".join(summary.get("parties_involved") or []) or NOT_SPECIFIED),
        ("Purpose", summary.get("purpose_of_agreement") or NOT_SPECIFIED),
        ("Important Dates", ", ".join(summary.get("important_dates") or []) or NOT_SPECIFIED),
        ("Financial Terms", summary.get("financial_terms") or NOT_SPECIFIED),
        ("Main Obligations", "; ".join(summary.get("main_obligations") or []) or NOT_SPECIFIED),
        ("Rights of Each Party", "; ".join(summary.get("rights_of_each_party") or []) or NOT_SPECIFIED),
        ("Important Conditions", "; ".join(summary.get("important_conditions") or []) or NOT_SPECIFIED),
        ("Confidentiality Provisions", summary.get("confidentiality_provisions") or NOT_SPECIFIED),
        ("Termination Conditions", summary.get("termination_conditions") or NOT_SPECIFIED),
        ("Dispute Resolution", summary.get("dispute_resolution") or NOT_SPECIFIED),
        ("Governing Law & Jurisdiction", summary.get("governing_law_and_jurisdiction") or NOT_SPECIFIED),
    ]
    for label, val in kv_items:
        story.append(Paragraph(f"<b>{escape(label)}:</b> {escape(str(val))}", body))
        story.append(Spacer(1, 2))

    # 4. Extracted Clauses
    clauses = analysis_record.get("clauses") or []
    story.append(Paragraph(f"4. Extracted Clauses ({len(clauses)})", h2))
    if not clauses:
        story.append(Paragraph("No clauses were extracted from the document.", body))
    else:
        for cl in clauses:
            header = (
                f"<b>[{escape(str(cl.get('clause_id', '')))}] {escape(str(cl.get('title', 'Clause')))}</b> "
                f"({escape(str(cl.get('category', '')))} | Importance: {escape(str(cl.get('importance', 'Medium')))} | "
                f"Page {escape(str(cl.get('page_number', '—')))})"
            )
            story.append(Paragraph(header, body))
            story.append(Paragraph(f"<i>Explanation:</i> {escape(str(cl.get('explanation', '')))}", small))
            story.append(Paragraph(f"<i>Source Text:</i> \"{escape(str(cl.get('original_text', ''))[:550])}\"", small))
            story.append(Spacer(1, 5))

    # 5. Risk Analysis Findings
    risks = analysis_record.get("risks") or []
    story.append(Paragraph(f"5. Risk Analysis Findings ({len(risks)})", h2))
    if not risks:
        story.append(Paragraph("No automated risk indicators were triggered.", body))
    else:
        for rk in risks:
            pg = f"Page {rk['page_number']}" if rk.get("page_number") else "Document-wide check"
            story.append(
                Paragraph(
                    f"<b>[{escape(str(rk.get('risk_level', 'Low')))} Risk] {escape(str(rk.get('title', '')))}</b> ({escape(pg)})",
                    body,
                )
            )
            story.append(Paragraph(f"<b>Confirmed Document Fact:</b> {escape(str(rk.get('confirmed_document_fact', '')))}", small))
            story.append(Paragraph(f"<b>AI Interpretation:</b> {escape(str(rk.get('ai_interpretation', '')))}", small))
            story.append(Paragraph(f"<b>Suggested Question for Lawyer:</b> {escape(str(rk.get('suggested_lawyer_question', '')))}", small))
            story.append(Spacer(1, 5))

    # 6. Potential Missing or Ambiguous Clauses
    missing_items = summary.get("missing_or_ambiguous_provisions") or []
    story.append(Paragraph(f"6. Potential Missing or Ambiguous Clauses ({len(missing_items)})", h2))
    if not missing_items:
        story.append(Paragraph("No major standard contractual omissions flagged.", body))
    else:
        for item in missing_items:
            story.append(Paragraph(f"&bull; {escape(str(item))}", body))
            story.append(Spacer(1, 2))

    # 7. Recommendations for Review
    story.append(Paragraph("7. Recommendations for Legal Review", h2))
    recs_seen: set[str] = set()
    for rk in risks:
        act = str(rk.get("suggested_action") or rk.get("suggested_lawyer_question") or "").strip()
        if act and act not in recs_seen:
            recs_seen.add(act)
            story.append(Paragraph(f"&bull; {escape(act)}", body))
            story.append(Spacer(1, 2))
    if not recs_seen:
        story.append(Paragraph("&bull; Review all extracted clauses and execution dates with a qualified advocate prior to signing.", body))

    # 8. Disclaimer
    story.append(Paragraph("8. Legal & AI Processing Disclaimer", h2))
    story.append(Paragraph(escape(analysis_record.get("disclaimer") or DOCUMENT_DISCLAIMER), small))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Report generated by LawBot 2.0 — Grounded Legal Document Intelligence.", ParagraphStyle("Foot", parent=small, textColor=gold)))

    doc.build(story)
    return buf.getvalue()
