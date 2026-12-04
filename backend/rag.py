# backend/rag.py
"""
Grounded Legal RAG Pipeline for LawBot 2.0.
Synthesizes structured, citation-grounded explanations strictly from retrieved
IPC and BNS 2023 statutory provisions and verified cross-references.
"""

from __future__ import annotations

import re
from typing import Any

from backend.bns_sections import get_bns_section
from backend.cross_reference import get_cross_reference_by_ipc, get_cross_references_by_bns
from backend.llm_client import get_llm_client


DISCLAIMER_TEXT = (
    "LawBot 2.0 provides AI-generated legal information for educational and "
    "informational purposes only and is not a substitute for advice from a "
    "qualified legal professional."
)


def _format_cross_ref_context(xref: dict[str, Any] | None) -> str:
    if not xref:
        return "  Cross-Reference: None recorded in verified mapping."
    if xref.get("direction") == "IPC_to_BNS":
        bns_list = ", ".join(xref.get("bns_sections") or []) or "No direct equivalent"
        rel = ", ".join(xref.get("related_bns_sections") or [])
        line = (
            f"  Cross-Reference (IPC -> BNS): Mapped to BNS [{bns_list}] "
            f"(relationship={xref.get('relationship_type')}; status={xref.get('verification_status')})"
        )
        if rel:
            line += f"; Related BNS provisions: {rel}"
        line += f"\n  Change Summary: {xref.get('explanation')}"
        if xref.get("historical_note"):
            line += f"\n  Historical Note: {xref.get('historical_note')}"
        return line

    mapped = xref.get("mapped_ipc_sections") or []
    parts = [
        f"IPC {m['ipc_section']} ({m.get('ipc_title') or 'Section ' + m['ipc_section']}, {m.get('relationship_type')})"
        for m in mapped
    ]
    return f"  Cross-Reference (BNS -> IPC): Corresponds to {', '.join(parts)}"


def build_grounding_context(references: list[dict[str, Any]]) -> str:
    """Construct strict grounding context from retrieved IPC/BNS provisions."""
    blocks: list[str] = []
    for idx, ref in enumerate(references, 1):
        lines = [
            f"Provision {idx}: [{ref.get('section_code')}]",
            f"  Act: {ref.get('act')} ({ref.get('act_year')})",
            f"  Section Number: {ref.get('section_number')}",
            f"  Section Title: {ref.get('title') or 'N/A'}",
        ]
        if ref.get("chapter_number"):
            lines.append(
                f"  Chapter: {ref.get('chapter_number')} — {ref.get('chapter_title')}"
            )
        if ref.get("offence_category"):
            lines.append(f"  Category: {ref.get('offence_category')}")
        lines.append(f"  Effective Date: {ref.get('effective_date')}")
        if ref.get("historical_note"):
            lines.append(f"  Applicability: {ref.get('historical_note')}")
        if ref.get("legal_text"):
            lines.append(f"  Statutory Text: {ref.get('legal_text')}")
        if ref.get("punishment"):
            lines.append(f"  Statutory Punishment Summary: {ref.get('punishment')}")
        if ref.get("matched_fact_pattern"):
            lines.append(f"  Similar Dataset Fact Pattern: {ref.get('matched_fact_pattern')}")
        if ref.get("source_url"):
            lines.append(f"  Official Source URL: {ref.get('source_url')}")
        lines.append(
            f"  Retrieval Scores: overall={ref.get('score')} "
            f"(semantic={ref.get('semantic_score')}, bm25={ref.get('bm25_score')}, "
            f"confidence={ref.get('confidence')})"
        )
        lines.append(_format_cross_ref_context(ref.get("cross_reference")))
        blocks.append("\n".join(lines))

    bns_358 = get_bns_section("358")
    if bns_358:
        blocks.append(
            "Transitional Provision (BNS Section 358 — Repeal and Savings):\n"
            f"  {bns_358['full_statutory_text'][:700]}"
        )
    return "\n\n".join(blocks)


def _derive_verification_facts(query: str, references: list[dict[str, Any]]) -> list[str]:
    lower = query.lower()
    facts = [
        "Date of the alleged incident (offences committed before 1 July 2024 are governed by IPC 1860 under BNS Section 358(2), whereas offences on or after 1 July 2024 fall under BNS 2023).",
        "Exact sequence of events, communications, agreements, and documentary or electronic evidence.",
    ]
    if any(w in lower for w in ("online", "paid", "purchase", "bought", "seller", "delivery", "product", "money")):
        facts.append(
            "Whether dishonest/deceptive intent existed at the very inception of the transaction (which distinguishes criminal cheating from a civil breach of contract or consumer dispute)."
        )
    if any(w in lower for w in ("accident", "driving", "vehicle", "hospital", "doctor", "surgery", "death")):
        facts.append(
            "Whether the act involved rashness or criminal negligence, any medical-procedure context, and whether the driver reported the incident (relevant to BNS Section 106(1) vs 106(2))."
        )
    if any(ref.get("act_short") == "IPC" for ref in references):
        facts.append(
            "Whether any FIR, charge sheet, or judicial proceeding was already instituted under the IPC prior to repeal."
        )
    return facts


def build_structured_fallback_explanation(
    query: str,
    query_analysis: dict[str, Any],
    references: list[dict[str, Any]],
    llm_configured: bool,
    llm_error: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Deterministic, strictly grounded 8-part legal information summary used when
    no LLM key is configured or if the external LLM call fails.
    Never invents laws, sections, or punishments outside retrieved provisions.
    """
    if not references:
        msg = (
            "A. Understanding the Situation\n"
            f"Your query (\"{query}\") could not be matched with sufficient confidence to "
            "provisions in our indexed Indian Penal Code (IPC) and Bharatiya Nyaya Sanhita (BNS), 2023 database.\n\n"
            "B. Potentially Relevant Provisions\n"
            "No sufficiently relevant provisions were retrieved.\n\n"
            "E. Important Facts That Need Verification\n"
            "Please clarify whether your issue involves a criminal offence, a civil/contractual dispute, "
            "or another special statute (such as consumer, cyber, labour, or family law), and include key facts and dates.\n\n"
            "H. Disclaimer and Limitations\n"
            f"{DISCLAIMER_TEXT} Note: Only IPC (45 indexed sections) and BNS 2023 (358 sections) are currently searchable."
        )
        return msg, {"sections_present": False, "uncertainty_notice": "Insufficient matching statutory context."}

    intent = query_analysis.get("intent", "scenario")
    prov_lines = []
    act_details = []
    relevance_lines = []
    punishment_lines = []
    source_links = []
    seen_urls: set[str] = set()

    for ref in references:
        label = f"{ref['act']} Section {ref['section_number']} — {ref.get('title') or ''}".strip()
        prov_lines.append(f"- {label} (Confidence: {ref.get('confidence')}, Score: {ref.get('score')})")
        act_details.append(
            f"- {label}: Effective {ref.get('effective_date')}. {ref.get('historical_note')}"
        )

        why = f"- {ref['section_code']}: Retrieved via "
        reasons = []
        if ref.get("exact_citation_match"):
            reasons.append("explicit statutory citation")
        if ref.get("semantic_score", 0) > 0:
            reasons.append(f"semantic similarity ({ref['semantic_score']:.3f})")
        if ref.get("bm25_score", 0) > 0:
            reasons.append(f"keyword match (BM25 {ref['bm25_score']:.2f})")
        if ref.get("fact_pattern_score", 0) > 0:
            reasons.append(f"similar case pattern ({ref['fact_pattern_score']:.3f})")
        why += ", ".join(reasons) if reasons else "hybrid ranking"
        xref = ref.get("cross_reference")
        if xref and xref.get("direction") == "IPC_to_BNS":
            bns_targets = ", ".join(xref.get("bns_sections") or []) or "No direct BNS equivalent"
            why += f". Cross-reference: BNS [{bns_targets}] ({xref.get('relationship_type')}) — {xref.get('explanation')}"
        elif xref and xref.get("direction") == "BNS_to_IPC":
            mapped = ", ".join(f"IPC {m['ipc_section']}" for m in xref.get("mapped_ipc_sections", []))
            why += f". Historical IPC correspondence: {mapped}."
        relevance_lines.append(why)

        pun = ref.get("punishment") or "See statutory text below."
        excerpt = (ref.get("legal_text") or "").replace("\n", " ")[:420]
        punishment_lines.append(
            f"- {ref['section_code']} ({ref.get('title')}):\n"
            f"  Statutory Text (excerpt): \"{excerpt}{'...' if len(ref.get('legal_text') or '') > 420 else ''}\"\n"
            f"  Punishment / Nature: {pun}"
        )

        url = ref.get("source_url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            source_links.append(f"- {ref['act']}: {url}")

    facts_to_verify = _derive_verification_facts(query, references)

    uncertainty_note = (
        "This response is generated directly from retrieved statutory provisions without an active LLM synthesis key "
        "(configure GEMINI_API_KEY or OPENAI_API_KEY in .env for richer natural-language explanation). "
        if not llm_configured
        else f"AI synthesis encountered an error ({llm_error}); showing deterministic statutory grounding instead. "
    )
    uncertainty_note += (
        "Criminal liability cannot be assumed from a brief description alone—for example, an undelivered online order "
        "may be a civil breach of contract or consumer deficiency unless dishonest inducement at inception is established."
    )

    sections = {
        "A_understanding": (
            f"Query analyzed as `{intent}` across retrieved Indian criminal law provisions "
            f"(IPC 1860 and/or BNS 2023)."
        ),
        "B_potentially_relevant_provisions": prov_lines,
        "C_act_and_section_details": act_details,
        "D_relevance_explanation": relevance_lines,
        "E_facts_to_verify": facts_to_verify,
        "F_statutory_text_and_punishment": punishment_lines,
        "G_official_source_links": source_links,
        "H_disclaimer_and_limitations": f"{uncertainty_note}\n{DISCLAIMER_TEXT}",
    }

    text = "\n\n".join([
        "A. Understanding the Situation\n" + sections["A_understanding"],
        "B. Potentially Relevant Provisions\n" + "\n".join(prov_lines),
        "C. Act and Section Details\n" + "\n".join(act_details),
        "D. Why These Provisions May Be Relevant\n" + "\n".join(relevance_lines),
        "E. Important Facts That Need Verification\n" + "\n".join(f"- {f}" for f in facts_to_verify),
        "F. Applicable Statutory Provisions and Punishment\n" + "\n".join(punishment_lines),
        "G. Official Source Links\n" + ("\n".join(source_links) if source_links else "- India Code: https://www.indiacode.nic.in"),
        "H. Disclaimer and Limitations\n" + sections["H_disclaimer_and_limitations"],
    ])
    return text, sections


def _verify_citations_in_output(answer: str, references: list[dict[str, Any]]) -> list[str]:
    """
    Detect any section numbers cited in LLM text that were NOT part of the
    retrieved context or verified cross-references (guardrail check).
    """
    allowed_nums = {"358", "6"}  # BNS 358 savings & General Clauses Act s.6
    for ref in references:
        allowed_nums.add(str(ref.get("section_number", "")).upper())
        xref = ref.get("cross_reference") or {}
        for b in xref.get("bns_sections", []):
            m = re.match(r"(\d+[A-Z]?)", str(b).upper())
            if m:
                allowed_nums.add(m.group(1))
        for b in xref.get("related_bns_sections", []):
            allowed_nums.add(str(b).upper())
        for m_ipc in xref.get("mapped_ipc_sections", []):
            allowed_nums.add(str(m_ipc.get("ipc_section", "")).upper())

    cited = set(
        m.group(1).upper()
        for m in re.finditer(r"\b(?:Section|Sec\.?)\s+(\d+[A-Z]?)\b", answer, re.IGNORECASE)
    )
    return sorted(num for num in cited if num not in allowed_nums)


def generate_grounded_rag_response(
    query: str,
    retrieval_output: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a strictly grounded, structured legal explanation from hybrid retrieval output.
    Returns dict with 'answer', 'structured_explanation', 'grounding_status', 'llm_used'.
    """
    references = retrieval_output.get("results") or []
    query_analysis = retrieval_output.get("query_analysis") or {}
    retrieval_meta = retrieval_output.get("retrieval_meta") or {}

    if not references:
        text, structured = build_structured_fallback_explanation(
            query=query,
            query_analysis=query_analysis,
            references=[],
            llm_configured=False,
        )
        return {
            "answer": text,
            "structured_explanation": structured,
            "llm_used": False,
            "grounding_status": "no_relevant_sections",
            "unverified_citations_detected": [],
        }

    client, llm_model, provider = get_llm_client()
    if client is None:
        text, structured = build_structured_fallback_explanation(
            query=query,
            query_analysis=query_analysis,
            references=references,
            llm_configured=False,
        )
        return {
            "answer": text,
            "structured_explanation": structured,
            "llm_used": False,
            "grounding_status": "deterministic_statutory_fallback",
            "unverified_citations_detected": [],
        }

    context = build_grounding_context(references)
    active_model_desc = (
        f"fine-tuned LegalBERT ({retrieval_meta.get('active_model')})"
        if retrieval_meta.get("is_fine_tuned_legalbert")
        else f"hybrid retrieval ({retrieval_meta.get('active_model') or retrieval_meta.get('semantic_backend')} + BM25)"
    )

    prompt = f"""User Legal Query:
"{query}"

Detected Query Intent: {query_analysis.get('intent', 'scenario')}
Requested Acts: {', '.join(query_analysis.get('requested_acts') or ['Both IPC and BNS'])}
Retrieval Engine: {active_model_desc}

Verified Statutory Context (USE ONLY THESE PROVISIONS):
{context}

Produce a clear, accurate legal information response using these exact section headings:

A. Understanding the Situation
B. Potentially Relevant Provisions
C. Act and Section Details
D. Why These Provisions May Be Relevant
E. Important Facts That Need Verification
F. Applicable Statutory Provisions and Punishment
G. Official Source Links
H. Disclaimer and Limitations

MANDATORY GROUNDING RULES:
1. Rely ONLY on the retrieved provisions and cross-references above. Do NOT invent or cite any section numbers, acts, or punishments not present in the context.
2. Distinguish clearly between verbatim statutory text (quote or label as statutory text) and your plain-language explanation.
3. Never assume guilt or automatically classify a commercial/consumer failure (such as an undelivered online order) as criminal cheating without noting civil/contractual alternatives and the requirement of dishonest inducement at inception.
4. For historical IPC queries or IPC-BNS comparisons, explicitly preserve the historical IPC text, show verified BNS correspondence, and explain BNS Section 358 (Repeal and Savings: pre-1 July 2024 offences remain under IPC; on/after 1 July 2024 fall under BNS).
5. Explicitly highlight uncertainty, missing facts, and limitations of the retrieved context.
6. End Section H with: "{DISCLAIMER_TEXT}"
"""

    try:
        completion = client.chat.completions.create(
            model=llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are LawBot 2.0, a strictly grounded Indian legal information assistant. "
                        "You explain Indian Penal Code (IPC 1860) and Bharatiya Nyaya Sanhita (BNS 2023) "
                        "provisions strictly from verified retrieved statutory text. You never fabricate "
                        "laws, never assume criminal guilt, and always distinguish civil vs criminal remedies "
                        "and statutory text vs explanatory commentary."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=1400,
        )
        answer = completion.choices[0].message.content or ""
        unverified = _verify_citations_in_output(answer, references)
        if unverified:
            answer += (
                "\n\n[Grounding Verification Notice: The following section numbers mentioned in prose "
                f"were not part of the retrieved statutory context and should be verified independently: {', '.join(unverified)}.]"
            )
        return {
            "answer": answer,
            "structured_explanation": {
                "format": "A-H markdown",
                "provider": provider,
                "model": llm_model,
            },
            "llm_used": True,
            "grounding_status": "llm_grounded" if not unverified else "llm_grounded_with_citation_warning",
            "unverified_citations_detected": unverified,
        }
    except Exception as exc:
        print(f"[rag] LLM error: {type(exc).__name__}: {exc}")
        text, structured = build_structured_fallback_explanation(
            query=query,
            query_analysis=query_analysis,
            references=references,
            llm_configured=True,
            llm_error=f"{type(exc).__name__}: {exc}",
        )
        return {
            "answer": text,
            "structured_explanation": structured,
            "llm_used": False,
            "grounding_status": "llm_error_fallback",
            "unverified_citations_detected": [],
        }
