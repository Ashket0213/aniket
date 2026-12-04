# backend/lawyer_connect.py
"""
AI-Powered Dynamic Lawyer Connect module for LawBot 2.0.
Provides:
- Dynamic database-backed lawyer search, filtering, sorting, and pagination
- AI legal problem intake & structured classification (with deterministic fallback)
- Deterministic verified-only lawyer ranking engine with configurable weights
- Grounded recommendation explanations built strictly from actual DB fields
- AI consultation case-summary preparation & consent-gated consultation requests
- Administrator verification, profile management, availability, and status workflows
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any

from backend.database import (
    CONSULTATION_STATUSES,
    VERIFICATION_STATUSES,
    dict_from_row,
    get_db,
)
from backend.document_schemas import extract_json_object
from backend.llm_client import get_llm_client

INTAKE_DISCLAIMER = (
    "AI problem classification helps identify relevant practice areas for lawyer discovery "
    "and is not a formal legal opinion or determination."
)

CONSULTATION_DISCLAIMER = (
    "Submitting a consultation request sends your approved inquiry for review. "
    "A consultation is not confirmed until the advocate or platform administrator accepts it."
)

DEFAULT_RANKING_WEIGHTS: dict[str, float] = {
    "specialization": 0.40,
    "location": 0.20,
    "experience": 0.15,
    "consultation_mode": 0.10,
    "language": 0.10,
    "availability": 0.05,
}


def get_ranking_weights() -> dict[str, float]:
    """Read configurable ranking weights from environment or return defaults."""
    weights = dict(DEFAULT_RANKING_WEIGHTS)
    env_map = {
        "specialization": "LAWYER_WEIGHT_SPECIALIZATION",
        "location": "LAWYER_WEIGHT_LOCATION",
        "experience": "LAWYER_WEIGHT_EXPERIENCE",
        "consultation_mode": "LAWYER_WEIGHT_MODE",
        "language": "LAWYER_WEIGHT_LANGUAGE",
        "availability": "LAWYER_WEIGHT_AVAILABILITY",
    }
    for key, env_name in env_map.items():
        raw = os.getenv(env_name, "").strip()
        if raw:
            try:
                val = float(raw)
                if 0.0 <= val <= 1.0:
                    weights[key] = val
            except ValueError:
                pass
    total = sum(weights.values())
    if total > 0:
        weights = {k: round(v / total, 4) for k, v in weights.items()}
    return weights


def _split_csv_field(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if not val:
        return []
    return [part.strip() for part in str(val).split(",") if part.strip()]


def _format_lawyer_public(row: dict[str, Any], availability_slots: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Format a database lawyer row into a clean, transparent public/verified dict."""
    practice_areas = _split_csv_field(row.get("practice_areas") or row.get("specialization"))
    languages = _split_csv_field(row.get("languages"))
    modes = _split_csv_field(row.get("consultation_modes"))
    is_verified = row.get("verification_status") == "Verified"
    exp_verified = bool(row.get("is_verified_experience"))
    exp_years = int(row.get("experience_years") or 0)

    slots = availability_slots if availability_slots is not None else []
    active_slots = [s for s in slots if s.get("is_active", 1)]

    return {
        "id": row["id"],
        "name": row["name"],
        "designation": row.get("designation") or "Advocate",
        "specialization": row.get("specialization") or (practice_areas[0] if practice_areas else "General Practice"),
        "practice_areas": practice_areas,
        "location": row.get("location") or ", ".join(p for p in (row.get("city"), row.get("state")) if p) or "Not specified",
        "city": row.get("city") or "",
        "state": row.get("state") or "",
        "law_firm": row.get("law_firm") or "",
        "qualifications": row.get("qualifications") or "",
        "experience_years": exp_years if exp_years > 0 else None,
        "is_verified_experience": exp_verified,
        "languages": languages,
        "consultation_modes": modes,
        "consultation_fee": row.get("consultation_fee") or None,
        "public_contact": row.get("public_contact") or row.get("contact") or "",
        "profile_url": row.get("profile_url") or "",
        "photo_url": row.get("photo_url") or None,
        "profile": row.get("profile") or "",
        "data_source": row.get("data_source") or "unknown",
        "verification_status": row.get("verification_status") or "Pending Verification",
        "is_verified": is_verified,
        "verification_date": row.get("verification_date"),
        "last_updated": row.get("last_updated"),
        "availability_maintained": bool(active_slots),
        "availability_slots": active_slots,
        "availability_notes": row.get("availability_notes") or "",
    }


def _load_availability_map(conn, lawyer_ids: list[int] | None = None) -> dict[int, list[dict[str, Any]]]:
    if lawyer_ids is not None and not lawyer_ids:
        return {}
    if lawyer_ids:
        placeholders = ",".join("?" for _ in lawyer_ids)
        rows = conn.execute(
            f"SELECT * FROM lawyer_availability WHERE lawyer_id IN ({placeholders}) AND is_active = 1 ORDER BY id",
            tuple(lawyer_ids),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM lawyer_availability WHERE is_active = 1 ORDER BY id"
        ).fetchall()
    mapping: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        d = dict_from_row(r)
        mapping.setdefault(int(d["lawyer_id"]), []).append(d)
    return mapping


# ---------------------------------------------------------------------------
# Public Search, Filters, Sorting, Pagination
# ---------------------------------------------------------------------------


def get_lawyers(
    specialization: str | None = None,
    location: str | None = None,
    language: str | None = None,
    search: str | None = None,
    city: str | None = None,
    state: str | None = None,
    consultation_mode: str | None = None,
    min_experience: int | None = None,
    max_experience: int | None = None,
    available_only: bool = False,
    verified_only: bool = True,
    sort_by: str = "experience_desc",
    page: int = 1,
    page_size: int = 12,
) -> dict[str, Any]:
    """
    Search and filter lawyers dynamically from SQLite with sorting and pagination.
    Defaults to verified_only=True so unverified records never appear as verified lawyers.
    """
    conn = get_db()
    query = "SELECT * FROM lawyers WHERE 1=1"
    params: list[Any] = []

    if verified_only:
        query += " AND verification_status = 'Verified'"

    if search and search.strip():
        q = f"%{search.strip()}%"
        query += (
            " AND (LOWER(name) LIKE LOWER(?) OR LOWER(practice_areas) LIKE LOWER(?) "
            "OR LOWER(specialization) LIKE LOWER(?) OR LOWER(city) LIKE LOWER(?) "
            "OR LOWER(state) LIKE LOWER(?) OR LOWER(law_firm) LIKE LOWER(?) "
            "OR LOWER(profile) LIKE LOWER(?))"
        )
        params.extend([q] * 7)

    if specialization and specialization.lower() not in ("all", "all specializations", ""):
        query += " AND (LOWER(practice_areas) LIKE LOWER(?) OR LOWER(specialization) LIKE LOWER(?))"
        params.extend([f"%{specialization}%", f"%{specialization}%"])

    if location and location.lower() not in ("all", "all locations", ""):
        query += " AND (LOWER(location) LIKE LOWER(?) OR LOWER(city) LIKE LOWER(?) OR LOWER(state) LIKE LOWER(?))"
        params.extend([f"%{location}%", f"%{location}%", f"%{location}%"])

    if city and city.strip():
        query += " AND LOWER(city) LIKE LOWER(?)"
        params.append(f"%{city.strip()}%")

    if state and state.strip():
        query += " AND LOWER(state) LIKE LOWER(?)"
        params.append(f"%{state.strip()}%")

    if language and language.lower() not in ("all", "all languages", ""):
        query += " AND LOWER(languages) LIKE LOWER(?)"
        params.append(f"%{language}%")

    if consultation_mode and consultation_mode.lower() not in ("all", ""):
        query += " AND LOWER(consultation_modes) LIKE LOWER(?)"
        params.append(f"%{consultation_mode}%")

    if min_experience is not None:
        query += " AND is_verified_experience = 1 AND experience_years >= ?"
        params.append(int(min_experience))

    if max_experience is not None:
        query += " AND is_verified_experience = 1 AND experience_years <= ?"
        params.append(int(max_experience))

    if available_only:
        query += " AND EXISTS (SELECT 1 FROM lawyer_availability a WHERE a.lawyer_id = lawyers.id AND a.is_active = 1)"

    order_map = {
        "experience_desc": "is_verified_experience DESC, experience_years DESC, name ASC",
        "experience_asc": "is_verified_experience DESC, experience_years ASC, name ASC",
        "name_asc": "name ASC",
        "updated_desc": "COALESCE(last_updated, '') DESC, id DESC",
    }
    order_clause = order_map.get(sort_by, order_map["experience_desc"])
    query += f" ORDER BY {order_clause}"

    all_rows = [dict_from_row(r) for r in conn.execute(query, params).fetchall()]
    total = len(all_rows)

    page = max(1, int(page))
    page_size = max(1, min(50, int(page_size)))
    total_pages = max(1, (total + page_size - 1) // page_size) if total else 1
    offset = (page - 1) * page_size
    sliced = all_rows[offset : offset + page_size]

    avail_map = _load_availability_map(conn, [int(r["id"]) for r in sliced])
    unverified_total = conn.execute(
        "SELECT COUNT(*) FROM lawyers WHERE verification_status != 'Verified'"
    ).fetchone()[0]
    conn.close()

    formatted = [_format_lawyer_public(r, avail_map.get(int(r["id"]), [])) for r in sliced]
    return {
        "lawyers": formatted,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "verified_only": verified_only,
        "pending_or_unverified_count": int(unverified_total),
    }


def get_lawyer_by_id(lawyer_id: int, include_unverified: bool = True) -> dict[str, Any] | None:
    """Get a single lawyer profile with availability slots and verification history."""
    conn = get_db()
    row = conn.execute("SELECT * FROM lawyers WHERE id = ?", (lawyer_id,)).fetchone()
    if not row:
        conn.close()
        return None

    row_dict = dict_from_row(row)
    if not include_unverified and row_dict.get("verification_status") != "Verified":
        conn.close()
        return None

    avail_map = _load_availability_map(conn, [lawyer_id])
    history_rows = [
        dict_from_row(h)
        for h in conn.execute(
            "SELECT previous_status, new_status, changed_by, reason, source_url, created_at "
            "FROM lawyer_verification_history WHERE lawyer_id = ? ORDER BY id DESC LIMIT 10",
            (lawyer_id,),
        ).fetchall()
    ]
    conn.close()

    formatted = _format_lawyer_public(row_dict, avail_map.get(lawyer_id, []))
    formatted["verification_history"] = history_rows
    return formatted


def get_lawyer_availability(lawyer_id: int) -> dict[str, Any] | None:
    conn = get_db()
    row = conn.execute("SELECT id, name, verification_status, availability_notes FROM lawyers WHERE id = ?", (lawyer_id,)).fetchone()
    if not row:
        conn.close()
        return None
    slots = [
        dict_from_row(s)
        for s in conn.execute(
            "SELECT * FROM lawyer_availability WHERE lawyer_id = ? AND is_active = 1 ORDER BY id",
            (lawyer_id,),
        ).fetchall()
    ]
    conn.close()
    return {
        "lawyer_id": lawyer_id,
        "lawyer_name": row["name"],
        "availability_maintained": bool(slots),
        "slots": slots,
        "notes": row["availability_notes"] or (
            "Real-time calendar slots are not maintained for this advocate; submit a consultation request to coordinate scheduling."
            if not slots
            else ""
        ),
    }


def get_filter_options(verified_only: bool = True) -> dict[str, Any]:
    """Get dynamic dropdown options from SQLite."""
    conn = get_db()
    where = "WHERE verification_status = 'Verified'" if verified_only else ""
    rows = conn.execute(
        f"SELECT specialization, practice_areas, city, state, location, languages, consultation_modes FROM lawyers {where}"
    ).fetchall()
    conn.close()

    specs: set[str] = set()
    cities: set[str] = set()
    states: set[str] = set()
    locations: set[str] = set()
    languages: set[str] = set()
    modes: set[str] = set()

    for r in rows:
        for s in _split_csv_field(r["practice_areas"] or r["specialization"]):
            specs.add(s)
        if r["city"]:
            cities.add(r["city"].strip())
        if r["state"]:
            states.add(r["state"].strip())
        if r["location"] and r["location"] != "Not specified":
            locations.add(r["location"].strip())
        for lang in _split_csv_field(r["languages"]):
            languages.add(lang)
        for mode in _split_csv_field(r["consultation_modes"]):
            modes.add(mode)

    return {
        "specializations": sorted(specs),
        "cities": sorted(cities),
        "states": sorted(states),
        "locations": sorted(locations),
        "languages": sorted(languages),
        "consultation_modes": sorted(modes),
    }


# ---------------------------------------------------------------------------
# AI Legal Problem Intake (Structured & Validated)
# ---------------------------------------------------------------------------

_LEGAL_CATEGORY_KEYWORDS: list[tuple[str, list[str], list[str]]] = [
    ("Property Law", ["Property Law", "Civil Law", "Real Estate"], ["landlord", "tenant", "rent", "security deposit", "lease", "property", "eviction", "rera", "flat", "land", "encroachment", "title"]),
    ("Criminal Law", ["Criminal Law"], ["fir", "police", "arrest", "bail", "theft", "assault", "fraud", "cheating", "420", "bns", "ipc", "criminal", "stalking", "harassment"]),
    ("Family Law", ["Family Law", "Matrimonial Law"], ["divorce", "custody", "alimony", "maintenance", "marriage", "matrimonial", "domestic violence", "dowry", "child support", "probate"]),
    ("Cyber Law", ["Cyber Law", "IT & Data Protection"], ["cyber", "phishing", "hacked", "upi", "online scam", "deepfake", "data breach", "social media", "it act", "dpdpa"]),
    ("Labour Law", ["Labour Law", "Employment Law"], ["employer", "salary", "unpaid wages", "termination", "fired", "posh", "workplace", "provident fund", "gratuity", "employment"]),
    ("Consumer Law", ["Consumer Law"], ["defective", "refund", "warranty", "e-commerce", "consumer", "airline", "insurance claim", "service deficiency"]),
    ("Corporate Law", ["Corporate Law", "Commercial Law"], ["company", "startup", "shareholder", "founder", "mca", "nclt", "partnership", "breach of contract", "vendor", "invoice"]),
    ("Intellectual Property Law", ["Intellectual Property Law"], ["trademark", "copyright", "patent", "logo", "piracy", "trade secret", "infringement"]),
    ("Tax Law", ["Tax Law", "GST"], ["income tax", "gst", "tax notice", "itat", "tds", "assessment"]),
    ("Constitutional Law", ["Constitutional Law", "Administrative Law"], ["writ", "fundamental right", "pil", "government order", "municipality", "public authority"]),
]

_KNOWN_CITIES = [
    "mumbai", "delhi", "new delhi", "bengaluru", "bangalore", "pune", "hyderabad",
    "chennai", "kolkata", "ahmedabad", "jaipur", "thiruvananthapuram", "lucknow",
    "chandigarh", "surat", "noida", "gurugram", "gurgaon",
]

_KNOWN_MODES = {
    "online": "Video",
    "video": "Video",
    "zoom": "Video",
    "call": "Phone",
    "phone": "Phone",
    "in-person": "In-Person",
    "in person": "In-Person",
    "office": "In-Person",
    "visit": "In-Person",
}


def _classify_intake_deterministic(
    message: str,
    existing_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ctx = dict(existing_context or {})
    combined_text = " ".join(
        str(x).strip()
        for x in (
            message,
            ctx.get("issue_type") or "",
            ctx.get("preferred_specialization") or "",
            ctx.get("additional_details") or "",
        )
        if x
    )
    low = combined_text.lower()

    best_cat = str(ctx.get("preferred_specialization") or ctx.get("legal_category") or "Civil Law")
    best_specs: list[str] = list(ctx.get("specializations") or [])
    matched_kws: list[str] = []
    best_hits = 0
    for cat, specs, kws in _LEGAL_CATEGORY_KEYWORDS:
        hits_list = [kw for kw in kws if kw in low]
        if len(hits_list) > best_hits:
            best_hits = len(hits_list)
            best_cat = cat
            best_specs = list(specs)
            matched_kws = hits_list

    if ctx.get("preferred_specialization"):
        pref = str(ctx["preferred_specialization"]).strip()
        if pref and pref not in best_specs:
            best_specs.insert(0, pref)
        if best_hits == 0:
            best_cat = pref

    if not best_specs:
        best_specs = [best_cat]

    location = ctx.get("location")
    if not location:
        for city in _KNOWN_CITIES:
            if re.search(rf"\b{re.escape(city)}\b", low):
                location = "Bengaluru" if city == "bangalore" else city.title()
                break

    mode = ctx.get("consultation_mode")
    if not mode:
        for token, norm_mode in _KNOWN_MODES.items():
            if re.search(rf"\b{re.escape(token)}\b", low):
                mode = norm_mode
                break

    language = ctx.get("language")
    if not language:
        for lang in ("English", "Hindi", "Marathi", "Tamil", "Telugu", "Kannada", "Bengali", "Gujarati", "Malayalam", "Punjabi"):
            if re.search(rf"\b{lang.lower()}\b", low):
                language = lang
                break

    urgency = str(ctx.get("urgency") or "Normal")
    if urgency == "Normal":
        if any(w in low for w in ("urgent", "arrest", "warrant", "tomorrow", "immediately", "emergency", "evict")):
            urgency = "Urgent"
        elif any(w in low for w in ("soon", "this week", "notice period", "deadline")):
            urgency = "High"

    missing: list[str] = []
    follow_ups: list[str] = []
    if not location:
        missing.append("location")
        follow_ups.append("Which city or state are you located in (or where did the legal issue occur)?")
    if not mode:
        missing.append("consultation_mode")
        follow_ups.append("Do you prefer a Video, Phone, or In-Person consultation?")
    if not language:
        missing.append("language")
        follow_ups.append("Which language would you prefer for the consultation (e.g., English, Hindi, Marathi)?")

    issue = message.strip()
    if len(issue) > 110:
        issue = issue[:107].rstrip() + "..."

    suggested_spec = best_specs[0]
    keywords = list(dict.fromkeys(matched_kws + [best_cat, suggested_spec] + ([location] if location else [])))[:8]
    problem_summary = (
        f"Inquiry classified under {best_cat} (suggested specialization: {suggested_spec})"
        + (f" in {location}" if location else "")
        + f". Urgency assessed as {urgency} based on: {issue}"
    )
    next_steps = [
        "Preserve all supporting records (agreements, notices, receipts, messages, and dates).",
        f"Review verified {suggested_spec} advocates matched below and inspect their official profile sources.",
        "Prepare a concise consultation summary and submit a request only after reviewing and approving consent.",
    ]

    return {
        "legal_category": best_cat,
        "suggested_specialization": suggested_spec,
        "issue": issue,
        "problem_summary": problem_summary,
        "specializations": best_specs,
        "search_keywords": keywords,
        "recommended_next_steps": next_steps,
        "location": location,
        "consultation_mode": mode,
        "language": language,
        "urgency": urgency,
        "missing_information": missing,
        "follow_up_questions": follow_ups,
        "ready_for_recommendations": "location" not in missing or bool(best_specs),
        "llm_used": False,
        "disclaimer": INTAKE_DISCLAIMER,
    }


def classify_legal_intake(
    message: str,
    conversation_history: list[dict[str, str]] | None = None,
    existing_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Use the existing LLM client (with strict JSON validation + deterministic fallback)
    to classify the user's legal problem and ask only necessary follow-up questions.
    """
    if not message or not message.strip():
        raise ValueError("Please describe your legal issue.")

    det = _classify_intake_deterministic(message, existing_context)
    client, model, _ = get_llm_client()
    if client is None:
        return det

    hist_str = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
        for m in (conversation_history or [])[-6:]
    )

    prompt = f"""Analyze the user's legal problem description and extract structured intake metadata.
Return STRICT JSON:
{{
  "legal_category": "e.g., Property Law, Criminal Law, Family Law, Cyber Law, Labour Law, Consumer Law, Corporate Law, Civil Law",
  "suggested_specialization": "primary legal specialization",
  "issue": "concise 3-8 word issue summary",
  "problem_summary": "1-2 sentence neutral summary of the user's stated situation",
  "specializations": ["Primary Specialization", "Secondary Specialization"],
  "search_keywords": ["3-6 relevant legal search keywords"],
  "recommended_next_steps": ["2-3 practical preparation steps without giving definitive legal advice or claiming a lawyer accepted"],
  "location": "City or State if explicitly provided, else null",
  "consultation_mode": "Video | Phone | In-Person | null",
  "language": "Preferred language if explicitly provided, else null",
  "urgency": "Low | Normal | High | Urgent",
  "missing_information": ["list only truly missing helpful fields among location, consultation_mode, language"],
  "follow_up_questions": ["at most 2 concise follow-up questions for missing information only"]
}}

Context already collected: {json.dumps(existing_context or {})}
{f"Conversation history:{chr(10)}{hist_str}{chr(10)}" if hist_str else ""}
Latest user message: "{message.strip()}"

RULES:
- Only populate location/consultation_mode/language if explicitly stated by the user.
- NEVER invent lawyers or claim any lawyer has accepted a consultation.
- Do NOT make legal conclusions or promise outcomes."""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You triage legal inquiries into practice areas and extract user preferences as valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=650,
            temperature=0.1,
        )
        parsed = extract_json_object(completion.choices[0].message.content or "")
        if not parsed:
            return det

        specs = parsed.get("specializations")
        if not isinstance(specs, list) or not specs:
            specs = det["specializations"]
        else:
            specs = [str(s).strip() for s in specs if str(s).strip()]

        location = parsed.get("location") or det.get("location")
        if isinstance(location, str) and location.strip().lower() in ("null", "none", "unknown", ""):
            location = None
        mode = parsed.get("consultation_mode") or det.get("consultation_mode")
        if isinstance(mode, str) and mode.strip().lower() in ("null", "none", "unknown", ""):
            mode = None
        language = parsed.get("language") or det.get("language")
        if isinstance(language, str) and language.strip().lower() in ("null", "none", "unknown", ""):
            language = None

        urgency = str(parsed.get("urgency") or det["urgency"]).strip().title()
        if urgency not in ("Low", "Normal", "High", "Urgent"):
            urgency = "Normal"

        missing = []
        follow_ups = []
        if not location:
            missing.append("location")
        if not mode:
            missing.append("consultation_mode")
        if not language:
            missing.append("language")

        raw_fq = parsed.get("follow_up_questions")
        if isinstance(raw_fq, list) and missing:
            follow_ups = [str(q).strip() for q in raw_fq if str(q).strip()][:2]
        elif missing:
            follow_ups = det["follow_up_questions"]

        kws = parsed.get("search_keywords")
        search_keywords = (
            [str(k).strip() for k in kws if str(k).strip()][:8]
            if isinstance(kws, list) and kws
            else det["search_keywords"]
        )
        steps = parsed.get("recommended_next_steps")
        next_steps = (
            [str(s).strip() for s in steps if str(s).strip()][:4]
            if isinstance(steps, list) and steps
            else det["recommended_next_steps"]
        )

        return {
            "legal_category": str(parsed.get("legal_category") or det["legal_category"]).strip(),
            "suggested_specialization": str(parsed.get("suggested_specialization") or specs[0]).strip(),
            "issue": str(parsed.get("issue") or det["issue"]).strip(),
            "problem_summary": str(parsed.get("problem_summary") or det["problem_summary"]).strip(),
            "specializations": specs,
            "search_keywords": search_keywords,
            "recommended_next_steps": next_steps,
            "location": location,
            "consultation_mode": mode,
            "language": language,
            "urgency": urgency,
            "missing_information": missing,
            "follow_up_questions": follow_ups,
            "ready_for_recommendations": True,
            "llm_used": True,
            "disclaimer": INTAKE_DISCLAIMER,
        }
    except Exception:
        return det


# ---------------------------------------------------------------------------
# Deterministic Verified-Only Lawyer Recommendation Engine
# ---------------------------------------------------------------------------


def _token_overlap_score(needles: list[str], haystack_items: list[str]) -> float:
    if not needles or not haystack_items:
        return 0.0
    hay_text = " ".join(haystack_items).lower()
    hay_tokens = set(re.findall(r"[a-z]{3,}", hay_text))
    best = 0.0
    for needle in needles:
        n_low = needle.lower().strip()
        if not n_low:
            continue
        if n_low in hay_text:
            best = max(best, 1.0)
            continue
        n_tokens = {t for t in re.findall(r"[a-z]{3,}", n_low) if t not in {"law", "legal", "and", "the"}}
        if n_tokens and hay_tokens:
            overlap = len(n_tokens & hay_tokens) / len(n_tokens)
            best = max(best, overlap)
    return min(1.0, best)


def _score_lawyer(
    lawyer: dict[str, Any],
    intake: dict[str, Any],
    weights: dict[str, float],
) -> tuple[float, dict[str, Any]]:
    """
    Score a VERIFIED lawyer deterministically.
    Missing or unverified fields strictly receive 0 points.
    """
    need_specs = list(intake.get("specializations") or [])
    if intake.get("legal_category"):
        need_specs.append(str(intake["legal_category"]))
    lawyer_specs = lawyer.get("practice_areas") or [lawyer.get("specialization", "")]
    spec_score = _token_overlap_score(need_specs, lawyer_specs)

    # Location match
    loc_score = 0.0
    req_loc = str(intake.get("location") or "").strip().lower()
    if req_loc:
        l_city = str(lawyer.get("city") or "").lower()
        l_state = str(lawyer.get("state") or "").lower()
        l_full = str(lawyer.get("location") or "").lower()
        if req_loc == l_city or (l_city and l_city in req_loc) or (req_loc in l_city):
            loc_score = 1.0
        elif req_loc in l_state or req_loc in l_full:
            loc_score = 0.75

    # Verified experience ONLY (0 points if unverified or missing)
    exp_score = 0.0
    if lawyer.get("is_verified_experience") and lawyer.get("experience_years"):
        exp_score = min(1.0, float(lawyer["experience_years"]) / 20.0)

    # Consultation mode match (0 points if lawyer modes missing)
    mode_score = 0.0
    req_mode = str(intake.get("consultation_mode") or "").strip().lower()
    l_modes = [m.lower() for m in (lawyer.get("consultation_modes") or [])]
    if req_mode and l_modes:
        if any(req_mode in m or m in req_mode for m in l_modes):
            mode_score = 1.0

    # Language match
    lang_score = 0.0
    req_lang = str(intake.get("language") or "").strip().lower()
    l_langs = [l.lower() for l in (lawyer.get("languages") or [])]
    if req_lang and l_langs:
        if any(req_lang == l or req_lang in l for l in l_langs):
            lang_score = 1.0

    # Actual maintained availability ONLY (0 points if not maintained)
    avail_score = 1.0 if lawyer.get("availability_maintained") else 0.0

    total = (
        weights["specialization"] * spec_score
        + weights["location"] * loc_score
        + weights["experience"] * exp_score
        + weights["consultation_mode"] * mode_score
        + weights["language"] * lang_score
        + weights["availability"] * avail_score
    )

    breakdown = {
        "specialization_score": round(spec_score, 3),
        "location_score": round(loc_score, 3),
        "experience_score": round(exp_score, 3),
        "consultation_mode_score": round(mode_score, 3),
        "language_score": round(lang_score, 3),
        "availability_score": round(avail_score, 3),
        "weighted_total": round(total, 4),
    }
    return total, breakdown


def _build_grounded_explanation(
    lawyer: dict[str, Any],
    intake: dict[str, Any],
    breakdown: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic field-grounded explanation; zero fabricated attributes."""
    reasons: list[str] = []
    limitations: list[str] = []

    specs = ", ".join(lawyer.get("practice_areas") or []) or lawyer.get("specialization", "Not specified")
    reasons.append(f"Verified practice areas include {specs}, matching {intake.get('legal_category') or 'your inquiry'}.")

    if breakdown["location_score"] > 0:
        reasons.append(f"Location matches ({lawyer.get('location')}).")
    elif intake.get("location"):
        limitations.append(f"Advocate is based in {lawyer.get('location')}, which differs from {intake.get('location')}.")

    if lawyer.get("is_verified_experience") and lawyer.get("experience_years"):
        reasons.append(f"Verified experience: {lawyer['experience_years']} years.")
    else:
        limitations.append("Years of experience are not independently verified.")

    if lawyer.get("consultation_modes"):
        reasons.append(f"Consultation modes: {', '.join(lawyer['consultation_modes'])}.")
    else:
        limitations.append("Supported consultation modes not specified.")

    if not lawyer.get("availability_maintained"):
        limitations.append("Real-time calendar availability is not maintained; scheduling is confirmed upon acceptance.")

    if not lawyer.get("qualifications"):
        limitations.append("Academic/Bar qualifications not listed.")

    return {
        "summary": " ".join(reasons),
        "verified_specializations": lawyer.get("practice_areas") or [],
        "location_compatibility": (
            f"Matches {intake.get('location')}" if breakdown["location_score"] > 0 else f"Located in {lawyer.get('location')}"
        ),
        "consultation_options": lawyer.get("consultation_modes") or [],
        "verified_experience": (
            f"{lawyer['experience_years']} years (verified)"
            if lawyer.get("is_verified_experience") and lawyer.get("experience_years")
            else "Not verified"
        ),
        "limitations": limitations,
        "source": lawyer.get("data_source"),
        "profile_url": lawyer.get("profile_url") or None,
    }


def _enrich_explanation_with_llm(
    lawyer: dict[str, Any],
    intake: dict[str, Any],
    base_expl: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    client, model, _ = get_llm_client()
    if client is None:
        return base_expl, False

    factual_record = {
        "name": lawyer["name"],
        "designation": lawyer["designation"],
        "practice_areas": lawyer["practice_areas"],
        "location": lawyer["location"],
        "law_firm": lawyer["law_firm"],
        "qualifications": lawyer["qualifications"],
        "verified_experience_years": lawyer["experience_years"] if lawyer["is_verified_experience"] else None,
        "languages": lawyer["languages"],
        "consultation_modes": lawyer["consultation_modes"],
        "availability_maintained": lawyer["availability_maintained"],
        "verification_status": lawyer["verification_status"],
        "data_source": lawyer["data_source"],
    }

    prompt = f"""Write a concise, factual 2-3 sentence recommendation explanation for why this verified lawyer matches the user's inquiry.
ONLY use facts present in the database record below.
NEVER invent ratings, win rates, Bar enrollment numbers, case counts, or unverified experience.
Explicitly mention any missing/unverified details from the limitations list if relevant.

User inquiry: {json.dumps(intake)}
Verified database record: {json.dumps(factual_record)}
Known limitations: {json.dumps(base_expl['limitations'])}

Return STRICT JSON: {{"summary": "..."}}"""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Explain lawyer recommendations strictly from verified database fields. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=220,
            temperature=0.1,
        )
        parsed = extract_json_object(completion.choices[0].message.content or "")
        if parsed and isinstance(parsed.get("summary"), str) and parsed["summary"].strip():
            updated = dict(base_expl)
            updated["summary"] = parsed["summary"].strip()
            return updated, True
    except Exception:
        pass
    return base_expl, False


def recommend_lawyers(
    intake: dict[str, Any],
    top_k: int = 5,
    use_llm_explanations: bool = True,
) -> dict[str, Any]:
    """
    Recommend ONLY verified lawyers matching the user's structured legal problem.
    Never returns unverified or unrelated profiles to pad empty results.
    """
    weights = get_ranking_weights()
    verified_data = get_lawyers(verified_only=True, page=1, page_size=200)
    verified_lawyers = verified_data["lawyers"]
    unverified_count = verified_data["pending_or_unverified_count"]

    if not verified_lawyers:
        return {
            "recommendations": [],
            "total_verified_candidates": 0,
            "pending_verification_count": unverified_count,
            "weights": weights,
            "no_match_reason": (
                "No verified lawyer profiles are currently available in the directory. "
                f"{unverified_count} profile(s) are awaiting administrator verification and are excluded from recommendations."
                if unverified_count
                else "No verified lawyer profiles are registered yet. Administrators can import and verify advocates via the verification workflow."
            ),
            "disclaimer": INTAKE_DISCLAIMER,
        }

    scored: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for lawyer in verified_lawyers:
        total, breakdown = _score_lawyer(lawyer, intake, weights)
        # Strict relevance gate: never recommend unrelated specializations
        if breakdown["specialization_score"] < 0.35:
            continue
        scored.append((total, lawyer, breakdown))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_matches = scored[: max(1, min(10, top_k))]

    if not top_matches:
        return {
            "recommendations": [],
            "total_verified_candidates": len(verified_lawyers),
            "pending_verification_count": unverified_count,
            "weights": weights,
            "no_match_reason": (
                f"No verified advocate matched '{intake.get('legal_category') or 'your legal category'}'. "
                "Try broadening your specialization or checking back after additional advocates are verified."
            ),
            "disclaimer": INTAKE_DISCLAIMER,
        }

    recommendations: list[dict[str, Any]] = []
    llm_used = False
    for rank, (score, lawyer, breakdown) in enumerate(top_matches, start=1):
        base_expl = _build_grounded_explanation(lawyer, intake, breakdown)
        if use_llm_explanations:
            expl, used = _enrich_explanation_with_llm(lawyer, intake, base_expl)
            llm_used = llm_used or used
        else:
            expl = base_expl

        recommendations.append(
            {
                "rank": rank,
                "match_score": round(score * 100, 1),
                "score_breakdown": breakdown,
                "lawyer": lawyer,
                "explanation": expl,
            }
        )

    return {
        "recommendations": recommendations,
        "total_verified_candidates": len(verified_lawyers),
        "pending_verification_count": unverified_count,
        "weights": weights,
        "llm_used": llm_used,
        "no_match_reason": None,
        "disclaimer": INTAKE_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# AI Consultation Preparation & Consent-Gated Consultation Requests
# ---------------------------------------------------------------------------


def prepare_consultation_summary(
    legal_issue: str,
    facts: str = "",
    important_dates: str = "",
    intake_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate an editable structured consultation brief for user review before sharing."""
    issue_clean = (legal_issue or "").strip()
    facts_clean = (facts or "").strip()
    dates_clean = (important_dates or "").strip()
    if not issue_clean and not facts_clean:
        raise ValueError("Provide a legal issue or background facts to prepare a consultation brief.")

    ctx = intake_context or {}
    category = str(ctx.get("legal_category") or "General Legal Inquiry")

    fallback = {
        "legal_concern": f"{category}: {issue_clean or facts_clean[:120]}",
        "facts_provided": facts_clean or issue_clean,
        "important_dates": [d.strip() for d in dates_clean.split(",") if d.strip()] if dates_clean else [],
        "main_questions": [
            "What legal remedies and immediate steps are available under applicable Indian law?",
            "What timeline, notice requirements, and estimated legal costs should I expect?",
        ],
        "documents_to_bring": [
            "Any relevant contracts, agreements, receipts, or notices",
            "Written communications (emails, messages, or letters) related to the dispute",
            "Government-issued photo ID",
        ],
        "missing_information": list(ctx.get("missing_information") or (["Exact timeline/dates"] if not dates_clean else [])),
        "llm_used": False,
        "note": "Review and edit this summary before giving consent to share it with the selected advocate.",
    }

    client, model, _ = get_llm_client()
    if client is None:
        return fallback

    prompt = f"""Organize the user's consultation details into a concise, factual preparation brief for an advocate.
Return STRICT JSON:
{{
  "legal_concern": "1-2 sentence concise summary",
  "facts_provided": "factual narrative based ONLY on user input",
  "important_dates": ["list of dates mentioned by user, or []"],
  "main_questions": ["2-4 focused questions to ask the advocate"],
  "documents_to_bring": ["2-5 practical documents relevant to this inquiry"],
  "missing_information": ["factual gaps the advocate may ask about"]
}}

User issue: {issue_clean}
Facts: {facts_clean}
Important dates: {dates_clean}
Category context: {category}

RULE: Do NOT invent facts, dates, or unsupported legal claims."""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Prepare structured consultation briefs strictly from user-provided facts. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=550,
            temperature=0.1,
        )
        parsed = extract_json_object(completion.choices[0].message.content or "")
        if not parsed:
            return fallback

        return {
            "legal_concern": str(parsed.get("legal_concern") or fallback["legal_concern"]).strip(),
            "facts_provided": str(parsed.get("facts_provided") or fallback["facts_provided"]).strip(),
            "important_dates": [str(x).strip() for x in (parsed.get("important_dates") or []) if str(x).strip()],
            "main_questions": [str(x).strip() for x in (parsed.get("main_questions") or fallback["main_questions"]) if str(x).strip()],
            "documents_to_bring": [str(x).strip() for x in (parsed.get("documents_to_bring") or fallback["documents_to_bring"]) if str(x).strip()],
            "missing_information": [str(x).strip() for x in (parsed.get("missing_information") or []) if str(x).strip()],
            "llm_used": True,
            "note": fallback["note"],
        }
    except Exception:
        return fallback


def _compute_duplicate_hash(lawyer_id: int | None, contact_info: str, legal_issue: str) -> str:
    norm = f"{lawyer_id or 0}|{' '.join(contact_info.lower().split())}|{' '.join(legal_issue.lower().split())}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def create_consultation_request(data: dict[str, Any]) -> dict[str, Any]:
    """
    Create a consultation request with explicit consent enforcement,
    duplicate detection, and notification audit logging.
    Requests always start as 'Pending' (never confirmed automatically).
    """
    if not data.get("consent_given"):
        raise ValueError(
            "Explicit user consent is required before sharing your consultation summary and contact details."
        )

    lawyer_id = data.get("lawyer_id")
    lawyer_row = None
    conn = get_db()
    if lawyer_id is not None:
        lawyer_row = conn.execute(
            "SELECT id, name, verification_status, public_contact, contact FROM lawyers WHERE id = ?",
            (int(lawyer_id),),
        ).fetchone()
        if not lawyer_row:
            conn.close()
            raise LookupError("Selected lawyer was not found.")
        if lawyer_row["verification_status"] != "Verified":
            conn.close()
            raise ValueError(
                "Consultations can only be requested with Verified advocates. "
                f"This profile is currently '{lawyer_row['verification_status']}'."
            )

    dup_hash = _compute_duplicate_hash(
        int(lawyer_id) if lawyer_id is not None else None,
        str(data["contact_info"]),
        str(data["legal_issue"]),
    )
    existing_dup = conn.execute(
        "SELECT id, status FROM consultation_requests "
        "WHERE duplicate_hash = ? AND status IN ('Pending', 'Accepted')",
        (dup_hash,),
    ).fetchone()
    if existing_dup:
        conn.close()
        raise FileExistsError(
            f"A similar active consultation request (#{existing_dup['id']}, status: {existing_dup['status']}) already exists."
        )

    now = datetime.now(timezone.utc).isoformat()
    case_summary_json = json.dumps(data.get("case_summary") or {})

    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO consultation_requests (
            name, legal_issue, preferred_language, preferred_date,
            contact_info, description, lawyer_id, status,
            consultation_mode, case_summary_json, consent_given,
            consent_timestamp, user_email, user_phone, urgency,
            updated_at, duplicate_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Pending', ?, ?, 1, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(data["name"]).strip(),
            str(data["legal_issue"]).strip(),
            str(data.get("preferred_language") or "").strip(),
            str(data.get("preferred_date") or "").strip(),
            str(data["contact_info"]).strip(),
            str(data.get("description") or "").strip(),
            int(lawyer_id) if lawyer_id is not None else None,
            str(data.get("consultation_mode") or "").strip(),
            case_summary_json,
            now,
            str(data.get("user_email") or "").strip(),
            str(data.get("user_phone") or "").strip(),
            str(data.get("urgency") or "Normal").strip(),
            now,
            dup_hash,
        ),
    )
    request_id = int(cursor.lastrowid)

    recipient = (
        (lawyer_row["public_contact"] or lawyer_row["contact"] or lawyer_row["name"])
        if lawyer_row
        else "platform_admin_queue"
    )
    notif_payload = {
        "consultation_id": request_id,
        "lawyer_id": lawyer_id,
        "legal_issue": str(data["legal_issue"]).strip(),
        "status": "Pending",
    }
    conn.execute(
        """
        INSERT INTO consultation_notifications
            (consultation_id, channel, recipient, payload_json, delivery_status)
        VALUES (?, 'admin_queue', ?, ?, 'queued')
        """,
        (request_id, recipient, json.dumps(notif_payload)),
    )
    conn.commit()
    conn.close()

    return {
        "id": request_id,
        "status": "Pending",
        "confirmed": False,
        "lawyer_id": lawyer_id,
        "lawyer_name": lawyer_row["name"] if lawyer_row else None,
        "notification_channel": "admin_queue",
        "message": (
            "Consultation request submitted with status 'Pending'. "
            "It will only be confirmed once reviewed and accepted by the advocate or administrator."
        ),
        "disclaimer": CONSULTATION_DISCLAIMER,
    }


def get_consultation_requests(status: str | None = None) -> list[dict[str, Any]]:
    """Admin-only listing of consultation requests with attached lawyer names."""
    conn = get_db()
    sql = (
        "SELECT c.*, l.name AS lawyer_name, l.verification_status AS lawyer_verification_status "
        "FROM consultation_requests c LEFT JOIN lawyers l ON c.lawyer_id = l.id WHERE 1=1"
    )
    params: list[Any] = []
    if status and status.strip():
        sql += " AND c.status = ?"
        params.append(status.strip())
    sql += " ORDER BY c.created_at DESC, c.id DESC"
    rows = conn.execute(sql, params).fetchall()
    conn.close()

    results: list[dict[str, Any]] = []
    for r in rows:
        d = dict_from_row(r)
        try:
            d["case_summary"] = json.loads(d.pop("case_summary_json") or "{}")
        except json.JSONDecodeError:
            d["case_summary"] = {}
        d["consent_given"] = bool(d.get("consent_given"))
        results.append(d)
    return results


def update_consultation_status(
    consultation_id: int,
    new_status: str,
    admin_notes: str = "",
    actor: str = "admin",
) -> dict[str, Any] | None:
    if new_status not in CONSULTATION_STATUSES:
        raise ValueError(f"Invalid status. Allowed: {', '.join(CONSULTATION_STATUSES)}")

    conn = get_db()
    row = conn.execute("SELECT * FROM consultation_requests WHERE id = ?", (consultation_id,)).fetchone()
    if not row:
        conn.close()
        return None

    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE consultation_requests SET status = ?, admin_notes = ?, updated_at = ? WHERE id = ?",
        (new_status, admin_notes.strip(), now, consultation_id),
    )
    conn.execute(
        """
        INSERT INTO consultation_notifications
            (consultation_id, channel, recipient, payload_json, delivery_status)
        VALUES (?, 'status_update_log', ?, ?, 'recorded')
        """,
        (
            consultation_id,
            row["contact_info"],
            json.dumps({"previous_status": row["status"], "new_status": new_status, "actor": actor}),
        ),
    )
    conn.commit()
    updated = conn.execute("SELECT * FROM consultation_requests WHERE id = ?", (consultation_id,)).fetchone()
    conn.close()
    return dict_from_row(updated)


def get_consultation_status_for_user(request_id: int, contact_info: str) -> dict[str, Any] | None:
    """
    Privacy-safe user lookup of a submitted consultation request status.
    Requires both matching request_id and normalized contact_info.
    """
    norm_contact = " ".join((contact_info or "").strip().lower().split())
    if not norm_contact:
        return None

    conn = get_db()
    row = conn.execute(
        "SELECT c.id, c.legal_issue, c.status, c.consultation_mode, c.preferred_date, "
        "c.contact_info, c.user_email, c.user_phone, c.admin_notes, c.created_at, c.updated_at, "
        "l.name AS lawyer_name "
        "FROM consultation_requests c LEFT JOIN lawyers l ON c.lawyer_id = l.id "
        "WHERE c.id = ?",
        (int(request_id),),
    ).fetchone()
    conn.close()
    if not row:
        return None

    stored_contacts = {
        " ".join(str(row[k] or "").strip().lower().split())
        for k in ("contact_info", "user_email", "user_phone")
        if row[k]
    }
    if norm_contact not in stored_contacts:
        return None

    return {
        "id": row["id"],
        "status": row["status"],
        "confirmed": row["status"] == "Accepted",
        "lawyer_name": row["lawyer_name"],
        "legal_issue": row["legal_issue"],
        "consultation_mode": row["consultation_mode"],
        "preferred_date": row["preferred_date"],
        "admin_notes": row["admin_notes"] or "",
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "disclaimer": CONSULTATION_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# Administrator Lawyer CRUD & Verification Workflow
# ---------------------------------------------------------------------------


def admin_list_lawyers(verification_status: str | None = None) -> list[dict[str, Any]]:
    conn = get_db()
    sql = "SELECT * FROM lawyers WHERE 1=1"
    params: list[Any] = []
    if verification_status and verification_status.strip():
        sql += " AND verification_status = ?"
        params.append(verification_status.strip())
    sql += " ORDER BY id DESC"
    rows = [dict_from_row(r) for r in conn.execute(sql, params).fetchall()]
    avail_map = _load_availability_map(conn, [int(r["id"]) for r in rows])
    conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        item = _format_lawyer_public(r, avail_map.get(int(r["id"]), []))
        try:
            item["conflict_flags"] = json.loads(r.get("conflict_flags_json") or "[]")
        except json.JSONDecodeError:
            item["conflict_flags"] = []
        out.append(item)
    return out


def admin_create_lawyer(payload: dict[str, Any], actor: str = "admin") -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    areas = _split_csv_field(payload.get("practice_areas") or payload.get("specialization"))
    if not areas:
        raise ValueError("At least one practice area is required.")
    langs = _split_csv_field(payload.get("languages"))
    modes = _split_csv_field(payload.get("consultation_modes"))
    city = str(payload.get("city") or "").strip()
    state = str(payload.get("state") or "").strip()
    loc = ", ".join(p for p in (city, state) if p) or str(payload.get("location") or "Not specified").strip()
    status = str(payload.get("verification_status") or "Pending Verification").strip()
    if status not in VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification status. Allowed: {', '.join(VERIFICATION_STATUSES)}")

    exp_years = int(payload.get("experience_years") or 0)
    is_verified_exp = 1 if (status == "Verified" and bool(payload.get("is_verified_experience")) and exp_years > 0) else 0
    ver_date = now if status == "Verified" else None
    ver_by = actor if status == "Verified" else None

    conn = get_db()
    cur = conn.execute(
        """
        INSERT INTO lawyers (
            name, specialization, location, languages, experience_years,
            profile, contact, availability, designation, practice_areas,
            city, state, law_firm, qualifications, consultation_modes,
            public_contact, profile_url, data_source, verification_status,
            verification_date, verified_by, last_updated, consultation_fee,
            photo_url, is_verified_experience, availability_notes, source_provenance_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(payload["name"]).strip(),
            areas[0],
            loc,
            ", ".join(langs),
            exp_years,
            str(payload.get("profile") or "").strip(),
            str(payload.get("public_contact") or "").strip(),
            "Maintained via availability slots" if payload.get("availability_notes") else "Not maintained",
            str(payload.get("designation") or "Advocate").strip(),
            ", ".join(areas),
            city,
            state,
            str(payload.get("law_firm") or "").strip(),
            str(payload.get("qualifications") or "").strip(),
            ", ".join(modes),
            str(payload.get("public_contact") or "").strip(),
            str(payload.get("profile_url") or "").strip(),
            str(payload.get("data_source") or "admin_manual_entry").strip(),
            status,
            ver_date,
            ver_by,
            now,
            payload.get("consultation_fee"),
            payload.get("photo_url"),
            is_verified_exp,
            str(payload.get("availability_notes") or "").strip(),
            json.dumps({"created_by": actor, "created_at": now, "source_url": payload.get("profile_url") or ""}),
        ),
    )
    new_id = int(cur.lastrowid)
    conn.execute(
        """
        INSERT INTO lawyer_verification_history
            (lawyer_id, previous_status, new_status, changed_by, reason, source_url)
        VALUES (?, NULL, ?, ?, ?, ?)
        """,
        (new_id, status, actor, str(payload.get("verification_reason") or "Administrator entry"), str(payload.get("profile_url") or "")),
    )
    conn.commit()
    conn.close()
    return get_lawyer_by_id(new_id, include_unverified=True)  # type: ignore[return-value]


def admin_update_lawyer(lawyer_id: int, updates: dict[str, Any], actor: str = "admin") -> dict[str, Any] | None:
    conn = get_db()
    row = conn.execute("SELECT * FROM lawyers WHERE id = ?", (lawyer_id,)).fetchone()
    if not row:
        conn.close()
        return None

    now = datetime.now(timezone.utc).isoformat()
    fields: dict[str, Any] = {"last_updated": now}
    simple_cols = (
        "name", "designation", "city", "state", "law_firm", "qualifications",
        "public_contact", "profile_url", "data_source", "profile",
        "consultation_fee", "photo_url", "availability_notes",
    )
    for col in simple_cols:
        if col in updates and updates[col] is not None:
            fields[col] = str(updates[col]).strip()

    if "practice_areas" in updates and updates["practice_areas"] is not None:
        areas = _split_csv_field(updates["practice_areas"])
        fields["practice_areas"] = ", ".join(areas)
        if areas:
            fields["specialization"] = areas[0]

    if "languages" in updates and updates["languages"] is not None:
        fields["languages"] = ", ".join(_split_csv_field(updates["languages"]))

    if "consultation_modes" in updates and updates["consultation_modes"] is not None:
        fields["consultation_modes"] = ", ".join(_split_csv_field(updates["consultation_modes"]))

    if "experience_years" in updates and updates["experience_years"] is not None:
        fields["experience_years"] = int(updates["experience_years"])

    if "is_verified_experience" in updates and updates["is_verified_experience"] is not None:
        fields["is_verified_experience"] = 1 if updates["is_verified_experience"] else 0

    new_city = fields.get("city", row["city"])
    new_state = fields.get("state", row["state"])
    if new_city or new_state:
        fields["location"] = ", ".join(p for p in (new_city, new_state) if p)

    set_sql = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE lawyers SET {set_sql} WHERE id = ?", (*fields.values(), lawyer_id))
    conn.commit()
    conn.close()
    return get_lawyer_by_id(lawyer_id, include_unverified=True)


def admin_update_verification(
    lawyer_id: int,
    new_status: str,
    reason: str = "",
    source_url: str | None = None,
    verify_experience: bool | None = None,
    actor: str = "admin",
) -> dict[str, Any] | None:
    if new_status not in VERIFICATION_STATUSES:
        raise ValueError(f"Invalid verification status. Allowed: {', '.join(VERIFICATION_STATUSES)}")

    conn = get_db()
    row = conn.execute("SELECT * FROM lawyers WHERE id = ?", (lawyer_id,)).fetchone()
    if not row:
        conn.close()
        return None

    now = datetime.now(timezone.utc).isoformat()
    prev_status = row["verification_status"]
    effective_url = source_url.strip() if source_url is not None else (row["profile_url"] or "")
    exp_flag = int(row["is_verified_experience"] or 0)
    if verify_experience is not None:
        exp_flag = 1 if (verify_experience and int(row["experience_years"] or 0) > 0) else 0
    elif new_status != "Verified":
        exp_flag = 0

    conn.execute(
        """
        UPDATE lawyers SET
            verification_status = ?,
            verification_date = ?,
            verified_by = ?,
            profile_url = ?,
            is_verified_experience = ?,
            last_updated = ?
        WHERE id = ?
        """,
        (
            new_status,
            now if new_status == "Verified" else row["verification_date"],
            actor if new_status == "Verified" else row["verified_by"],
            effective_url,
            exp_flag,
            now,
            lawyer_id,
        ),
    )
    conn.execute(
        """
        INSERT INTO lawyer_verification_history
            (lawyer_id, previous_status, new_status, changed_by, reason, source_url)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (lawyer_id, prev_status, new_status, actor, reason.strip(), effective_url),
    )
    conn.commit()
    conn.close()
    return get_lawyer_by_id(lawyer_id, include_unverified=True)


def admin_add_availability_slot(lawyer_id: int, slot: dict[str, Any]) -> dict[str, Any] | None:
    conn = get_db()
    exists = conn.execute("SELECT id FROM lawyers WHERE id = ?", (lawyer_id,)).fetchone()
    if not exists:
        conn.close()
        return None

    cur = conn.execute(
        """
        INSERT INTO lawyer_availability
            (lawyer_id, day_of_week, start_time, end_time, timezone, consultation_mode, is_active, notes)
        VALUES (?, ?, ?, ?, ?, ?, 1, ?)
        """,
        (
            lawyer_id,
            str(slot["day_of_week"]).strip(),
            str(slot["start_time"]).strip(),
            str(slot["end_time"]).strip(),
            str(slot.get("timezone") or "IST").strip(),
            str(slot.get("consultation_mode") or "Video").strip(),
            str(slot.get("notes") or "").strip(),
        ),
    )
    slot_id = int(cur.lastrowid)
    conn.commit()
    row = conn.execute("SELECT * FROM lawyer_availability WHERE id = ?", (slot_id,)).fetchone()
    conn.close()
    return dict_from_row(row)


def list_registered_sources() -> list[dict[str, Any]]:
    conn = get_db()
    rows = conn.execute("SELECT * FROM lawyer_sources ORDER BY id DESC").fetchall()
    conn.close()
    return [dict_from_row(r) for r in rows]
