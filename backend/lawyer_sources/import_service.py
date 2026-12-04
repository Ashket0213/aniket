# backend/lawyer_sources/import_service.py
"""
Lawyer import, normalization, deduplication, conflict detection, and source
provenance service. Every imported record starts as 'Pending Verification'
until an administrator explicitly verifies it.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from io import StringIO
from typing import Any

from backend.database import get_db
from backend.lawyer_sources.base import (
    LawyerSourceAdapter,
    NormalizedLawyerProfile,
    SourceInspectionResult,
)


def _norm_name(name: str) -> str:
    cleaned = name.lower().strip()
    for prefix in ("advocate ", "adv. ", "adv "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return " ".join(cleaned.split())


def upsert_source_record(inspection: SourceInspectionResult) -> None:
    """Persist or update source inspection metadata in lawyer_sources."""
    conn = get_db()
    conn.execute(
        """
        INSERT INTO lawyer_sources
            (source_name, source_type, base_url, api_available, terms_checked,
             robots_allowed, attribution, access_notes, last_inspected_at, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_name) DO UPDATE SET
            source_type = excluded.source_type,
            base_url = excluded.base_url,
            api_available = excluded.api_available,
            terms_checked = excluded.terms_checked,
            robots_allowed = excluded.robots_allowed,
            attribution = excluded.attribution,
            access_notes = excluded.access_notes,
            last_inspected_at = excluded.last_inspected_at,
            status = excluded.status
        """,
        (
            inspection.source_name,
            inspection.source_type,
            inspection.base_url,
            1 if inspection.api_available else 0,
            1 if inspection.terms_checked else 0,
            1 if inspection.robots_allowed else 0,
            inspection.attribution,
            inspection.access_notes,
            inspection.inspected_at,
            "accessible" if inspection.accessible else "restricted_or_manual",
        ),
    )
    conn.commit()
    conn.close()


def _detect_conflicts(existing: dict[str, Any], incoming: NormalizedLawyerProfile) -> list[str]:
    conflicts: list[str] = []
    if incoming.law_firm and existing.get("law_firm") and incoming.law_firm.lower() != str(existing["law_firm"]).lower():
        conflicts.append(f"Law firm mismatch: '{existing['law_firm']}' vs '{incoming.law_firm}'")
    if incoming.city and existing.get("city") and incoming.city.lower() != str(existing["city"]).lower():
        conflicts.append(f"City mismatch: '{existing['city']}' vs '{incoming.city}'")
    if (
        incoming.experience_years is not None
        and existing.get("experience_years")
        and int(existing["experience_years"]) != int(incoming.experience_years)
    ):
        conflicts.append(
            f"Experience mismatch: {existing['experience_years']} vs {incoming.experience_years} years"
        )
    return conflicts


def import_profiles(
    profiles: list[NormalizedLawyerProfile],
    imported_by: str = "admin",
) -> dict[str, Any]:
    """
    Normalize, deduplicate, and insert/update profiles into SQLite.
    All newly imported or conflicted profiles are strictly placed in 'Pending Verification'
    or 'Needs Reverification' so unverified profiles never leak into recommendations.
    """
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()

    existing_rows = [dict(r) for r in conn.execute("SELECT * FROM lawyers").fetchall()]
    by_url = {
        str(r.get("profile_url") or "").strip().lower(): r
        for r in existing_rows
        if str(r.get("profile_url") or "").strip()
    }
    by_name_city = {
        (_norm_name(str(r["name"])), str(r.get("city") or "").strip().lower()): r
        for r in existing_rows
    }

    inserted = 0
    updated = 0
    flagged_conflicts = 0
    skipped = 0
    imported_ids: list[int] = []

    for prof in profiles:
        name = prof.name.strip()
        if not name:
            skipped += 1
            continue

        url_key = prof.profile_url.strip().lower()
        name_city_key = (_norm_name(name), prof.city.strip().lower())
        match = by_url.get(url_key) if url_key else None
        if not match:
            match = by_name_city.get(name_city_key)

        areas_str = ", ".join(prof.practice_areas) if prof.practice_areas else "General Practice"
        primary_spec = prof.practice_areas[0] if prof.practice_areas else "General Practice"
        langs_str = ", ".join(prof.languages)
        modes_str = ", ".join(prof.consultation_modes)
        loc_display = prof.location_display()
        exp_val = prof.experience_years if prof.experience_years is not None else 0
        is_verified_exp = 0  # Only set to 1 after admin verification

        provenance = {
            "data_source": prof.data_source or "manual_import",
            "profile_url": prof.profile_url,
            "imported_at": now,
            "imported_by": imported_by,
            "raw_metadata": prof.raw_metadata,
        }

        if match:
            conflicts = _detect_conflicts(match, prof)
            new_status = match.get("verification_status") or "Pending Verification"
            if conflicts:
                flagged_conflicts += 1
                if new_status == "Verified":
                    new_status = "Needs Reverification"

            conn.execute(
                """
                UPDATE lawyers SET
                    designation = COALESCE(NULLIF(?, ''), designation),
                    practice_areas = COALESCE(NULLIF(?, ''), practice_areas),
                    city = COALESCE(NULLIF(?, ''), city),
                    state = COALESCE(NULLIF(?, ''), state),
                    law_firm = COALESCE(NULLIF(?, ''), law_firm),
                    qualifications = COALESCE(NULLIF(?, ''), qualifications),
                    languages = COALESCE(NULLIF(?, ''), languages),
                    consultation_modes = COALESCE(NULLIF(?, ''), consultation_modes),
                    public_contact = COALESCE(NULLIF(?, ''), public_contact),
                    profile_url = COALESCE(NULLIF(?, ''), profile_url),
                    data_source = ?,
                    verification_status = ?,
                    last_updated = ?,
                    source_provenance_json = ?,
                    conflict_flags_json = ?
                WHERE id = ?
                """,
                (
                    prof.designation,
                    areas_str,
                    prof.city,
                    prof.state,
                    prof.law_firm,
                    prof.qualifications,
                    langs_str,
                    modes_str,
                    prof.public_contact,
                    prof.profile_url,
                    prof.data_source or match.get("data_source") or "imported",
                    new_status,
                    now,
                    json.dumps(provenance),
                    json.dumps(conflicts),
                    match["id"],
                ),
            )
            if conflicts:
                conn.execute(
                    """
                    INSERT INTO lawyer_verification_history
                        (lawyer_id, previous_status, new_status, changed_by, reason, source_url)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        match["id"],
                        match.get("verification_status"),
                        new_status,
                        imported_by,
                        "; ".join(conflicts),
                        prof.profile_url,
                    ),
                )
            updated += 1
            imported_ids.append(int(match["id"]))
        else:
            cur = conn.execute(
                """
                INSERT INTO lawyers (
                    name, specialization, location, languages, experience_years,
                    profile, contact, availability, designation, practice_areas,
                    city, state, law_firm, qualifications, consultation_modes,
                    public_contact, profile_url, data_source, verification_status,
                    last_updated, consultation_fee, photo_url, is_verified_experience,
                    availability_notes, source_provenance_json, conflict_flags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending Verification', ?, ?, ?, ?, ?, ?, '[]')
                """,
                (
                    name,
                    primary_spec,
                    loc_display,
                    langs_str,
                    exp_val,
                    prof.profile_bio,
                    prof.public_contact,
                    "Not maintained",
                    prof.designation,
                    areas_str,
                    prof.city,
                    prof.state,
                    prof.law_firm,
                    prof.qualifications,
                    modes_str,
                    prof.public_contact,
                    prof.profile_url,
                    prof.data_source or "imported",
                    now,
                    prof.consultation_fee,
                    prof.photo_url,
                    is_verified_exp,
                    "",
                    json.dumps(provenance),
                ),
            )
            new_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO lawyer_verification_history
                    (lawyer_id, previous_status, new_status, changed_by, reason, source_url)
                VALUES (?, NULL, 'Pending Verification', ?, 'Imported profile awaiting administrator verification', ?)
                """,
                (new_id, imported_by, prof.profile_url),
            )
            inserted += 1
            imported_ids.append(new_id)

    conn.commit()
    conn.close()
    return {
        "inserted": inserted,
        "updated": updated,
        "flagged_conflicts": flagged_conflicts,
        "skipped": skipped,
        "lawyer_ids": imported_ids,
        "verification_status_assigned": "Pending Verification",
    }


def import_lawyers_from_csv(
    csv_text: str,
    source_name: str = "Administrator CSV Import",
    imported_by: str = "admin",
) -> dict[str, Any]:
    """Parse, validate, and import lawyer profiles from a CSV payload."""
    reader = csv.DictReader(StringIO(csv_text.strip()))
    headers = {f.strip().lower() for f in (reader.fieldnames or []) if f}
    if not headers or "name" not in headers:
        raise ValueError("CSV must contain a 'name' header column.")
    if "practice_areas" not in headers and "specialization" not in headers:
        raise ValueError("CSV must contain a 'practice_areas' or 'specialization' header column.")

    profiles: list[NormalizedLawyerProfile] = []
    row_errors: list[dict[str, Any]] = []

    for row_num, raw_row in enumerate(reader, start=2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw_row.items() if k is not None}
        name = row.get("name", "")
        if len(name) < 3:
            row_errors.append({"row": row_num, "name": name, "error": "Missing or invalid 'name' (min 3 characters)."})
            continue

        raw_areas = row.get("practice_areas") or row.get("specialization") or ""
        areas = [p.strip() for p in raw_areas.split(";") if p.strip()] or [p.strip() for p in raw_areas.split(",") if p.strip()]
        if not areas:
            row_errors.append({"row": row_num, "name": name, "error": "At least one practice_area / specialization is required."})
            continue

        exp_raw = row.get("experience_years", "")
        exp_int: int | None = None
        if exp_raw:
            if not exp_raw.isdigit() or not (0 <= int(exp_raw) <= 80):
                row_errors.append({"row": row_num, "name": name, "error": f"Invalid experience_years '{exp_raw}' (expected 0-80)."})
                continue
            exp_int = int(exp_raw)

        profile_url = row.get("profile_url", "")
        if profile_url and not profile_url.lower().startswith(("http://", "https://")):
            row_errors.append({"row": row_num, "name": name, "error": "profile_url must start with http:// or https://."})
            continue

        profiles.append(
            NormalizedLawyerProfile(
                name=name,
                designation=row.get("designation") or "Advocate",
                practice_areas=areas,
                city=row.get("city", ""),
                state=row.get("state", ""),
                law_firm=row.get("law_firm", ""),
                qualifications=row.get("qualifications", ""),
                experience_years=exp_int,
                languages=[l.strip() for l in row.get("languages", "").split(",") if l.strip()],
                consultation_modes=[m.strip() for m in row.get("consultation_modes", "").split(",") if m.strip()],
                public_contact=row.get("public_contact", row.get("contact", "")),
                profile_url=profile_url,
                data_source=row.get("data_source") or source_name,
                profile_bio=row.get("profile", row.get("bio", "")),
                consultation_fee=row.get("consultation_fee") or None,
                raw_metadata={"import_format": "csv", "csv_row": row_num},
            )
        )

    if not profiles:
        detail = row_errors[0]["error"] if row_errors else "No valid lawyer rows found in CSV."
        raise ValueError(f"CSV validation failed: {detail}")

    summary = import_profiles(profiles, imported_by=imported_by)
    summary["errors"] = row_errors
    summary["rejected_rows"] = len(row_errors)
    return summary


def import_from_adapter(adapter: LawyerSourceAdapter, imported_by: str = "admin") -> dict[str, Any]:
    """Inspect an adapter, record provenance in lawyer_sources, and import any permitted profiles."""
    profiles, inspection = adapter.fetch_profiles()
    upsert_source_record(inspection)
    summary = import_profiles(profiles, imported_by=imported_by) if profiles else {
        "inserted": 0,
        "updated": 0,
        "flagged_conflicts": 0,
        "skipped": 0,
        "lawyer_ids": [],
    }
    return {
        "inspection": inspection.to_dict(),
        "import_summary": summary,
    }
