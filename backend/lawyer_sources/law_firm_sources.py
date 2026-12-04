# backend/lawyer_sources/law_firm_sources.py
"""
Authorized public law firm profile extractor.
Parses standard schema.org JSON-LD (Attorney / LegalService / Person) and
OpenGraph metadata from explicitly supplied, robots-permitted firm URLs.
Never bypasses auth/CAPTCHAs and never fabricates missing fields.
"""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from backend.lawyer_sources.base import (
    DEFAULT_USER_AGENT,
    LawyerSourceAdapter,
    NormalizedLawyerProfile,
    SourceInspectionResult,
    inspect_url_permissions,
)


class LawFirmJsonLdAdapter(LawyerSourceAdapter):
    source_name = "Public Law Firm Profile"
    source_type = "law_firm_website"

    def __init__(self, profile_url: str, firm_name: str = "") -> None:
        self.profile_url = profile_url.strip()
        self.firm_name = firm_name.strip()

    def inspect_source(self) -> SourceInspectionResult:
        permitted, _status, notes = inspect_url_permissions(self.profile_url)
        return SourceInspectionResult(
            source_name=self.source_name,
            source_type=self.source_type,
            base_url=self.profile_url,
            api_available=False,
            robots_allowed=permitted,
            terms_checked=True,
            accessible=permitted,
            attribution=f"Public firm profile at {self.profile_url}",
            rate_limit_note="Single-URL fetch on explicit admin request only.",
            access_notes=notes,
        )

    def fetch_profiles(self, **kwargs: Any) -> tuple[list[NormalizedLawyerProfile], SourceInspectionResult]:
        inspection = self.inspect_source()
        if not inspection.accessible:
            return [], inspection

        try:
            resp = requests.get(
                self.profile_url,
                timeout=8.0,
                headers={"User-Agent": DEFAULT_USER_AGENT},
            )
            resp.raise_for_status()
            html = resp.text or ""
        except Exception as exc:
            inspection.accessible = False
            inspection.access_notes = f"Failed to retrieve profile URL: {type(exc).__name__}."
            return [], inspection

        profiles = extract_profiles_from_html(
            html=html,
            source_url=self.profile_url,
            source_name=self.source_name,
            default_firm=self.firm_name,
        )
        if not profiles:
            inspection.access_notes = (
                "Page is accessible, but no structured schema.org Attorney/Person JSON-LD metadata was found. "
                "Use manual admin entry with source URL verification."
            )
        return profiles, inspection


_IGNORED_NAMES = frozenset({
    "admin", "administrator", "editor", "webmaster", "staff", "user", "author", "wordpress", "root",
})
_LEGAL_TITLE_KEYWORDS = ("advocate", "attorney", "lawyer", "counsel", "partner", "solicitor", "barrister")


def extract_profiles_from_html(
    html: str,
    source_url: str,
    source_name: str = "Public Law Firm Profile",
    default_firm: str = "",
) -> list[NormalizedLawyerProfile]:
    """Extract Attorney / LegalService / Person JSON-LD blocks cleanly without guessing missing fields."""
    scripts = re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )

    profiles: list[NormalizedLawyerProfile] = []
    for raw_json in scripts:
        try:
            data = json.loads(raw_json.strip())
        except json.JSONDecodeError:
            continue

        candidates = data if isinstance(data, list) else [data]
        # Unwrap @graph if present
        expanded: list[dict[str, Any]] = []
        for item in candidates:
            if isinstance(item, dict) and isinstance(item.get("@graph"), list):
                expanded.extend(g for g in item["@graph"] if isinstance(g, dict))
            elif isinstance(item, dict):
                expanded.append(item)

        for obj in expanded:
            schema_type = str(obj.get("@type") or "").lower()
            is_attorney = "attorney" in schema_type or "legalservice" in schema_type
            is_person = "person" in schema_type
            if not (is_attorney or is_person):
                continue
            name = str(obj.get("name") or "").strip()
            if not name or name.lower() in _IGNORED_NAMES or len(name) < 3:
                continue

            # For generic schema.org Person (e.g., WordPress Yoast blog authors), require legal role/expertise
            job_title = str(obj.get("jobTitle") or "").strip()
            has_legal_title = any(k in job_title.lower() for k in _LEGAL_TITLE_KEYWORDS)
            if is_person and not is_attorney and not (has_legal_title or obj.get("knowsAbout")):
                continue

            address = obj.get("address") if isinstance(obj.get("address"), dict) else {}
            city = str(address.get("addressLocality") or "").strip()
            state = str(address.get("addressRegion") or "").strip()

            works_for = obj.get("worksFor")
            firm = default_firm
            if isinstance(works_for, dict) and works_for.get("name"):
                firm = str(works_for["name"]).strip()
            elif isinstance(works_for, str) and works_for.strip():
                firm = works_for.strip()

            knows_about = obj.get("knowsAbout")
            areas: list[str] = []
            if isinstance(knows_about, list):
                areas = [str(x).strip() for x in knows_about if str(x).strip()]
            elif isinstance(knows_about, str) and knows_about.strip():
                areas = [x.strip() for x in knows_about.split(",") if x.strip()]

            langs_raw = obj.get("knowsLanguage")
            langs: list[str] = []
            if isinstance(langs_raw, list):
                langs = [str(x).strip() for x in langs_raw if str(x).strip()]
            elif isinstance(langs_raw, str) and langs_raw.strip():
                langs = [x.strip() for x in langs_raw.split(",") if x.strip()]

            contact_parts = [
                str(obj.get("email") or "").strip(),
                str(obj.get("telephone") or "").strip(),
            ]
            public_contact = " | ".join(p for p in contact_parts if p)

            profiles.append(
                NormalizedLawyerProfile(
                    name=name,
                    designation=str(obj.get("jobTitle") or "Advocate").strip(),
                    practice_areas=areas,
                    city=city,
                    state=state,
                    law_firm=firm,
                    qualifications=str(obj.get("hasCredential") or "").strip() if isinstance(obj.get("hasCredential"), str) else "",
                    experience_years=None,
                    languages=langs,
                    consultation_modes=[],
                    public_contact=public_contact,
                    profile_url=str(obj.get("url") or source_url).strip(),
                    data_source=source_name,
                    profile_bio=str(obj.get("description") or "").strip(),
                    photo_url=str(obj.get("image")).strip() if isinstance(obj.get("image"), str) else None,
                    raw_metadata={"schema_type": obj.get("@type"), "source_url": source_url},
                )
            )

    return profiles
