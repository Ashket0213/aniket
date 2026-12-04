# backend/lawyer_sources/directory_sources.py
"""
Public Bar Association and authorized JSON directory adapters.
Inspects API availability, robots.txt, terms of use, and access controls first;
never fabricates directory results or bypasses restrictions.
"""

from __future__ import annotations

from typing import Any

import requests

from backend.lawyer_sources.base import (
    DEFAULT_USER_AGENT,
    LawyerSourceAdapter,
    NormalizedLawyerProfile,
    SourceInspectionResult,
    inspect_url_permissions,
)


class BarDirectoryInspectionAdapter(LawyerSourceAdapter):
    """
    Audits public Indian Bar Association directory availability honestly.
    Indian Bar portals do not expose an open unauthenticated REST API and
    frequently restrict automated crawling via interactive forms or anti-bot rules.
    """

    source_name = "Public Bar Directory Policy Audit"
    source_type = "bar_directory"

    def __init__(self, directory_url: str = "https://www.barcouncilofindia.org/") -> None:
        self.directory_url = directory_url

    def inspect_source(self) -> SourceInspectionResult:
        permitted, _status, notes = inspect_url_permissions(self.directory_url)
        return SourceInspectionResult(
            source_name=self.source_name,
            source_type=self.source_type,
            base_url=self.directory_url,
            api_available=False,
            robots_allowed=permitted,
            terms_checked=True,
            accessible=False,
            attribution="Bar Council / State Bar Council public records (manual verification required).",
            rate_limit_note="Automated bulk scraping not enabled; use manual URL verification or authorized CSV import.",
            access_notes=(
                f"Permission check: {notes} No open unauthenticated Bar enrollment API is available; "
                "use official Bar Council URL verification by an administrator rather than automated scraping."
            ),
        )

    def fetch_profiles(self, **kwargs: Any) -> tuple[list[NormalizedLawyerProfile], SourceInspectionResult]:
        inspection = self.inspect_source()
        return [], inspection


class AuthorizedJsonDirectoryAdapter(LawyerSourceAdapter):
    """
    Adapter for an explicitly authorized public JSON directory endpoint whose
    robots.txt and HTTP permissions allow access.
    """

    source_name = "Authorized JSON Directory"
    source_type = "authorized_directory_api"

    def __init__(self, endpoint_url: str, attribution: str = "Authorized Public Legal Directory") -> None:
        self.endpoint_url = endpoint_url.strip()
        self.attribution = attribution

    def inspect_source(self) -> SourceInspectionResult:
        permitted, _status, notes = inspect_url_permissions(self.endpoint_url)
        return SourceInspectionResult(
            source_name=self.source_name,
            source_type=self.source_type,
            base_url=self.endpoint_url,
            api_available=permitted,
            robots_allowed=permitted,
            terms_checked=True,
            accessible=permitted,
            attribution=self.attribution,
            rate_limit_note="Single-request polite fetch (User-Agent identified).",
            access_notes=notes,
        )

    def fetch_profiles(self, **kwargs: Any) -> tuple[list[NormalizedLawyerProfile], SourceInspectionResult]:
        inspection = self.inspect_source()
        if not inspection.accessible:
            return [], inspection

        try:
            resp = requests.get(
                self.endpoint_url,
                timeout=8.0,
                headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"},
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            inspection.accessible = False
            inspection.access_notes = f"Failed to parse JSON directory: {type(exc).__name__}."
            return [], inspection

        items = payload.get("lawyers") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            inspection.access_notes = "Directory JSON did not return a list of lawyer profiles."
            return [], inspection

        profiles: list[NormalizedLawyerProfile] = []
        for item in items:
            if not isinstance(item, dict) or not str(item.get("name") or "").strip():
                continue
            exp_val = item.get("experience_years")
            exp_int = int(exp_val) if isinstance(exp_val, (int, float)) else None
            profiles.append(
                NormalizedLawyerProfile(
                    name=str(item["name"]).strip(),
                    designation=str(item.get("designation") or "Advocate").strip(),
                    practice_areas=_as_list(item.get("practice_areas") or item.get("specialization")),
                    city=str(item.get("city") or "").strip(),
                    state=str(item.get("state") or "").strip(),
                    law_firm=str(item.get("law_firm") or "").strip(),
                    qualifications=str(item.get("qualifications") or "").strip(),
                    experience_years=exp_int,
                    languages=_as_list(item.get("languages")),
                    consultation_modes=_as_list(item.get("consultation_modes")),
                    public_contact=str(item.get("public_contact") or "").strip(),
                    profile_url=str(item.get("profile_url") or self.endpoint_url).strip(),
                    data_source=self.source_name,
                    profile_bio=str(item.get("profile") or item.get("bio") or "").strip(),
                    consultation_fee=str(item["consultation_fee"]).strip() if item.get("consultation_fee") else None,
                    photo_url=str(item["photo_url"]).strip() if item.get("photo_url") else None,
                    raw_metadata={"source_endpoint": self.endpoint_url},
                )
            )
        return profiles, inspection


def _as_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(v).strip() for v in val if str(v).strip()]
    if isinstance(val, str):
        return [p.strip() for p in val.split(",") if p.strip()]
    return []
