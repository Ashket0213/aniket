# backend/lawyer_sources/base.py
"""
Base contracts, normalization schemas, and robots/policy inspection helpers
for authorized external lawyer data sources.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

DEFAULT_USER_AGENT = "LawBot-Directory-Inspector/2.0 (respectful; +https://localhost)"


@dataclass
class SourceInspectionResult:
    source_name: str
    source_type: str
    base_url: str
    api_available: bool
    robots_allowed: bool
    terms_checked: bool
    accessible: bool
    attribution: str
    rate_limit_note: str
    access_notes: str
    inspected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "source_type": self.source_type,
            "base_url": self.base_url,
            "api_available": self.api_available,
            "robots_allowed": self.robots_allowed,
            "terms_checked": self.terms_checked,
            "accessible": self.accessible,
            "attribution": self.attribution,
            "rate_limit_note": self.rate_limit_note,
            "access_notes": self.access_notes,
            "inspected_at": self.inspected_at,
        }


@dataclass
class NormalizedLawyerProfile:
    """Normalized lawyer record prior to deduplication and admin verification."""

    name: str
    designation: str = "Advocate"
    practice_areas: list[str] = field(default_factory=list)
    city: str = ""
    state: str = ""
    law_firm: str = ""
    qualifications: str = ""
    experience_years: int | None = None
    languages: list[str] = field(default_factory=list)
    consultation_modes: list[str] = field(default_factory=list)
    public_contact: str = ""
    profile_url: str = ""
    data_source: str = ""
    profile_bio: str = ""
    consultation_fee: str | None = None
    photo_url: str | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def location_display(self) -> str:
        parts = [p for p in (self.city.strip(), self.state.strip()) if p]
        return ", ".join(parts) if parts else "Not specified"


def inspect_url_permissions(url: str, timeout: float = 5.0) -> tuple[bool, int | None, str]:
    """
    Validate URL scheme, check robots.txt, and perform a lightweight HEAD/GET check
    for CAPTCHAs/auth walls without bypassing any access restrictions.
    Returns (permitted, status_code, notes).
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, None, "Invalid URL; only http/https public URLs are allowed."

    # Never probe private/link-local metadata addresses
    host_low = parsed.hostname.lower() if parsed.hostname else ""
    if host_low in {"169.254.169.254", "metadata.google.internal"}:
        return False, None, "Blocked metadata host."

    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    robots_note = "robots.txt permitted"
    try:
        resp = requests.get(
            robots_url,
            timeout=timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        if resp.status_code == 200 and resp.text:
            rp.parse(resp.text.splitlines())
            if not rp.can_fetch(DEFAULT_USER_AGENT, url) and not rp.can_fetch("*", url):
                return False, resp.status_code, f"Disallowed by {robots_url}."
        elif resp.status_code in (401, 403):
            return False, resp.status_code, f"Access restricted on robots.txt (HTTP {resp.status_code})."
    except requests.RequestException as exc:
        return False, None, f"Source unreachable during permission check: {type(exc).__name__}."

    try:
        probe = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        if probe.status_code in (401, 403, 429):
            return False, probe.status_code, f"Access denied or rate-limited (HTTP {probe.status_code})."
        body_low = (probe.text or "")[:8000].lower()
        captcha_markers = ("captcha", "g-recaptcha", "hcaptcha", "cf-turnstile", "verify you are human")
        if any(m in body_low for m in captcha_markers):
            return False, probe.status_code, "Anti-bot / CAPTCHA gate detected; automated collection stopped."
        if probe.status_code >= 400:
            return False, probe.status_code, f"HTTP {probe.status_code} returned by source."
        return True, probe.status_code, f"Accessible ({robots_note}, HTTP {probe.status_code})."
    except requests.RequestException as exc:
        return False, None, f"Network request failed: {type(exc).__name__}."


class LawyerSourceAdapter(ABC):
    """Contract implemented by every external lawyer data source adapter."""

    source_name: str
    source_type: str

    @abstractmethod
    def inspect_source(self) -> SourceInspectionResult:
        """Inspect API availability, robots.txt, terms, and access restrictions."""

    @abstractmethod
    def fetch_profiles(self, **kwargs: Any) -> tuple[list[NormalizedLawyerProfile], SourceInspectionResult]:
        """Fetch and normalize publicly permitted profiles without fabricating missing fields."""
