# backend/bns_sections.py
"""
Bharatiya Nyaya Sanhita (BNS), 2023 statutory database loader and lookup helpers.
Loads all 358 enacted sections parsed from the official Gazette of India
(Act No. 45 of 2023) stored in data/bns_2023.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BNS_JSON_PATH = DATA_DIR / "bns_2023.json"

_BNS_LIST: list[dict[str, Any]] | None = None
_BNS_BY_NUM: dict[str, dict[str, Any]] | None = None
_BNS_BY_CODE: dict[str, dict[str, Any]] | None = None


def _normalize_bns_number(raw: str) -> str:
    """Normalize 'BNS_318', 'BNS 318', 'Section 318', '318(1)' -> '318'."""
    s = str(raw).strip().upper()
    s = re.sub(r"^(?:BNS|BHARATIYA\s+NYAYA\s+SANHITA)[\s_:-]*", "", s)
    s = re.sub(r"^(?:SEC\.?|SECTION)[\s_:-]*", "", s)
    s = s.strip()
    # Keep alphanumeric section suffixes if any, strip parenthesized sub-sections e.g. 103(2) -> 103
    m = re.match(r"^(\d+[A-Z]?)", s)
    return m.group(1) if m else s


def load_bns_sections(force_reload: bool = False) -> list[dict[str, Any]]:
    """Load and cache all BNS 2023 provisions from data/bns_2023.json."""
    global _BNS_LIST, _BNS_BY_NUM, _BNS_BY_CODE

    if _BNS_LIST is not None and not force_reload:
        return _BNS_LIST

    if not BNS_JSON_PATH.exists():
        raise FileNotFoundError(f"BNS 2023 dataset not found at {BNS_JSON_PATH}")

    raw_items = json.loads(BNS_JSON_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Invalid BNS dataset format in {BNS_JSON_PATH}")

    by_num: dict[str, dict[str, Any]] = {}
    by_code: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        sec_num = str(item["section_number"]).strip()
        sec_code = str(item.get("section_code") or f"BNS_{sec_num}").strip()
        item["section_number"] = sec_num
        item["section_code"] = sec_code
        by_num[sec_num] = item
        by_code[sec_code.upper()] = item

    _BNS_LIST = raw_items
    _BNS_BY_NUM = by_num
    _BNS_BY_CODE = by_code
    return _BNS_LIST


def get_bns_section(section_ref: str) -> dict[str, Any] | None:
    """Look up a BNS 2023 section by section number ('318') or code ('BNS_318')."""
    load_bns_sections()
    assert _BNS_BY_NUM is not None and _BNS_BY_CODE is not None

    raw = str(section_ref).strip()
    if not raw:
        return None

    upper = raw.upper().replace(" ", "_")
    if upper in _BNS_BY_CODE:
        return _BNS_BY_CODE[upper]

    num = _normalize_bns_number(raw)
    return _BNS_BY_NUM.get(num)


def get_all_bns_sections() -> list[dict[str, Any]]:
    """Return all 358 BNS 2023 section records."""
    return list(load_bns_sections())


def get_bns_summary_stats() -> dict[str, Any]:
    """Return summary metadata about the loaded BNS 2023 statutory database."""
    sections = load_bns_sections()
    chapters = {s["chapter_number"] for s in sections}
    return {
        "act_name": "Bharatiya Nyaya Sanhita",
        "act_year": 2023,
        "total_sections": len(sections),
        "total_chapters": len(chapters),
        "effective_date": sections[0].get("effective_date") if sections else None,
        "source_url": sections[0].get("source_url") if sections else None,
        "gazette_reference": sections[0].get("gazette_reference") if sections else None,
    }
