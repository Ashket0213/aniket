# backend/cross_reference.py
"""
IPC (1860) <-> BNS (2023) cross-reference mapping engine for LawBot 2.0.
Supports one-to-one, one-to-many, many-to-one, substantially modified,
and no-direct-equivalent mappings with BNS Section 358 historical savings context.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.bns_sections import get_bns_section
from backend.legal_sections import get_section_info

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAPPING_PATH = DATA_DIR / "ipc_bns_mapping.json"

_MAPPINGS: list[dict[str, Any]] | None = None
_BY_IPC: dict[str, dict[str, Any]] | None = None
_BY_BNS: dict[str, list[dict[str, Any]]] | None = None


def normalize_ipc_section_number(raw: str) -> str:
    """Normalize 'IPC_420', 'IP_326', 'IPC Section 420', '420' -> '420'."""
    s = str(raw).strip().upper()
    s = re.sub(r"^(?:IPC|IP|INDIAN\s+PENAL\s+CODE)[\s_:-]*", "", s)
    s = re.sub(r"^(?:SEC\.?|SECTION)[\s_:-]*", "", s)
    return s.strip()


def normalize_bns_base_number(raw: str) -> str:
    """Normalize 'BNS_318(4)', 'BNS 318', '318(4)' -> '318'."""
    s = str(raw).strip().upper()
    s = re.sub(r"^(?:BNS|BHARATIYA\s+NYAYA\s+SANHITA)[\s_:-]*", "", s)
    s = re.sub(r"^(?:SEC\.?|SECTION)[\s_:-]*", "", s)
    m = re.match(r"^(\d+[A-Z]?)", s.strip())
    return m.group(1) if m else s.strip()


def load_cross_references(force_reload: bool = False) -> list[dict[str, Any]]:
    """Load and index IPC-BNS cross-reference mappings."""
    global _MAPPINGS, _BY_IPC, _BY_BNS

    if _MAPPINGS is not None and not force_reload:
        return _MAPPINGS

    if not MAPPING_PATH.exists():
        raise FileNotFoundError(f"IPC-BNS mapping file not found: {MAPPING_PATH}")

    raw_list = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    by_ipc: dict[str, dict[str, Any]] = {}
    by_bns: dict[str, list[dict[str, Any]]] = {}

    for entry in raw_list:
        ipc_num = normalize_ipc_section_number(entry["ipc_section"])
        entry["ipc_section"] = ipc_num
        by_ipc[ipc_num] = entry

        bns_bases = set(entry.get("bns_base_sections") or [])
        for bns_ref in entry.get("bns_sections") or []:
            bns_bases.add(normalize_bns_base_number(bns_ref))
        entry["bns_base_sections"] = sorted(bns_bases, key=lambda x: (int(re.match(r"\d+", x).group(0)), x))

        for base in entry["bns_base_sections"]:
            by_bns.setdefault(base, []).append(entry)

    _MAPPINGS = raw_list
    _BY_IPC = by_ipc
    _BY_BNS = by_bns
    return _MAPPINGS


def _enrich_mapping(entry: dict[str, Any]) -> dict[str, Any]:
    """Attach live IPC and BNS statutory details and BNS Section 358 savings context."""
    enriched = dict(entry)
    ipc_num = entry["ipc_section"]
    ipc_info = get_section_info(f"IPC_{ipc_num}")
    if ipc_info:
        enriched["ipc_details"] = {
            "act": ipc_info["act"],
            "section_number": ipc_info["section"],
            "title": ipc_info.get("title"),
            "legal_text": ipc_info.get("legal_text"),
        }

    bns_details = []
    for bns_base in entry.get("bns_base_sections", []):
        bns_sec = get_bns_section(bns_base)
        if bns_sec:
            bns_details.append({
                "act": bns_sec["act_name"],
                "act_year": bns_sec["act_year"],
                "section_number": bns_sec["section_number"],
                "section_title": bns_sec["section_title"],
                "chapter_number": bns_sec["chapter_number"],
                "chapter_title": bns_sec["chapter_title"],
                "punishment": bns_sec["punishment"],
                "source_url": bns_sec["source_url"],
                "effective_date": bns_sec["effective_date"],
            })
    enriched["bns_details"] = bns_details

    related_details = []
    for rel_base in entry.get("related_bns_sections", []):
        rel_sec = get_bns_section(rel_base)
        if rel_sec:
            related_details.append({
                "section_number": rel_sec["section_number"],
                "section_title": rel_sec["section_title"],
                "source_url": rel_sec["source_url"],
            })
    enriched["related_bns_details"] = related_details

    bns_358 = get_bns_section("358")
    enriched["repeal_and_savings"] = {
        "bns_section": "358",
        "title": bns_358["section_title"] if bns_358 else "Repeal and savings",
        "summary": (
            "BNS Section 358 repeals the Indian Penal Code, 1860 while preserving "
            "previous operation, accrued rights/liabilities, penalties, and ongoing or "
            "future proceedings for offences committed under the IPC prior to 1 July 2024."
        ),
    }
    return enriched


def get_cross_reference_by_ipc(ipc_section: str) -> dict[str, Any] | None:
    """Look up verified BNS correspondence for a given IPC section."""
    load_cross_references()
    assert _BY_IPC is not None
    ipc_num = normalize_ipc_section_number(ipc_section)
    entry = _BY_IPC.get(ipc_num)
    return _enrich_mapping(entry) if entry else None


def get_cross_references_by_bns(bns_section: str) -> list[dict[str, Any]]:
    """Look up all IPC sections that map to a given BNS section."""
    load_cross_references()
    assert _BY_BNS is not None
    bns_base = normalize_bns_base_number(bns_section)
    entries = _BY_BNS.get(bns_base, [])
    return [_enrich_mapping(e) for e in entries]


def get_all_cross_references() -> list[dict[str, Any]]:
    """Return all IPC-BNS mappings."""
    return list(load_cross_references())
