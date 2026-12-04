# tests/test_datasets_and_mapping.py
"""Tests for Phase 2.3 BNS 2023 statutory database, IPC preservation, and Phase 2.4 cross-references."""

from pathlib import Path
import pandas as pd

from backend.bns_sections import get_all_bns_sections, get_bns_section, get_bns_summary_stats
from backend.cross_reference import (
    get_all_cross_references,
    get_cross_reference_by_ipc,
    get_cross_references_by_bns,
)
from backend.legal_sections import IPC_SECTIONS, get_section_info


def test_bns_dataset_completeness():
    sections = get_all_bns_sections()
    assert len(sections) == 358
    nums = {s["section_number"] for s in sections}
    for i in range(1, 359):
        assert str(i) in nums

    stats = get_bns_summary_stats()
    assert stats["total_sections"] == 358
    assert stats["total_chapters"] == 20

    s318 = get_bns_section("BNS_318")
    assert s318 is not None
    assert s318["section_title"] == "Cheating"
    assert s318["act_year"] == 2023
    assert "indiacode.nic.in" in s318["source_url"]

    s358 = get_bns_section("358")
    assert s358 is not None
    assert "Indian Penal Code is hereby repealed" in s358["full_statutory_text"]


def test_ipc_dataset_preserved():
    assert len(IPC_SECTIONS) >= 46
    info_420 = get_section_info("IPC_420")
    assert info_420 is not None
    assert info_420["act"] == "Indian Penal Code"
    assert "delivers" in info_420["legal_text"].lower() or "deliver" in info_420["legal_text"].lower()

    csv_path = Path(__file__).resolve().parent.parent / "data" / "sections_clean.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path, dtype=str)
    assert len(df) > 23000


def test_ipc_bns_cross_references_all_relationship_types():
    mappings = get_all_cross_references()
    rel_types = {m["relationship_type"] for m in mappings}
    assert "one_to_one" in rel_types
    assert "one_to_many" in rel_types
    assert "many_to_one" in rel_types
    assert "substantially_modified" in rel_types
    assert "no_direct_equivalent" in rel_types

    # IPC 420 -> BNS 318(4)
    m420 = get_cross_reference_by_ipc("IPC_420")
    assert m420 is not None
    assert "318(4)" in m420["bns_sections"]
    assert m420["verification_status"] == "verified"
    assert m420["repeal_and_savings"]["bns_section"] == "358"

    # IPC 498A -> BNS 85 & 86 (one-to-many)
    m498 = get_cross_reference_by_ipc("498A")
    assert m498 is not None
    assert m498["relationship_type"] == "one_to_many"
    assert set(m498["bns_sections"]) == {"85", "86"}

    # IPC 124A -> no direct equivalent, related BNS 152
    m124 = get_cross_reference_by_ipc("124A")
    assert m124 is not None
    assert m124["relationship_type"] == "no_direct_equivalent"
    assert m124["bns_sections"] == []
    assert "152" in m124["related_bns_sections"]

    # Reverse lookup BNS 118 -> IPC 324 & 326 (many-to-one)
    rev118 = get_cross_references_by_bns("BNS_118")
    mapped_ipcs = {item["ipc_section"] for item in rev118}
    assert {"324", "326"}.issubset(mapped_ipcs)
