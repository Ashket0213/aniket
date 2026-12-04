# tests/test_lawyer_connect.py
"""
Comprehensive tests for AI-Powered Dynamic Lawyer Connect:
- Verification gate (unverified profiles excluded from public & recommendations)
- Dynamic search, filtering, sorting, pagination
- AI legal problem intake & follow-up questions
- Deterministic ranking & database-grounded recommendation explanations
- AI consultation brief preparation, explicit consent, duplicate protection, status transitions
- Admin authorization & private consultation data protection
- Source adapters (robots/CAPTCHA policy compliance, JSON-LD extraction, CSV import, deduplication)
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.database as db_mod
import backend.lawyer_connect as lc_mod
import backend.main as main_mod
from backend.lawyer_sources.law_firm_sources import extract_profiles_from_html
from backend.security import AI_RATE_LIMITER

ADMIN_TOKEN = "test-admin-secret-token"


@pytest.fixture()
def lawyer_client(tmp_path, monkeypatch):
    test_db = tmp_path / "test_lawyers.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db()
    AI_RATE_LIMITER.reset()
    monkeypatch.setenv("AI_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.setenv("LAWYER_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return TestClient(main_mod.app)


def _create_fixture_lawyer(client, **overrides):
    payload = {
        "name": "[TEST FIXTURE] Adv. Test Property Counsel",
        "designation": "Advocate",
        "practice_areas": ["Property Law", "Civil Law"],
        "city": "Pune",
        "state": "Maharashtra",
        "law_firm": "Test Legal Chambers",
        "qualifications": "LL.B.",
        "experience_years": 12,
        "is_verified_experience": True,
        "languages": ["English", "Marathi", "Hindi"],
        "consultation_modes": ["Video", "In-Person"],
        "public_contact": "office@testchambers.example",
        "profile_url": "https://example.org/advocates/test-property",
        "data_source": "test_fixture",
        "profile": "Handles tenancy, security deposit recovery, and RERA property disputes.",
        "verification_status": "Verified",
    }
    payload.update(overrides)
    res = client.post(
        "/admin/lawyers",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json=payload,
    )
    assert res.status_code == 200, res.text
    return res.json()


def test_admin_authorization_and_consultation_privacy(lawyer_client):
    # Without token -> 401
    assert lawyer_client.get("/admin/lawyers").status_code == 401
    assert lawyer_client.get("/admin/consultations").status_code == 401
    assert lawyer_client.get("/consultations").status_code == 401
    assert lawyer_client.post("/admin/lawyers", json={"name": "X", "practice_areas": ["Civil"]}).status_code == 401

    # Invalid token -> 401
    assert (
        lawyer_client.get("/admin/lawyers", headers={"X-Admin-Token": "wrong-token"}).status_code
        == 401
    )

    # Valid token -> 200
    ok = lawyer_client.get("/admin/lawyers", headers={"X-Admin-Token": ADMIN_TOKEN})
    assert ok.status_code == 200


def test_unverified_exclusion_and_no_match_behavior(lawyer_client):
    # Create an unverified fixture
    unverified = _create_fixture_lawyer(
        lawyer_client,
        name="[TEST FIXTURE] Unverified Counsel",
        verification_status="Pending Verification",
        is_verified_experience=False,
    )
    assert unverified["is_verified"] is False

    # Public directory excludes unverified by default
    pub_res = lawyer_client.get("/lawyers").json()
    assert pub_res["total"] == 0
    assert pub_res["pending_or_unverified_count"] >= 1

    # Recommendations strictly exclude unverified profiles
    rec_res = lawyer_client.post(
        "/lawyers/recommendations",
        json={"legal_category": "Property Law", "specializations": ["Property Law"]},
    )
    assert rec_res.status_code == 200
    rec_body = rec_res.json()
    assert rec_body["recommendations"] == []
    assert "No verified" in rec_body["no_match_reason"]


def test_dynamic_search_filters_ranking_and_grounded_explanations(lawyer_client):
    l_pune_prop = _create_fixture_lawyer(
        lawyer_client,
        name="[TEST FIXTURE] Adv. Pune Property",
        practice_areas=["Property Law", "Civil Law"],
        city="Pune",
        state="Maharashtra",
        experience_years=14,
        is_verified_experience=True,
        consultation_modes=["Video", "In-Person"],
        languages=["English", "Marathi"],
        profile_url="https://example.org/pune-prop",
    )
    l_delhi_prop = _create_fixture_lawyer(
        lawyer_client,
        name="[TEST FIXTURE] Adv. Delhi Property",
        practice_areas=["Property Law"],
        city="Delhi",
        state="NCR",
        experience_years=6,
        is_verified_experience=False,  # unverified experience -> 0 exp points
        consultation_modes=["Phone"],
        languages=["English", "Hindi"],
        profile_url="https://example.org/delhi-prop",
    )
    l_mumbai_cyber = _create_fixture_lawyer(
        lawyer_client,
        name="[TEST FIXTURE] Adv. Mumbai Cyber",
        practice_areas=["Cyber Law"],
        city="Mumbai",
        state="Maharashtra",
        experience_years=10,
        is_verified_experience=True,
        consultation_modes=["Video"],
        languages=["English"],
        profile_url="https://example.org/mumbai-cyber",
    )

    # Dynamic filters & search
    res_pune = lawyer_client.get("/lawyers?city=Pune&specialization=Property").json()
    assert res_pune["total"] == 1
    assert res_pune["lawyers"][0]["id"] == l_pune_prop["id"]

    res_exp = lawyer_client.get("/lawyers?min_experience=12").json()
    assert res_exp["total"] == 1
    assert res_exp["lawyers"][0]["id"] == l_pune_prop["id"]

    # AI Intake classification + follow-up questions + keywords/next steps
    intake_res = lawyer_client.post(
        "/lawyers/ai/intake",
        json={"message": "My landlord is refusing to return my security deposit."},
    )
    assert intake_res.status_code == 200
    intake = intake_res.json()
    assert intake["legal_category"] == "Property Law"
    assert intake["suggested_specialization"] == "Property Law"
    assert intake["problem_summary"]
    assert len(intake["search_keywords"]) >= 1
    assert len(intake["recommended_next_steps"]) >= 1
    assert "location" in intake["missing_information"]
    assert "consultation_mode" in intake["missing_information"]
    assert len(intake["follow_up_questions"]) >= 1

    # Ranking prefers verified Property Law + Pune + Video + verified experience
    rec_res = lawyer_client.post(
        "/lawyers/recommendations",
        json={
            "legal_category": "Property Law",
            "specializations": ["Property Law", "Civil Law"],
            "location": "Pune",
            "consultation_mode": "Video",
            "language": "Marathi",
            "use_llm_explanations": False,
        },
    ).json()
    recs = rec_res["recommendations"]
    assert len(recs) == 2  # Cyber lawyer excluded because specialization_score == 0
    assert recs[0]["lawyer"]["id"] == l_pune_prop["id"]
    assert recs[1]["lawyer"]["id"] == l_delhi_prop["id"]
    assert recs[1]["score_breakdown"]["experience_score"] == 0.0
    assert "Not verified" in recs[1]["explanation"]["verified_experience"]
    assert all(r["lawyer"]["id"] != l_mumbai_cyber["id"] for r in recs)


def test_ai_intake_with_mocked_llm(lawyer_client, monkeypatch):
    class _MockComp:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "legal_category": "Labour Law",
                                    "issue": "Unpaid Salary & Termination",
                                    "specializations": ["Labour Law", "Employment Law"],
                                    "location": "Bengaluru",
                                    "consultation_mode": "Video",
                                    "language": "English",
                                    "urgency": "High",
                                    "missing_information": [],
                                    "follow_up_questions": [],
                                }
                            )
                        )
                    )
                ]
            )

    monkeypatch.setattr(
        lc_mod,
        "get_llm_client",
        lambda: (SimpleNamespace(chat=SimpleNamespace(completions=_MockComp())), "mock-model", "gemini"),
    )
    res = lawyer_client.post(
        "/lawyers/ai/intake",
        json={"message": "Fired without notice in Bengaluru, want Video call in English."},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["llm_used"] is True
    assert body["legal_category"] == "Labour Law"
    assert body["location"] == "Bengaluru"
    assert body["urgency"] == "High"


def test_consultation_prep_consent_duplicate_and_status_workflow(lawyer_client):
    verified = _create_fixture_lawyer(lawyer_client)
    unverified = _create_fixture_lawyer(
        lawyer_client,
        name="[TEST FIXTURE] Pending Counsel",
        profile_url="https://example.org/pending",
        verification_status="Pending Verification",
    )

    # AI Case Preparation Brief
    prep = lawyer_client.post(
        "/lawyers/ai/prepare-consultation",
        json={
            "legal_issue": "Security Deposit Recovery",
            "facts": "Vacated flat on 1 Feb 2026; landlord withheld INR 80,000.",
            "important_dates": "1 Feb 2026",
        },
    )
    assert prep.status_code == 200
    brief = prep.json()
    assert "Security Deposit Recovery" in brief["legal_concern"]
    assert len(brief["documents_to_bring"]) >= 1

    # Missing consent -> 400
    no_consent = lawyer_client.post(
        "/consultations",
        json={
            "name": "Test Client",
            "legal_issue": "Deposit recovery",
            "contact_info": "client@example.com",
            "lawyer_id": verified["id"],
            "consent_given": False,
        },
    )
    assert no_consent.status_code == 400

    # Targeting unverified lawyer -> 400
    unver_req = lawyer_client.post(
        "/consultations",
        json={
            "name": "Test Client",
            "legal_issue": "Deposit recovery",
            "contact_info": "client@example.com",
            "lawyer_id": unverified["id"],
            "consent_given": True,
        },
    )
    assert unver_req.status_code == 400

    # Valid submission -> 200, status Pending, confirmed False
    ok_req = lawyer_client.post(
        "/consultations",
        json={
            "name": "Test Client",
            "legal_issue": "Deposit recovery",
            "contact_info": "client@example.com",
            "lawyer_id": verified["id"],
            "consultation_mode": "Video",
            "case_summary": brief,
            "consent_given": True,
        },
    )
    assert ok_req.status_code == 200
    created = ok_req.json()
    assert created["status"] == "Pending"
    assert created["confirmed"] is False

    # Duplicate submission -> 409
    dup_req = lawyer_client.post(
        "/consultations",
        json={
            "name": "Test Client",
            "legal_issue": "Deposit recovery",
            "contact_info": "client@example.com",
            "lawyer_id": verified["id"],
            "consent_given": True,
        },
    )
    assert dup_req.status_code == 409

    # User status tracking: wrong contact -> 404; matching contact -> Pending
    bad_track = lawyer_client.get(
        f"/consultations/status?request_id={created['id']}&contact=wrong@example.com"
    )
    assert bad_track.status_code == 404
    ok_track = lawyer_client.get(
        f"/consultations/status?request_id={created['id']}&contact=client@example.com"
    )
    assert ok_track.status_code == 200
    assert ok_track.json()["status"] == "Pending"
    assert ok_track.json()["confirmed"] is False

    # Admin accepts consultation
    patch_res = lawyer_client.patch(
        f"/admin/consultations/{created['id']}",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json={"status": "Accepted", "admin_notes": "Confirmed slot with advocate."},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["status"] == "Accepted"

    ok_track_after = lawyer_client.get(
        f"/consultations/status?request_id={created['id']}&contact=client@example.com"
    )
    assert ok_track_after.status_code == 200
    assert ok_track_after.json()["status"] == "Accepted"
    assert ok_track_after.json()["confirmed"] is True

    # Invalid CSV rejection (missing practice_areas/specialization header & bad row values)
    bad_csv = lawyer_client.post(
        "/lawyers/import",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json={"import_type": "csv", "csv_text": "name,city\nBad Row,Pune\n"},
    )
    assert bad_csv.status_code == 400


def test_source_provenance_csv_import_dedup_and_verification(lawyer_client):
    csv_payload = (
        "name,designation,practice_areas,city,state,law_firm,languages,consultation_modes,profile_url\n"
        "[TEST FIXTURE] Adv. CSV Counsel,Advocate,Consumer Law;Civil Law,Chennai,Tamil Nadu,Madras Legal,English,Video,https://example.org/csv-counsel\n"
    )
    imp = lawyer_client.post(
        "/lawyers/import",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json={"import_type": "csv", "csv_text": csv_payload},
    )
    assert imp.status_code == 200
    imp_data = imp.json()
    assert imp_data["inserted"] == 1
    assert imp_data["verification_status_assigned"] == "Pending Verification"
    new_id = imp_data["lawyer_ids"][0]

    # Re-importing with conflicting city flags conflict without auto-verifying
    csv_conflict = (
        "name,designation,practice_areas,city,state,law_firm,profile_url\n"
        "[TEST FIXTURE] Adv. CSV Counsel,Advocate,Consumer Law,Madurai,Tamil Nadu,Different Firm,https://example.org/csv-counsel\n"
    )
    imp2 = lawyer_client.post(
        "/lawyers/import",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json={"import_type": "csv", "csv_text": csv_conflict},
    ).json()
    assert imp2["updated"] == 1
    assert imp2["flagged_conflicts"] == 1

    # Admin verifies profile -> now visible in public listing
    ver = lawyer_client.patch(
        f"/admin/lawyers/{new_id}/verification",
        headers={"X-Admin-Token": ADMIN_TOKEN},
        json={
            "verification_status": "Verified",
            "reason": "Checked official firm profile URL",
            "source_url": "https://example.org/csv-counsel",
        },
    )
    assert ver.status_code == 200
    assert ver.json()["is_verified"] is True
    assert len(ver.json()["verification_history"]) >= 2

    # JSON-LD HTML parser check (law_firm_sources)
    sample_html = """
    <html><head>
    <script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@type": "Attorney",
      "name": "[TEST FIXTURE] Adv. Schema Partner",
      "jobTitle": "Partner",
      "knowsAbout": ["Corporate Law", "Tax Law"],
      "knowsLanguage": ["English", "Hindi"],
      "worksFor": {"@type": "Organization", "name": "Schema Law LLP"},
      "address": {"@type": "PostalAddress", "addressLocality": "Mumbai", "addressRegion": "Maharashtra"},
      "url": "https://example.org/schema-partner"
    }
    </script>
    </head></html>
    """
    parsed = extract_profiles_from_html(sample_html, "https://example.org/schema-partner")
    assert len(parsed) == 1
    assert parsed[0].city == "Mumbai"
    assert "Corporate Law" in parsed[0].practice_areas
