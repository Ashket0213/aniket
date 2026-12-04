# tests/test_document_analysis.py
"""
Comprehensive tests for AI-Powered Legal Document Intelligence:
PDF/DOCX/TXT extraction, selective OCR + OpenCV preprocessing, validation,
grounded summarization, clause grounding guard, hybrid risk detection,
document-scoped chat, version comparison, and PDF report export.
"""

from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace

import pymupdf as fitz
import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import backend.database as db_mod
import backend.document_analysis as doc_ai_mod
import backend.main as main_mod
from backend.document_ocr import (
    DocumentExtractionError,
    DocumentValidationError,
    extract_document_content,
)
from backend.security import AI_RATE_LIMITER


def _make_digital_pdf(pages: list[str], encrypt_password: str | None = None) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    if encrypt_password:
        buf = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        buf = doc.tobytes()
    doc.close()
    return buf


def _make_scanned_image_pdf(label: str = "Scanned Legal Clause") -> bytes:
    img = Image.new("RGB", (800, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), label, fill="black")
    img_buf = BytesIO()
    img.save(img_buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(20, 20, 560, 240), stream=img_buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_mixed_pdf() -> bytes:
    img = Image.new("RGB", (800, 300), color="white")
    img_buf = BytesIO()
    img.save(img_buf, format="PNG")

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 72),
        "MASTER SERVICES AGREEMENT\nThis agreement is entered into on 10 March 2026 between Alpha Tech Pvt Ltd and Beta Corp.\n"
        "1. Payment Terms: Client shall pay INR 100,000 within 15 days of invoice.",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_image(fitz.Rect(20, 20, 560, 240), stream=img_buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def doc_client(tmp_path, monkeypatch):
    test_db = tmp_path / "test_docs.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db()
    AI_RATE_LIMITER.reset()
    monkeypatch.setenv("AI_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return TestClient(main_mod.app)


def test_pdf_docx_txt_extraction_and_page_references():
    pdf_bytes = _make_digital_pdf(
        [
            "Page 1: Service Agreement between Alpha Ltd and Beta LLP dated 01 January 2026.",
            "Page 2: Governing Law shall be the laws of India with courts at Mumbai.",
        ]
    )
    pdf_doc = extract_document_content(pdf_bytes, "contract.pdf")
    assert pdf_doc.file_type == "pdf"
    assert pdf_doc.page_count == 2
    assert pdf_doc.ocr_used is False
    assert pdf_doc.pages[0].page_number == 1
    assert pdf_doc.pages[1].page_number == 2

    docx_bytes = _make_docx_bytes(
        [
            "NON-DISCLOSURE AGREEMENT",
            "1. Confidentiality: Receiving Party shall keep all proprietary data confidential.",
        ],
        table_rows=[["Fee", "INR 25,000"]],
    )
    docx_doc = extract_document_content(docx_bytes, "nda.docx")
    assert docx_doc.file_type == "docx"
    assert "Confidentiality" in docx_doc.full_text
    assert "INR 25,000" in docx_doc.full_text

    txt_bytes = b"LEASE AGREEMENT\n\nClause 1: Rent is INR 20,000 per month.\fClause 2: Notice period is 30 days."
    txt_doc = extract_document_content(txt_bytes, "lease.txt")
    assert txt_doc.file_type == "txt"
    assert txt_doc.page_count == 2
    assert "Rent is INR 20,000" in txt_doc.pages[0].text
    assert "Notice period is 30 days" in txt_doc.pages[1].text


def test_ocr_scanned_and_mixed_pdf(monkeypatch):
    import pytesseract

    monkeypatch.setattr(
        pytesseract,
        "image_to_string",
        lambda img, lang="eng": "2. Liability: Vendor accepts unlimited liability for all damages.",
    )

    scanned_pdf = _make_scanned_image_pdf()
    scanned_doc = extract_document_content(scanned_pdf, "scanned.pdf")
    assert scanned_doc.ocr_used is True
    assert scanned_doc.ocr_pages == [1]
    assert "unlimited liability" in scanned_doc.pages[0].text

    mixed_pdf = _make_mixed_pdf()
    mixed_doc = extract_document_content(mixed_pdf, "mixed.pdf")
    assert mixed_doc.page_count == 2
    assert mixed_doc.ocr_used is True
    assert mixed_doc.ocr_pages == [2]
    assert mixed_doc.pages[0].extraction_method == "pymupdf"
    assert mixed_doc.pages[1].extraction_method == "ocr"


def test_invalid_corrupted_encrypted_and_oversized_uploads(monkeypatch):
    # Empty file
    with pytest.raises(DocumentValidationError, match="Empty file"):
        extract_document_content(b"", "empty.pdf")

    # Spoofed extension (.txt content uploaded as .pdf)
    with pytest.raises(DocumentValidationError, match="header does not match"):
        extract_document_content(b"plain text disguised as pdf", "fake.pdf")

    # PDF magic bytes uploaded as .txt
    pdf_bytes = _make_digital_pdf(["Hello"])
    with pytest.raises(DocumentValidationError, match="does not match"):
        extract_document_content(pdf_bytes, "fake.txt")

    # Corrupted PDF & DOCX
    with pytest.raises(DocumentValidationError, match="Corrupted"):
        extract_document_content(b"%PDF-1.4\nbroken_binary_content", "broken.pdf")
    with pytest.raises(DocumentValidationError, match="Corrupted"):
        extract_document_content(b"PK\x03\x04not_a_zip", "broken.docx")

    # Password-protected PDF
    locked_pdf = _make_digital_pdf(["Secret contract"], encrypt_password="secret")
    with pytest.raises(DocumentValidationError, match="Password-protected"):
        extract_document_content(locked_pdf, "locked.pdf")

    # Page limit enforcement
    monkeypatch.setenv("MAX_DOCUMENT_PAGES", "2")
    three_page_pdf = _make_digital_pdf(["Page 1 text", "Page 2 text", "Page 3 text"])
    with pytest.raises(DocumentValidationError, match="exceeding the limit"):
        extract_document_content(three_page_pdf, "too_long.pdf")

    # Size limit enforcement
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    with pytest.raises(DocumentValidationError, match="maximum allowed size"):
        extract_document_content(b"A" * (1024 * 1024 + 50), "huge.txt")

    # Scanned PDF when Tesseract is absent must raise DocumentExtractionError, not silent empty text
    monkeypatch.setenv("MAX_DOCUMENT_PAGES", "60")
    import pytesseract

    def _boom(*args, **kwargs):
        raise RuntimeError("tesseract not installed")

    monkeypatch.setattr(pytesseract, "image_to_string", _boom)
    with pytest.raises(DocumentExtractionError):
        extract_document_content(_make_scanned_image_pdf(), "unreadable_scan.pdf")


def test_clause_grounding_guard_and_risk_detection(monkeypatch):
    class _MockCompletions:
        def create(self, **kwargs):
            user_msg = kwargs["messages"][-1]["content"]
            if '"clauses"' in user_msg:
                payload = {
                    "clauses": [
                        {
                            "title": "Liability Cap",
                            "category": "Liability",
                            "original_text": "Vendor agrees to unlimited liability for all consequential damages.",
                            "explanation": "Places uncapped liability on the vendor.",
                            "importance": "High",
                            "page_number": 1,
                            "confidence": 0.94,
                        },
                        {
                            "title": "Hallucinated Clause",
                            "category": "Non-compete and non-solicitation",
                            "original_text": "This text absolutely does not exist anywhere in the contract.",
                            "explanation": "Should be rejected by grounding guard.",
                            "importance": "High",
                            "page_number": 1,
                            "confidence": 0.99,
                        },
                    ]
                }
            elif '"risks"' in user_msg:
                payload = {"risks": []}
            else:
                payload = {
                    "document_title": "Vendor Service Agreement",
                    "document_type": "Service Agreement",
                    "parties_involved": ["Acme India Pvt Ltd", "Vendor LLP"],
                    "purpose_of_agreement": "Provision of software consulting services.",
                    "important_dates": ["15 January 2026"],
                    "financial_terms": "INR 50,000 within 30 days",
                    "main_obligations": ["Deliver consulting services"],
                    "rights_of_each_party": ["Client receives deliverables"],
                    "important_conditions": ["Not specified in document."],
                    "termination_conditions": "Company may terminate immediately without notice.",
                    "dispute_resolution": "Not specified in document.",
                    "governing_law_and_jurisdiction": "Not specified in document.",
                    "executive_summary": "A service agreement between Acme India Pvt Ltd and Vendor LLP.",
                }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions()))
    monkeypatch.setattr(doc_ai_mod, "get_llm_client", lambda: (mock_client, "mock-model", "gemini"))

    text = (
        b"SERVICE AGREEMENT\n\n"
        b"Entered on 15 January 2026 between Acme India Pvt Ltd and Vendor LLP.\n\n"
        b"1. Payment Terms: Client shall pay INR 50,000 within 30 days.\n\n"
        b"2. Liability: Vendor agrees to unlimited liability for all consequential damages.\n\n"
        b"3. Termination: Company may terminate this agreement without notice."
    )
    res = doc_ai_mod.run_full_document_analysis(text, "vendor_agreement.txt")

    clause_titles = [c["title"] for c in res["clauses"]]
    assert "Liability Cap" in clause_titles
    assert "Hallucinated Clause" not in clause_titles

    risk_titles = [r["title"] for r in res["risks"]]
    assert any("Unlimited" in t for t in risk_titles)
    assert any("One-Sided Termination" in t for t in risk_titles)
    # Missing confidentiality is framed as informational, never a legal violation
    conf_gap = next(r for r in res["risks"] if "Confidentiality" in r["title"])
    assert "not a legal violation" in conf_gap["professional_review_note"].lower()


def test_document_api_workflow_chat_compare_and_pdf_report(doc_client):
    contract_v1 = _make_digital_pdf(
        [
            "CONSULTING AGREEMENT\n"
            "Between Alpha Corp and Beta Advisory on 10 February 2026.\n"
            "1. Payment Terms: Client shall pay INR 100,000 monthly.\n"
            "2. Confidentiality: Both parties shall keep proprietary data confidential for 3 years.\n"
            "3. Termination: Either party may terminate with 30 days written notice.",
            "4. Governing Law: Governed by the laws of India, exclusive jurisdiction of Delhi courts.",
        ]
    )
    contract_v2 = _make_digital_pdf(
        [
            "CONSULTING AGREEMENT (REVISED)\n"
            "Between Alpha Corp and Beta Advisory on 20 February 2026.\n"
            "1. Payment Terms: Client shall pay INR 150,000 monthly.\n"
            "3. Termination: Alpha Corp may terminate immediately without notice.\n"
            "4. Liability: Beta Advisory agrees to unlimited liability for all consequential damages.",
            "5. Governing Law: Governed by the laws of India, exclusive jurisdiction of Mumbai courts.",
        ]
    )

    # Upload and analyze
    up_res = doc_client.post(
        "/documents/analyze",
        files={"file": ("consulting_v1.pdf", contract_v1, "application/pdf")},
    )
    assert up_res.status_code == 200
    body = up_res.json()
    doc_id = body["document_id"]
    assert body["page_count"] == 2
    assert len(body["clauses"]) >= 2

    # Retrieve stored analysis
    get_res = doc_client.get(f"/documents/{doc_id}/analysis")
    assert get_res.status_code == 200
    assert get_res.json()["filename"] == "consulting_v1.pdf"

    # Grounded Document Chat (supported question)
    chat_ok = doc_client.post(
        f"/documents/{doc_id}/chat",
        json={"question": "What are the payment terms and notice period for termination?"},
    )
    assert chat_ok.status_code == 200
    chat_data = chat_ok.json()
    assert chat_data["found_in_document"] is True
    assert len(chat_data["citations"]) >= 1
    assert chat_data["citations"][0]["page_number"] in (1, 2)

    # Unsupported Document Chat question
    chat_missing = doc_client.post(
        f"/documents/{doc_id}/chat",
        json={"question": "What is the cryptocurrency mining electricity tariff in Iceland?"},
    )
    assert chat_missing.status_code == 200
    assert chat_missing.json()["found_in_document"] is False

    # Chat history persisted
    hist_res = doc_client.get(f"/documents/{doc_id}/chat")
    assert hist_res.status_code == 200
    assert len(hist_res.json()["messages"]) == 4

    # Compare two document versions
    cmp_res = doc_client.post(
        "/documents/compare",
        files={
            "original_file": ("v1.pdf", contract_v1, "application/pdf"),
            "revised_file": ("v2.pdf", contract_v2, "application/pdf"),
        },
    )
    assert cmp_res.status_code == 200
    cmp_data = cmp_res.json()
    assert len(cmp_data["modified_clauses"]) + len(cmp_data["added_clauses"]) + len(cmp_data["removed_clauses"]) >= 1
    assert any("100,000" in x or "150,000" in x for x in cmp_data["changed_financial_terms"])
    assert any("Confidentiality" in x for x in cmp_data["removed_protections"])
    assert any("Unlimited" in x for x in cmp_data["newly_introduced_risks"])

    # Export PDF report and verify actual sections via PyMuPDF
    rep_res = doc_client.get(f"/documents/{doc_id}/report")
    assert rep_res.status_code == 200
    assert rep_res.headers["content-type"].startswith("application/pdf")
    assert rep_res.content.startswith(b"%PDF-")
    rep_pdf = fitz.open(stream=rep_res.content, filetype="pdf")
    rep_text = "\n".join(rep_pdf[i].get_text("text") for i in range(len(rep_pdf)))
    rep_pdf.close()
    assert "Potential Missing or Ambiguous Clauses" in rep_text
    assert "Recommendations for Legal Review" in rep_text
    assert "Confidentiality Provisions" in rep_text

    # MIME mismatch rejection
    bad_mime = doc_client.post(
        "/documents/analyze",
        files={"file": ("valid.txt", b"Valid plain text agreement.", "image/png")},
    )
    assert bad_mime.status_code == 400

    # DOCX upload endpoint test
    docx_bytes = _make_docx_bytes(
        [
            "SERVICE AGREEMENT",
            "1. Payment Terms: Client shall pay INR 40,000 within a reasonable time.",
        ]
    )
    docx_res = doc_client.post(
        "/documents/analyze",
        files={
            "file": (
                "service.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_res.status_code == 200
    docx_body = docx_res.json()
    assert docx_body["clauses"][0]["legal_significance"]
    assert docx_body["clauses"][0]["suggested_questions"]
    assert any("Ambiguous" in r["title"] for r in docx_body["risks"])
    assert docx_body["structured_summary"]["missing_or_ambiguous_provisions"]

    # Delete session
    del_res = doc_client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert doc_client.get(f"/documents/{doc_id}/analysis").status_code == 404
