# backend/document_ocr.py
"""
Document validation, safe temporary file handling, multi-format text extraction
(PDF via PyMuPDF, DOCX via python-docx, TXT), and selective OpenCV + Pillow +
Tesseract OCR for scanned PDF pages.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

from backend.document_schemas import ExtractedDocument, PageSegment
from backend.security import sanitize_filename


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails security or format validation."""


class DocumentExtractionError(RuntimeError):
    """Raised when text extraction or OCR fails completely."""


def get_max_upload_bytes() -> int:
    try:
        mb = float(os.getenv("MAX_UPLOAD_SIZE_MB", "15"))
    except (TypeError, ValueError):
        mb = 15.0
    return max(1, int(mb * 1024 * 1024))


def get_max_document_pages() -> int:
    try:
        return max(1, int(os.getenv("MAX_DOCUMENT_PAGES", "60")))
    except (TypeError, ValueError):
        return 60


def get_ocr_min_chars() -> int:
    try:
        return max(5, int(os.getenv("DOCUMENT_OCR_MIN_CHARS_PER_PAGE", "40")))
    except (TypeError, ValueError):
        return 40


def _detect_actual_file_type(file_bytes: bytes, filename: str) -> str:
    """
    Determine the actual file type by inspecting magic bytes and internal structure
    rather than trusting client-supplied extensions or Content-Type headers.
    """
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt"}:
        raise DocumentValidationError(
            "Unsupported file extension. Supported formats are PDF, DOCX, and TXT."
        )

    if file_bytes.startswith(b"%PDF-"):
        if ext != ".pdf":
            raise DocumentValidationError(
                "File content is PDF, which does not match the uploaded extension."
            )
        return "pdf"

    # DOCX is a ZIP archive containing [Content_Types].xml and word/document.xml
    if file_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        try:
            with zipfile.ZipFile(BytesIO(file_bytes)) as zf:
                names = set(zf.namelist())
            if "[Content_Types].xml" in names and "word/document.xml" in names:
                if ext != ".docx":
                    raise DocumentValidationError(
                        "File content is DOCX, which does not match the uploaded extension."
                    )
                return "docx"
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError("Corrupted or invalid DOCX archive.") from exc
        raise DocumentValidationError("ZIP archive is not a valid DOCX document.")

    # Reject obvious binary formats masquerading as .txt
    if ext == ".txt":
        if b"\x00" in file_bytes[:4096]:
            raise DocumentValidationError(
                "Binary content detected; uploaded file is not a valid plain-text document."
            )
        return "txt"

    raise DocumentValidationError(
        f"File header does not match a valid {ext.lstrip('.').upper()} document."
    )


_ALLOWED_MIME_BY_TYPE: dict[str, set[str]] = {
    "pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    "docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
    "txt": {"text/plain", "text/markdown", "application/octet-stream"},
}


def validate_uploaded_file(
    file_bytes: bytes,
    filename: str | None,
    content_type: str | None = None,
) -> tuple[str, str]:
    """
    Validate file name, size, emptiness, declared MIME type, and actual magic-byte type.
    Returns (sanitized_filename, actual_type).
    """
    clean_name = sanitize_filename(filename)
    if not file_bytes or len(file_bytes) == 0:
        raise DocumentValidationError("Empty file uploaded.")

    max_bytes = get_max_upload_bytes()
    if len(file_bytes) > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        raise DocumentValidationError(
            f"File exceeds maximum allowed size of {max_mb} MB."
        )

    actual_type = _detect_actual_file_type(file_bytes, clean_name)

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        if mime and mime not in _ALLOWED_MIME_BY_TYPE[actual_type]:
            raise DocumentValidationError(
                f"Uploaded MIME type '{mime}' does not match detected {actual_type.upper()} document."
            )

    return clean_name, actual_type


def _resolve_tesseract_cmd() -> str | None:
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured and Path(configured).exists():
        return configured
    return shutil.which("tesseract")


def preprocess_image_for_ocr(image_bytes: bytes):
    """
    Preprocess a rendered page image with Pillow + OpenCV for cleaner OCR:
    grayscale conversion, mild denoising, adaptive thresholding, and deskew.
    """
    import cv2
    import numpy as np
    from PIL import Image

    pil_img = Image.open(BytesIO(image_bytes)).convert("RGB")
    arr = np.array(pil_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    denoised = cv2.medianBlur(gray, 3)

    # Adaptive threshold enhances contrast on uneven scans
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    # Mild deskew if text block is slightly tilted
    coords = np.column_stack(np.where(thresh < 200))
    if len(coords) > 200:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if 0.5 < abs(angle) < 12.0:
            h, w = thresh.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            thresh = cv2.warpAffine(
                thresh,
                matrix,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

    return Image.fromarray(thresh)


def run_ocr_on_image_bytes(image_bytes: bytes) -> str:
    """Run OpenCV preprocessing + pytesseract OCR on a single rendered page."""
    import pytesseract

    tesseract_cmd = _resolve_tesseract_cmd()
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    processed_pil = preprocess_image_for_ocr(image_bytes)
    text = pytesseract.image_to_string(processed_pil, lang="eng")
    return (text or "").strip()


def _extract_pdf_from_path(pdf_path: Path) -> ExtractedDocument:
    import pymupdf as fitz

    max_pages = get_max_document_pages()
    min_chars = get_ocr_min_chars()

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise DocumentValidationError("Corrupted or unreadable PDF file.") from exc

    try:
        if doc.is_encrypted or getattr(doc, "needs_pass", False):
            raise DocumentValidationError(
                "Password-protected PDFs are not supported. Please upload an unlocked PDF."
            )

        page_count = len(doc)
        if page_count == 0:
            raise DocumentValidationError("PDF contains zero pages.")
        if page_count > max_pages:
            raise DocumentValidationError(
                f"Document has {page_count} pages, exceeding the limit of {max_pages} pages."
            )

        pages: list[PageSegment] = []
        ocr_pages: list[int] = []
        warnings: list[str] = []
        ocr_failed_pages: list[int] = []

        for idx in range(page_count):
            page_num = idx + 1
            page = doc[idx]
            raw_text = (page.get_text("text") or "").strip()

            if len(raw_text) >= min_chars:
                pages.append(
                    PageSegment(
                        page_number=page_num,
                        text=raw_text,
                        extraction_method="pymupdf",
                        char_count=len(raw_text),
                        ocr_applied=False,
                    )
                )
                continue

            # Insufficient digital text — render and apply selective OCR
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(250 / 72, 250 / 72), alpha=False)
                ocr_text = run_ocr_on_image_bytes(pix.tobytes("png"))
            except Exception as exc:
                ocr_text = ""
                ocr_failed_pages.append(page_num)
                warnings.append(
                    f"Page {page_num} appears scanned and OCR failed ({type(exc).__name__})."
                )

            combined = ocr_text if len(ocr_text) >= len(raw_text) else raw_text
            if ocr_text:
                ocr_pages.append(page_num)
                method = "ocr"
                ocr_applied = True
            else:
                method = "pymupdf"
                ocr_applied = False

            pages.append(
                PageSegment(
                    page_number=page_num,
                    text=combined,
                    extraction_method=method,
                    char_count=len(combined),
                    ocr_applied=ocr_applied,
                )
            )
    finally:
        doc.close()

    non_empty_pages = [p for p in pages if p.text.strip()]
    if not non_empty_pages:
        if ocr_failed_pages:
            raise DocumentExtractionError(
                "No extractable text found in PDF and OCR could not process scanned pages. "
                "Ensure Tesseract OCR is installed on the host."
            )
        raise DocumentExtractionError(
            "No extractable text could be recovered from this PDF (blank or unreadable scan)."
        )

    full_text = "\n\n".join(
        f"--- Page {p.page_number} ---\n{p.text}" for p in pages if p.text.strip()
    )
    return ExtractedDocument(
        filename=pdf_path.name,
        file_type="pdf",
        file_size_bytes=pdf_path.stat().st_size,
        page_count=page_count,
        full_text=full_text,
        pages=pages,
        ocr_used=bool(ocr_pages),
        ocr_pages=ocr_pages,
        warnings=warnings,
    )


def _paginate_blocks(blocks: list[str], max_chars_per_page: int = 2800) -> list[list[str]]:
    """Group paragraphs into logical page segments while respecting explicit page breaks."""
    pages: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        if block == "__PAGE_BREAK__":
            if current:
                pages.append(current)
                current = []
                current_len = 0
            continue
        if current and current_len + len(block) > max_chars_per_page:
            pages.append(current)
            current = [block]
            current_len = len(block)
        else:
            current.append(block)
            current_len += len(block) + 2

    if current:
        pages.append(current)
    return pages


def _extract_docx_from_path(docx_path: Path) -> ExtractedDocument:
    from docx import Document
    from docx.oxml.ns import qn

    max_pages = get_max_document_pages()
    try:
        doc = Document(str(docx_path))
    except Exception as exc:
        raise DocumentValidationError("Corrupted or unreadable DOCX file.") from exc

    blocks: list[str] = []
    # Walk body children in exact document order (paragraphs + tables)
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            # Detect explicit page breaks inside runs
            has_break = any(
                br.get(qn("w:type")) == "page"
                for br in child.findall(".//" + qn("w:br"))
            )
            text = "".join(t.text or "" for t in child.findall(".//" + qn("w:t"))).strip()
            if text:
                blocks.append(text)
            if has_break:
                blocks.append("__PAGE_BREAK__")
        elif tag == "tbl":
            row_lines = []
            for tr in child.findall(".//" + qn("w:tr")):
                cells = []
                for tc in tr.findall(".//" + qn("w:tc")):
                    cell_txt = " ".join(
                        "".join(t.text or "" for t in p.findall(".//" + qn("w:t"))).strip()
                        for p in tc.findall(".//" + qn("w:p"))
                    ).strip()
                    if cell_txt:
                        cells.append(cell_txt)
                if cells:
                    row_lines.append(" | ".join(cells))
            if row_lines:
                blocks.append("\n".join(row_lines))

    grouped = _paginate_blocks(blocks)
    if not grouped:
        raise DocumentExtractionError("DOCX document contains no readable text.")
    if len(grouped) > max_pages:
        raise DocumentValidationError(
            f"DOCX expands to {len(grouped)} logical pages, exceeding the limit of {max_pages}."
        )

    pages = [
        PageSegment(
            page_number=idx + 1,
            text="\n\n".join(pg_blocks),
            extraction_method="docx",
            char_count=len("\n\n".join(pg_blocks)),
            ocr_applied=False,
        )
        for idx, pg_blocks in enumerate(grouped)
    ]
    full_text = "\n\n".join(f"--- Page {p.page_number} ---\n{p.text}" for p in pages)
    return ExtractedDocument(
        filename=docx_path.name,
        file_type="docx",
        file_size_bytes=docx_path.stat().st_size,
        page_count=len(pages),
        full_text=full_text,
        pages=pages,
        ocr_used=False,
        ocr_pages=[],
        warnings=[
            "DOCX format uses estimated page segmentation unless explicit page breaks are present."
        ],
    )


def _extract_txt_from_bytes(file_bytes: bytes, filename: str) -> ExtractedDocument:
    max_pages = get_max_document_pages()
    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None or not text.strip():
        raise DocumentExtractionError("Text file is empty or cannot be decoded.")

    # Respect form-feed page breaks if present, otherwise paginate cleanly
    raw_sections = text.split("\f")
    blocks: list[str] = []
    for s_idx, sec in enumerate(raw_sections):
        for para in re.split(r"\r?\n\s*\r?\n", sec):
            cleaned = para.strip()
            if cleaned:
                blocks.append(cleaned)
        if s_idx < len(raw_sections) - 1:
            blocks.append("__PAGE_BREAK__")

    grouped = _paginate_blocks(blocks, max_chars_per_page=3000)
    if not grouped:
        raise DocumentExtractionError("Text file contains no readable text.")
    if len(grouped) > max_pages:
        raise DocumentValidationError(
            f"Text file spans {len(grouped)} logical pages, exceeding the limit of {max_pages}."
        )

    pages = [
        PageSegment(
            page_number=idx + 1,
            text="\n\n".join(pg_blocks),
            extraction_method="txt",
            char_count=len("\n\n".join(pg_blocks)),
            ocr_applied=False,
        )
        for idx, pg_blocks in enumerate(grouped)
    ]
    full_text = "\n\n".join(f"--- Page {p.page_number} ---\n{p.text}" for p in pages)
    return ExtractedDocument(
        filename=filename,
        file_type="txt",
        file_size_bytes=len(file_bytes),
        page_count=len(pages),
        full_text=full_text,
        pages=pages,
        ocr_used=False,
        ocr_pages=[],
        warnings=[],
    )


def extract_document_content(
    file_bytes: bytes,
    filename: str | None,
    content_type: str | None = None,
) -> ExtractedDocument:
    """
    Validate and extract text with source-page metadata from PDF, DOCX, or TXT uploads.
    Uses a temporary file that is always cleaned up after processing.
    """
    clean_name, actual_type = validate_uploaded_file(file_bytes, filename, content_type=content_type)

    if actual_type == "txt":
        return _extract_txt_from_bytes(file_bytes, clean_name)

    suffix = f".{actual_type}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="lawbot_doc_") as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)

        if actual_type == "pdf":
            extracted = _extract_pdf_from_path(tmp_path)
        else:
            extracted = _extract_docx_from_path(tmp_path)

        extracted.filename = clean_name
        extracted.file_size_bytes = len(file_bytes)
        return extracted
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Backward-compatible wrapper returning (full_text, page_count) for PDF bytes."""
    extracted = extract_document_content(file_bytes, "document.pdf")
    return extracted.full_text, extracted.page_count
