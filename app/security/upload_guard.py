import io
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image
import pymupdf

from app.config import QUARANTINE_DIR, settings

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp", ".csv", ".xlsx"}

IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"II*\x00", ".tiff"),
    (b"MM\x00*", ".tiff"),
    (b"BM", ".bmp"),
)

# Standard EICAR antivirus test pattern & risky parsed PDF action dictionary patterns
MALWARE_PATTERNS = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*",
)
RISKY_PDF_DICT_PATTERN = re.compile(r"/S\s*/(?:JavaScript|Launch)\b|/(?:JavaScript|Launch|EmbeddedFile)\b")


@dataclass
class UploadValidationResult:
    valid: bool
    reason: Optional[str] = None
    detected_type: Optional[str] = None
    quarantined_path: Optional[str] = None
    page_count: int = 1


def _quarantine_bytes(filename: str, data: bytes) -> str:
    q_name = f"quarantine_{uuid.uuid4()}_{Path(filename).name}"
    q_path = Path(QUARANTINE_DIR) / q_name
    q_path.write_bytes(data)
    return str(q_path)


def validate_and_screen_upload(filename: str, data: bytes) -> UploadValidationResult:
    """
    Validates actual magic-byte content, extension, size limits, page count,
    decompression bomb pixel caps, and basic malware/exploit indicators.
    Malformed or suspicious payloads are quarantined safely.
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        q = _quarantine_bytes(filename or "upload.bin", data[:1024 * 1024])
        return UploadValidationResult(False, f"Unsupported extension '{ext}'.", quarantined_path=q)

    if not data or len(data) < 8:
        return UploadValidationResult(False, "Empty or truncated upload payload.")

    if len(data) > settings.MAX_UPLOAD_SIZE_BYTES:
        return UploadValidationResult(
            False,
            f"File size ({len(data) // (1024*1024)} MB) exceeds limit ({settings.MAX_UPLOAD_SIZE_BYTES // (1024*1024)} MB).",
        )

    # Check malware signatures
    for sig in MALWARE_PATTERNS:
        if sig in data:
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, "Suspicious signature detected; upload quarantined.", quarantined_path=q)

    # PDF Validation (allows recoverable slightly offset %PDF headers within first 1KB)
    if ext == ".pdf":
        head = data[:2048]
        pdf_idx = head.find(b"%PDF-")
        if pdf_idx == -1:
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, "Malformed PDF: missing %PDF- header; quarantined.", quarantined_path=q)

        pdf_stream = data[pdf_idx:] if pdf_idx > 0 else data
        try:
            doc = pymupdf.open(stream=pdf_stream, filetype="pdf")
            if doc.needs_pass:
                doc.authenticate("")
            p_count = len(doc)

            # Inspect parsed PDF object dictionaries (never raw compressed binary stream bytes)
            max_xref = min(doc.xref_length(), 500)
            for xref in range(1, max_xref):
                try:
                    obj_dict = doc.xref_object(xref, compressed=False)
                except Exception:
                    continue
                if RISKY_PDF_DICT_PATTERN.search(obj_dict):
                    doc.close()
                    q = _quarantine_bytes(filename, data)
                    return UploadValidationResult(
                        False,
                        "Blocked potentially unsafe active PDF action dictionary; quarantined.",
                        quarantined_path=q,
                    )
            doc.close()
        except Exception as exc:
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, f"Unreadable or malformed PDF ({exc}); quarantined.", quarantined_path=q)

        if p_count <= 0:
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, "PDF contains zero pages; quarantined.", quarantined_path=q)

        if p_count > settings.MAX_PDF_PAGES:
            return UploadValidationResult(False, f"PDF has {p_count} pages, exceeding limit of {settings.MAX_PDF_PAGES} pages.")

        return UploadValidationResult(True, detected_type="PDF", page_count=p_count)

    # CSV Validation (UTF-8 / Latin-1 readable text, no NUL bytes / executable headers)
    if ext == ".csv":
        if b"\x00" in data[:4096] or data.startswith((b"MZ", b"\x7fELF")):
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, "Malformed binary payload masquerading as CSV; quarantined.", quarantined_path=q)
        return UploadValidationResult(True, detected_type="CSV", page_count=1)

    # XLSX Validation (ZIP magic PK + OOXML workbook check)
    if ext == ".xlsx":
        if not data.startswith(b"PK\x03\x04"):
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, "Malformed XLSX archive: invalid ZIP signature; quarantined.", quarantined_path=q)
        import zipfile
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if not any(n.startswith("xl/worksheets/sheet") for n in names):
                    raise ValueError("Missing xl/worksheets XML")
        except Exception as exc:
            q = _quarantine_bytes(filename, data)
            return UploadValidationResult(False, f"Unreadable or malformed XLSX ({exc}); quarantined.", quarantined_path=q)
        return UploadValidationResult(True, detected_type="XLSX", page_count=1)

    # Image Magic-byte & Decompression Bomb Check
    is_valid_magic = any(data.startswith(sig) for sig, _ in IMAGE_MAGIC)
    if not is_valid_magic and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        is_valid_magic = True

    if not is_valid_magic:
        q = _quarantine_bytes(filename, data)
        return UploadValidationResult(False, "File content does not match an allowed image signature; quarantined.", quarantined_path=q)

    try:
        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > settings.MAX_IMAGE_PIXELS:
                return UploadValidationResult(False, f"Image dimensions ({w}x{h}) exceed decompression-bomb pixel safety limit.")
        Image.MAX_IMAGE_PIXELS = prev_max
    except Exception as exc:
        q = _quarantine_bytes(filename, data)
        return UploadValidationResult(False, f"Corrupted or decompression-bomb image ({exc}); quarantined.", quarantined_path=q)

    return UploadValidationResult(True, detected_type=ext.replace(".", "").upper(), page_count=1)
