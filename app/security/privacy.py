import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.config import UPLOAD_DIR
from app.database.models import DocumentModel, ExtractedFieldModel
from app.security.auth import log_audit_event

PII_RULES = [
    ("AADHAAR", re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"(?:\+91[\-\s]?)?\b[6-9]\d{9}\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    ("BANK_ACCOUNT", re.compile(r"\b\d{9,18}\b")),
]


def _mask_preview(val: str) -> str:
    if len(val) <= 4:
        return "****"
    return f"{val[:2]}{'*' * max(2, len(val) - 4)}{val[-2:]}"


def detect_pii_in_document(doc: DocumentModel) -> List[Dict[str, Any]]:
    """Scans extracted text blocks & fields for sensitive Indian and general identifiers."""
    findings: List[Dict[str, Any]] = []
    seen = set()

    for page in doc.pages:
        for blk in page.blocks:
            txt = blk.text or ""
            for pii_type, pattern in PII_RULES:
                for m in pattern.finditer(txt):
                    val = m.group(0).strip()
                    # Avoid double-counting 12-digit Aadhaar as BANK_ACCOUNT
                    if pii_type == "BANK_ACCOUNT" and re.fullmatch(r"\d{12}", val):
                        continue
                    # Ignore common year/amount false positives
                    if pii_type == "BANK_ACCOUNT" and len(val) < 11:
                        continue
                    key = (page.page_number, pii_type, val)
                    if key in seen:
                        continue
                    seen.add(key)
                    findings.append({
                        "finding_id": f"pii_{page.page_number}_{len(findings) + 1}",
                        "page_number": page.page_number,
                        "pii_type": pii_type,
                        "masked_value": _mask_preview(val),
                        "raw_value": val,
                        "context_snippet": txt[:120],
                        "bbox": [blk.bbox_x1, blk.bbox_y1, blk.bbox_x2, blk.bbox_y2],
                        "block_id": blk.id,
                    })
    return findings


def apply_irreversible_redaction(
    doc: DocumentModel,
    target_values: List[str],
    db: Session,
    actor_id: str,
) -> Dict[str, Any]:
    """
    Irreversibly redacts selected sensitive strings from:
    1. Raster page images (burns solid black pixels directly into pixel buffer)
    2. Stored DB text blocks, key-value fields, and extracted_fields
    3. Re-generated clean PDF output (underlying text & pixels both destroyed)
    """
    if not target_values:
        return {"redacted_count": 0, "redacted_pages": []}

    norm_targets = [v.strip() for v in target_values if v and v.strip()]
    redacted_blocks = 0
    touched_pages = set()

    for page in doc.pages:
        boxes_to_burn = []
        for blk in page.blocks:
            txt = blk.text or ""
            matched = [t for t in norm_targets if t in txt]
            if matched:
                for t in matched:
                    txt = txt.replace(t, "[REDACTED]")
                blk.text = txt
                redacted_blocks += 1
                touched_pages.add(page.page_number)
                boxes_to_burn.append((blk.bbox_x1, blk.bbox_y1, blk.bbox_x2, blk.bbox_y2))

        for kv in page.key_values:
            val = kv.value or ""
            for t in norm_targets:
                if t in val:
                    val = val.replace(t, "[REDACTED]")
                    kv.value = val

        # Burn permanent opaque black boxes into ALL stored PNG versions of the page
        if boxes_to_burn:
            p_num = page.page_number
            img_patterns = [
                Path(UPLOAD_DIR) / f"{doc.id}_original_page_{p_num}.png",
                Path(UPLOAD_DIR) / f"{doc.id}_clean_page_{p_num}.png",
                Path(UPLOAD_DIR) / f"{doc.id}_clean_magic_page_{p_num}.png",
                Path(UPLOAD_DIR) / f"{doc.id}_clean_extreme_page_{p_num}.png",
                Path(UPLOAD_DIR) / f"{doc.id}_clean_color_page_{p_num}.png",
                Path(UPLOAD_DIR) / f"{doc.id}_page_{p_num}.png",
            ]
            for img_path in img_patterns:
                if img_path.exists():
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        ih, iw = img.shape[:2]
                        sx = iw / float(page.width or iw)
                        sy = ih / float(page.height or ih)
                        for x1, y1, x2, y2 in boxes_to_burn:
                            rx1 = max(0, int(x1 * sx) - 2)
                            ry1 = max(0, int(y1 * sy) - 2)
                            rx2 = min(iw, int(x2 * sx) + 2)
                            ry2 = min(ih, int(y2 * sy) + 2)
                            cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (0, 0, 0), thickness=-1)
                        cv2.imwrite(str(img_path), img)

    # Also scrub extracted_fields table
    fields = db.query(ExtractedFieldModel).filter(ExtractedFieldModel.document_id == doc.id).all()
    for fld in fields:
        for t in norm_targets:
            if t in (fld.field_value or ""):
                fld.field_value = fld.field_value.replace(t, "[REDACTED]")
            if t in (fld.original_value or ""):
                fld.original_value = fld.original_value.replace(t, "[REDACTED]")

    # Remove previously compiled Clean PDFs so any new download builds purely from redacted pixels & text
    for old_pdf in Path(UPLOAD_DIR).glob(f"Cleaned_{doc.id}_*.pdf"):
        try:
            old_pdf.unlink()
        except Exception:
            pass

    doc.redacted = True
    db.commit()

    log_audit_event(
        db,
        actor_id=actor_id,
        organisation_id=doc.organisation_id,
        resource_id=doc.id,
        action="IRREVERSIBLE_REDACTION",
        outcome="SUCCESS",
        details={"redacted_blocks": redacted_blocks, "pages": sorted(touched_pages)},
    )
    return {"redacted_count": redacted_blocks, "redacted_pages": sorted(touched_pages)}


def delete_document_completely(
    doc: DocumentModel,
    db: Session,
    search_engine: Any,
    actor_id: str,
) -> Dict[str, Any]:
    """
    Executes the 7-step Doc Trust AI deletion workflow:
    1-2. Marks document deletion-pending immediately blocking user access.
    3. Deletes original files, previews, generated clean PDFs, and temp files.
    4. Removes vector embeddings from FAISS & rebuilds BM25 index.
    5. Removes DB records cleanly.
    6. Records minimal deletion audit event without retaining document content.
    """
    doc_id = doc.id
    org_id = doc.organisation_id

    doc.deletion_pending = True
    doc.deleted_at = datetime.now(timezone.utc)
    db.commit()

    deleted_files = 0
    for pattern in (f"{doc_id}*", f"Cleaned_{doc_id}*"):
        for fpath in Path(UPLOAD_DIR).glob(pattern):
            try:
                if fpath.is_file():
                    fpath.unlink()
                    deleted_files += 1
            except Exception:
                pass

    # Purge FAISS + BM25 vector index entries
    vectors_removed = 0
    if search_engine is not None and hasattr(search_engine, "remove_document"):
        vectors_removed = search_engine.remove_document(doc_id)

    # Delete DB hierarchy cleanly
    db.delete(doc)
    db.commit()

    log_audit_event(
        db,
        actor_id=actor_id,
        organisation_id=org_id,
        resource_id=doc_id,
        action="DOCUMENT_DELETED",
        outcome="SUCCESS",
        details={"files_removed": deleted_files, "vectors_removed": vectors_removed},
    )
    return {"document_id": doc_id, "deleted_files": deleted_files, "vectors_removed": vectors_removed}
