import io
import re
from typing import Any, Dict, List, Set
from sqlalchemy.orm import Session

from app.database.models import DocumentModel
from app.pipeline.classifier import DocumentClassifier


def _clean_name(filename: str) -> str:
    if filename and "_" in filename and len(filename.split("_")[0]) == 36:
        return filename.split("_", 1)[1]
    return filename or "document"


def _norm_vendor(v: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", (v or "").lower()).strip()
    for suffix in (" solutions ltd", " pvt ltd", " llc", " inc", " ltd", " limited", " corp", " ai"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned or "unknown"


def _norm_ref(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (val or "").upper())


def build_reconciliation_overview(db: Session, authorized_doc_ids: Set[str]) -> Dict[str, Any]:
    """
    Cross-Document Reconciliation, Vendor Ledger & Duplicate/Exception Engine
    (Blueprint Sections 3H-J, 4, 6 & Addendum Section 5).
    Strictly scoped to caller's authorized_doc_ids.
    """
    if not authorized_doc_ids:
        return {
            "summary": {
                "total_documents": 0,
                "vendors_count": 0,
                "duplicate_candidates": 0,
                "mismatch_exceptions": 0,
                "matched_links": 0,
            },
            "documents": [],
            "vendors": [],
            "links": [],
            "exceptions": [],
        }

    docs = (
        db.query(DocumentModel)
        .filter(DocumentModel.id.in_(list(authorized_doc_ids)))
        .order_by(DocumentModel.created_at.desc())
        .all()
    )

    classifier = DocumentClassifier()
    classified_docs: List[Dict[str, Any]] = []

    for d in docs:
        blocks = []
        kvs = []
        tables = []
        for p in sorted(d.pages, key=lambda x: x.page_number):
            for b in p.blocks:
                blocks.append({"text": b.text or "", "page_number": p.page_number})
            for kv in p.key_values:
                kvs.append({"key": kv.key or "", "value": kv.value or "", "page_number": p.page_number})
            for tbl in p.tables:
                if tbl.grid_json:
                    tables.append({"grid": tbl.grid_json, "page_number": p.page_number})

        profile = classifier.classify_and_normalize(_clean_name(d.filename), blocks, kvs, tables)
        # Check arithmetic mismatch if subtotal + tax + total exist
        arith_mismatch = None
        sub = profile["subtotal"]
        tax = profile["tax_amount"] or 0.0
        tot = profile["total_amount"]
        if sub is not None and tot is not None:
            expected = sub + tax
            if abs(expected - tot) > max(1.0, tot * 0.025):
                arith_mismatch = f"Subtotal ({sub:,.2f}) + Tax ({tax:,.2f}) = {expected:,.2f} differs from Total ({tot:,.2f})"

        classified_docs.append({
            "document_id": d.id,
            "filename": _clean_name(d.filename),
            "page_count": d.page_count,
            "reliability_score": d.reliability_score,
            "workflow_status": d.workflow_status or "SUBMITTED",
            "arithmetic_issue": arith_mismatch,
            "vendor_norm": _norm_vendor(profile["vendor_name"]),
            "inv_norm": _norm_ref(profile["invoice_number"]),
            "po_norm": _norm_ref(profile["po_number"]),
            **profile,
        })

    exceptions: List[Dict[str, Any]] = []
    links: List[Dict[str, Any]] = []

    # 1. Duplicate Candidate Detection (never claim 'fraud'; mark 'POSSIBLE_DUPLICATE' for human review)
    seen_inv_refs: Dict[str, Dict[str, Any]] = {}
    seen_vendor_amt: Dict[str, Dict[str, Any]] = {}

    for doc in classified_docs:
        if doc["arithmetic_issue"]:
            exceptions.append({
                "severity": "WARNING",
                "type": "ARITHMETIC_MISMATCH",
                "document_id": doc["document_id"],
                "filename": doc["filename"],
                "message": f"{doc['filename']}: {doc['arithmetic_issue']} — needs review.",
            })

        if doc["inv_norm"] and doc["doc_type"] in ("INVOICE", "PAYMENT_RECEIPT", "PURCHASE_ORDER"):
            key_inv = f"{doc['doc_type']}:{doc['inv_norm']}"
            if key_inv in seen_inv_refs:
                other = seen_inv_refs[key_inv]
                exceptions.append({
                    "severity": "ALERT",
                    "type": "POSSIBLE_DUPLICATE",
                    "document_id": doc["document_id"],
                    "related_document_id": other["document_id"],
                    "filename": doc["filename"],
                    "message": (
                        f"Possible duplicate {doc['doc_type'].lower().replace('_', ' ')}: "
                        f"'{doc['filename']}' shares reference #{doc['invoice_number']} with '{other['filename']}' — verify before approval."
                    ),
                })
            else:
                seen_inv_refs[key_inv] = doc

        if doc["total_amount"] is not None and doc["vendor_norm"] != "unknown":
            key_va = f"{doc['doc_type']}:{doc['vendor_norm']}:{round(doc['total_amount'], 2)}"
            if key_va in seen_vendor_amt:
                other = seen_vendor_amt[key_va]
                # Avoid double-reporting if already caught by invoice number above
                if not (doc["inv_norm"] and doc["inv_norm"] == other["inv_norm"]):
                    exceptions.append({
                        "severity": "ALERT",
                        "type": "POSSIBLE_DUPLICATE",
                        "document_id": doc["document_id"],
                        "related_document_id": other["document_id"],
                        "filename": doc["filename"],
                        "message": (
                            f"Possible duplicate amount for {doc['vendor_name']}: "
                            f"'{doc['filename']}' and '{other['filename']}' both report {doc['currency']} {doc['total_amount']:,.2f} — needs review."
                        ),
                    })
            else:
                seen_vendor_amt[key_va] = doc

    # 2. Cross-Document Reconciliation (PO <-> Invoice <-> Payment Receipt)
    pos = [d for d in classified_docs if d["doc_type"] == "PURCHASE_ORDER"]
    invoices = [d for d in classified_docs if d["doc_type"] == "INVOICE"]
    receipts = [d for d in classified_docs if d["doc_type"] == "PAYMENT_RECEIPT"]

    for inv in invoices:
        matched_po = None
        for po in pos:
            if (inv["po_norm"] and po["po_norm"] and inv["po_norm"] == po["po_norm"]) or (
                inv["vendor_norm"] != "unknown" and inv["vendor_norm"] == po["vendor_norm"]
            ):
                matched_po = po
                break

        matched_rec = None
        for rec in receipts:
            if (inv["inv_norm"] and rec["inv_norm"] and inv["inv_norm"] == rec["inv_norm"]) or (
                inv["vendor_norm"] != "unknown"
                and inv["vendor_norm"] == rec["vendor_norm"]
                and inv["total_amount"] is not None
                and rec["total_amount"] is not None
                and abs(inv["total_amount"] - rec["total_amount"]) <= 1.0
            ):
                matched_rec = rec
                break

        if matched_po:
            po_amt = matched_po["total_amount"]
            inv_amt = inv["total_amount"]
            if po_amt is not None and inv_amt is not None and abs(po_amt - inv_amt) > max(1.0, po_amt * 0.01):
                status = "MISMATCH"
                rationale = f"PO total ({matched_po['currency']} {po_amt:,.2f}) differs from Invoice total ({inv['currency']} {inv_amt:,.2f})."
                exceptions.append({
                    "severity": "ALERT",
                    "type": "PO_INVOICE_MISMATCH",
                    "document_id": inv["document_id"],
                    "related_document_id": matched_po["document_id"],
                    "filename": inv["filename"],
                    "message": f"PO ↔ Invoice mismatch for {inv['vendor_name']}: {rationale}",
                })
            else:
                status = "MATCHED"
                rationale = f"Matched {matched_po['filename']} with {inv['filename']} by vendor/PO reference."
            links.append({
                "link_type": "PO_TO_INVOICE",
                "source_doc": matched_po["filename"],
                "target_doc": inv["filename"],
                "vendor": inv["vendor_name"],
                "status": status,
                "rationale": rationale,
            })

        if matched_rec:
            links.append({
                "link_type": "INVOICE_TO_PAYMENT",
                "source_doc": inv["filename"],
                "target_doc": matched_rec["filename"],
                "vendor": inv["vendor_name"],
                "status": "MATCHED",
                "rationale": f"Payment receipt '{matched_rec['filename']}' reconciles invoice '{inv['filename']}'.",
            })
        elif inv["total_amount"] is not None:
            links.append({
                "link_type": "INVOICE_STATUS",
                "source_doc": inv["filename"],
                "target_doc": "—",
                "vendor": inv["vendor_name"],
                "status": "MISSING_PAYMENT_PROOF",
                "rationale": f"Invoice '{inv['filename']}' ({inv['currency']} {inv['total_amount']:,.2f}) has no linked payment receipt yet.",
            })

    # 3. Deterministic Vendor Ledger Summary
    vendor_ledger: Dict[str, Dict[str, Any]] = {}
    for doc in classified_docs:
        vn = doc["vendor_name"]
        if vn == "Unknown Entity" and doc["doc_type"] not in ("INVOICE", "PURCHASE_ORDER", "PAYMENT_RECEIPT"):
            continue
        key = doc["vendor_norm"] if doc["vendor_norm"] != "unknown" else vn.lower()
        if key not in vendor_ledger:
            vendor_ledger[key] = {
                "vendor_name": vn,
                "currency": doc["currency"],
                "document_count": 0,
                "invoiced_total": 0.0,
                "paid_total": 0.0,
                "po_total": 0.0,
                "outstanding_balance": 0.0,
                "doc_ids": [],
            }
        row = vendor_ledger[key]
        row["document_count"] += 1
        row["doc_ids"].append(doc["document_id"])
        amt = doc["total_amount"] or 0.0
        if doc["doc_type"] == "INVOICE":
            row["invoiced_total"] = round(row["invoiced_total"] + amt, 2)
        elif doc["doc_type"] == "PAYMENT_RECEIPT":
            row["paid_total"] = round(row["paid_total"] + amt, 2)
        elif doc["doc_type"] == "PURCHASE_ORDER":
            row["po_total"] = round(row["po_total"] + amt, 2)
        row["outstanding_balance"] = round(max(0.0, row["invoiced_total"] - row["paid_total"]), 2)

    vendors_list = sorted(vendor_ledger.values(), key=lambda x: (x["invoiced_total"] + x["paid_total"]), reverse=True)
    dup_count = sum(1 for e in exceptions if e["type"] == "POSSIBLE_DUPLICATE")
    mismatch_count = sum(1 for e in exceptions if e["type"] != "POSSIBLE_DUPLICATE")
    matched_count = sum(1 for l in links if l["status"] == "MATCHED")

    return {
        "summary": {
            "total_documents": len(classified_docs),
            "vendors_count": len(vendors_list),
            "duplicate_candidates": dup_count,
            "mismatch_exceptions": mismatch_count,
            "matched_links": matched_count,
        },
        "documents": classified_docs,
        "vendors": vendors_list,
        "links": links,
        "exceptions": exceptions,
    }


def build_reconciliation_excel(overview: Dict[str, Any]) -> bytes:
    """Exports a formatted multi-sheet Reconciliation & Exception Excel workbook."""
    import xlsxwriter

    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf, {"in_memory": True})
    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#0F172A", "font_color": "#FFFFFF", "border": 1})
    cell_fmt = wb.add_format({"border": 1})
    num_fmt = wb.add_format({"border": 1, "num_format": "#,##0.00"})

    # Sheet 1: Vendor Ledger
    ws_v = wb.add_worksheet("Vendor Ledger")
    v_cols = ["Vendor / Entity", "Currency", "Documents", "Invoiced Total", "Payments Matched", "PO Total", "Outstanding Balance"]
    for c_idx, h in enumerate(v_cols):
        ws_v.write(0, c_idx, h, hdr_fmt)
        ws_v.set_column(c_idx, c_idx, 20)
    for r_idx, v in enumerate(overview.get("vendors", []), start=1):
        ws_v.write(r_idx, 0, v["vendor_name"], cell_fmt)
        ws_v.write(r_idx, 1, v["currency"], cell_fmt)
        ws_v.write(r_idx, 2, v["document_count"], cell_fmt)
        ws_v.write(r_idx, 3, v["invoiced_total"], num_fmt)
        ws_v.write(r_idx, 4, v["paid_total"], num_fmt)
        ws_v.write(r_idx, 5, v["po_total"], num_fmt)
        ws_v.write(r_idx, 6, v["outstanding_balance"], num_fmt)

    # Sheet 2: Cross-Document Links
    ws_l = wb.add_worksheet("Cross-Doc Links")
    l_cols = ["Link Type", "Vendor", "Source Document", "Counterpart Document", "Status", "Rationale"]
    for c_idx, h in enumerate(l_cols):
        ws_l.write(0, c_idx, h, hdr_fmt)
        ws_l.set_column(c_idx, c_idx, 24)
    for r_idx, l in enumerate(overview.get("links", []), start=1):
        ws_l.write(r_idx, 0, l["link_type"], cell_fmt)
        ws_l.write(r_idx, 1, l["vendor"], cell_fmt)
        ws_l.write(r_idx, 2, l["source_doc"], cell_fmt)
        ws_l.write(r_idx, 3, l["target_doc"], cell_fmt)
        ws_l.write(r_idx, 4, l["status"], cell_fmt)
        ws_l.write(r_idx, 5, l["rationale"], cell_fmt)

    # Sheet 3: Exceptions & Possible Duplicates
    ws_e = wb.add_worksheet("Exceptions & Duplicates")
    e_cols = ["Severity", "Exception Type", "Document", "Details (Needs Human Review)"]
    for c_idx, h in enumerate(e_cols):
        ws_e.write(0, c_idx, h, hdr_fmt)
        ws_e.set_column(c_idx, c_idx, 26)
    for r_idx, e in enumerate(overview.get("exceptions", []), start=1):
        ws_e.write(r_idx, 0, e["severity"], cell_fmt)
        ws_e.write(r_idx, 1, e["type"], cell_fmt)
        ws_e.write(r_idx, 2, e["filename"], cell_fmt)
        ws_e.write(r_idx, 3, e["message"], cell_fmt)

    wb.close()
    return buf.getvalue()
