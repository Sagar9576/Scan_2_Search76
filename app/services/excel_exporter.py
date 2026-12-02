import io
import re
from typing import Any, Dict, List, Optional

import xlsxwriter

from app.database.models import DocumentModel

NUM_RE = re.compile(r"[\d,]+(?:\.\d+)?")


def _parse_number(val: str) -> Optional[float]:
    if not val:
        return None
    m = NUM_RE.search(val.replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def _clean_name(name: str) -> str:
    if "_" in name and len(name.split("_")[0]) == 36:
        return name.split("_", 1)[1]
    return name


def _extract_invoice_fields(doc: DocumentModel) -> Dict[str, Any]:
    kvs = {kv.key.lower(): kv.value for p in doc.pages for kv in p.key_values}
    full_text = "\n".join((b.text or "") for p in doc.pages for b in p.blocks)

    def find_kv(candidates: List[str]) -> str:
        for cand in candidates:
            for k, v in kvs.items():
                if cand in k:
                    return v
        return ""

    vendor = find_kv(["vendor", "supplier", "company", "seller", "name"])
    if not vendor and doc.pages and doc.pages[0].blocks:
        vendor = (doc.pages[0].blocks[0].text or "")[:80]

    inv_no = find_kv(["invoice number", "invoice no", "order", "document id", "id"])
    if not inv_no:
        m = re.search(r"(?:INV|DOC|GWS|ORD)[\-#:]?\s*[A-Z0-9\-]{3,}", full_text, re.I)
        if m:
            inv_no = m.group(0)

    date_val = find_kv(["invoice date", "date"])
    tax_val = find_kv(["tax", "gst", "vat"])
    total_val = find_kv(["total amount", "total paid", "amount due", "total", "income"])

    return {
        "vendor": vendor,
        "invoice_number": inv_no,
        "date": date_val,
        "tax": tax_val,
        "total": total_val,
    }


def build_excel_workbook(docs: List[DocumentModel]) -> bytes:
    """
    Exports one or multiple documents to a clean multi-sheet Excel (.xlsx) workbook:
    - Sheet 1: Document_Summary (vendor, invoice #, date, tax, total, status, source provenance)
    - Sheet 2: Key_Value_Fields (all extracted & reviewed fields with source doc/page & review state)
    - Sheet 3: Table_Line_Items (all extracted table rows with source doc/page)
    - Sheet 4: Validation_Flags (duplicate invoice numbers, inconsistent totals, low confidence)
    """
    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf, {"in_memory": True})

    hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1E293B", "font_color": "#FFFFFF", "border": 1})
    cell_fmt = wb.add_format({"border": 1, "text_wrap": True, "valign": "top"})
    warn_fmt = wb.add_format({"border": 1, "bg_color": "#FEF2F2", "font_color": "#991B1B", "bold": True})
    ok_fmt = wb.add_format({"border": 1, "bg_color": "#ECFDF5", "font_color": "#065F46", "bold": True})

    ws_sum = wb.add_worksheet("Document_Summary")
    ws_kv = wb.add_worksheet("Key_Value_Fields")
    ws_tbl = wb.add_worksheet("Table_Line_Items")
    ws_flg = wb.add_worksheet("Validation_Flags")

    sum_headers = [
        "Source Document", "Document ID", "Page Count", "Reliability Score",
        "Status", "Workflow Status", "Vendor / Entity", "Invoice / Doc ID",
        "Date", "Tax", "Total", "Validation Notes",
    ]
    for c, h in enumerate(sum_headers):
        ws_sum.write(0, c, h, hdr_fmt)
        ws_sum.set_column(c, c, 20)

    kv_headers = ["Source Document", "Source Page", "Field Name", "Extracted Value", "Confidence", "Relation Type"]
    for c, h in enumerate(kv_headers):
        ws_kv.write(0, c, h, hdr_fmt)
        ws_kv.set_column(c, c, 22)

    tbl_headers = ["Source Document", "Source Page", "Table #", "Row #", "Integrity Score", "Row Content"]
    for c, h in enumerate(tbl_headers):
        ws_tbl.write(0, c, h, hdr_fmt)
        ws_tbl.set_column(c, c, 22)
    ws_tbl.set_column(5, 5, 60)

    flg_headers = ["Source Document", "Source Page", "Flag Type", "Severity", "Details"]
    for c, h in enumerate(flg_headers):
        ws_flg.write(0, c, h, hdr_fmt)
        ws_flg.set_column(c, c, 24)
    ws_flg.set_column(4, 4, 55)

    seen_invoices: Dict[str, str] = {}
    kv_row = 1
    tbl_row = 1
    flg_row = 1

    for d_idx, doc in enumerate(docs, start=1):
        cname = _clean_name(doc.filename)
        inv = _extract_invoice_fields(doc)
        doc_flags: List[str] = []

        # Duplicate invoice check
        inv_no = inv["invoice_number"].strip()
        if inv_no:
            if inv_no in seen_invoices:
                msg = f"Possible duplicate invoice/ID '{inv_no}' (also in {seen_invoices[inv_no]})"
                doc_flags.append(msg)
                ws_flg.write_row(flg_row, 0, [cname, 1, "DUPLICATE_INVOICE_ID", "HIGH", msg], warn_fmt)
                flg_row += 1
            else:
                seen_invoices[inv_no] = cname

        # Low reliability check
        if doc.reliability_score < 0.75 or doc.overall_reliability != "RELIABLE":
            msg = f"Reliability score {round(doc.reliability_score * 100, 1)}% below threshold; human review required"
            doc_flags.append(msg)
            ws_flg.write_row(flg_row, 0, [cname, 1, "LOW_CONFIDENCE", "MEDIUM", msg], warn_fmt)
            flg_row += 1

        # Numeric consistency check across tables & total
        reported_total = _parse_number(inv["total"])
        table_sum = 0.0
        has_numeric_items = False

        for p in doc.pages:
            for kv in p.key_values:
                ws_kv.write_row(
                    kv_row,
                    0,
                    [cname, p.page_number, kv.key, kv.value, round(kv.confidence, 3), kv.relation_type],
                    cell_fmt,
                )
                if kv.confidence < 0.70:
                    ws_flg.write_row(
                        flg_row,
                        0,
                        [cname, p.page_number, "LOW_FIELD_CONFIDENCE", "MEDIUM", f"Field '{kv.key}' confidence={round(kv.confidence, 2)}"],
                        cell_fmt,
                    )
                    flg_row += 1
                kv_row += 1

            for t in p.tables:
                grid = t.grid_json or []
                for r_idx, row_vals in enumerate(grid):
                    ws_tbl.write_row(
                        tbl_row,
                        0,
                        [cname, p.page_number, t.table_index + 1, r_idx + 1, round(t.integrity_score, 3), " | ".join(row_vals)],
                        cell_fmt,
                    )
                    tbl_row += 1
                    # Try summing numeric last column on non-header/non-total rows
                    if r_idx > 0 and row_vals:
                        row_txt = " ".join(row_vals).lower()
                        if "total" not in row_txt and "tax" not in row_txt:
                            val_num = _parse_number(row_vals[-1])
                            if val_num is not None:
                                table_sum += val_num
                                has_numeric_items = True

        if reported_total and has_numeric_items and abs(reported_total - table_sum) > max(1.0, reported_total * 0.25):
            msg = f"Reported total ({reported_total}) differs significantly from table line sum ({round(table_sum, 2)})"
            doc_flags.append(msg)
            ws_flg.write_row(flg_row, 0, [cname, 1, "TOTAL_MISMATCH", "HIGH", msg], warn_fmt)
            flg_row += 1

        sum_row_vals = [
            cname,
            doc.id,
            doc.page_count,
            round(doc.reliability_score, 3),
            doc.overall_reliability,
            doc.workflow_status or "NEEDS_REVIEW",
            inv["vendor"],
            inv["invoice_number"],
            inv["date"],
            inv["tax"],
            inv["total"],
            "; ".join(doc_flags) if doc_flags else "Validated cleanly",
        ]
        row_style = warn_fmt if doc_flags else ok_fmt
        ws_sum.write_row(d_idx, 0, sum_row_vals, cell_fmt)
        ws_sum.write(d_idx, 11, sum_row_vals[11], row_style)

    wb.close()
    return buf.getvalue()
