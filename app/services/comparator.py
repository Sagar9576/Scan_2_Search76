import difflib
import re
from typing import Any, Dict, List

from app.database.models import DocumentModel

DATE_RE = re.compile(r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b", re.I)
AMOUNT_RE = re.compile(r"(?:Rs\.?|₹|\$|EUR|USD)\s?[\d,]+(?:\.\d{1,2})?", re.I)


def _doc_lines_with_pages(doc: DocumentModel) -> List[Dict[str, Any]]:
    items = []
    for p in doc.pages:
        for b in p.blocks:
            t = (b.text or "").strip()
            if t:
                items.append({"page": p.page_number, "text": t})
    return items


def _clean_name(name: str) -> str:
    if "_" in name and len(name.split("_")[0]) == 36:
        return name.split("_", 1)[1]
    return name


def compare_documents(doc_a: DocumentModel, doc_b: DocumentModel) -> Dict[str, Any]:
    """
    Compares two document versions line-by-line, extracts date/amount/table value diffs,
    and includes explicit review-assistance disclaimer.
    """
    lines_a = _doc_lines_with_pages(doc_a)
    lines_b = _doc_lines_with_pages(doc_b)

    txt_a = [x["text"] for x in lines_a]
    txt_b = [x["text"] for x in lines_b]

    matcher = difflib.SequenceMatcher(None, txt_a, txt_b)
    changes: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "replace":
            for k in range(max(i2 - i1, j2 - j1)):
                old_item = lines_a[i1 + k] if (i1 + k) < i2 else None
                new_item = lines_b[j1 + k] if (j1 + k) < j2 else None
                changes.append({
                    "change_type": "CHANGED",
                    "page_a": old_item["page"] if old_item else None,
                    "page_b": new_item["page"] if new_item else None,
                    "before": old_item["text"] if old_item else "",
                    "after": new_item["text"] if new_item else "",
                })
        elif tag == "delete":
            for item in lines_a[i1:i2]:
                changes.append({
                    "change_type": "REMOVED",
                    "page_a": item["page"],
                    "page_b": None,
                    "before": item["text"],
                    "after": "",
                })
        elif tag == "insert":
            for item in lines_b[j1:j2]:
                changes.append({
                    "change_type": "ADDED",
                    "page_a": None,
                    "page_b": item["page"],
                    "before": "",
                    "after": item["text"],
                })

    # Extract key dates & amounts diff
    full_a = "\n".join(txt_a)
    full_b = "\n".join(txt_b)
    dates_a = sorted(set(DATE_RE.findall(full_a)))
    dates_b = sorted(set(DATE_RE.findall(full_b)))
    amts_a = sorted(set(AMOUNT_RE.findall(full_a)))
    amts_b = sorted(set(AMOUNT_RE.findall(full_b)))

    # Key-value comparison
    kv_a = {kv.key: kv.value for p in doc_a.pages for kv in p.key_values}
    kv_b = {kv.key: kv.value for p in doc_b.pages for kv in p.key_values}
    field_diffs = []
    for k in sorted(set(kv_a.keys()) | set(kv_b.keys())):
        if kv_a.get(k) != kv_b.get(k):
            field_diffs.append({
                "field": k,
                "before": kv_a.get(k, ""),
                "after": kv_b.get(k, ""),
            })

    # Table cell diffs
    tables_a = [t for p in doc_a.pages for t in p.tables]
    tables_b = [t for p in doc_b.pages for t in p.tables]
    table_diffs = []
    for idx in range(max(len(tables_a), len(tables_b))):
        ga = tables_a[idx].grid_json if idx < len(tables_a) and tables_a[idx].grid_json else []
        gb = tables_b[idx].grid_json if idx < len(tables_b) and tables_b[idx].grid_json else []
        max_r = max(len(ga), len(gb))
        for r in range(max_r):
            ra = ga[r] if r < len(ga) else []
            rb = gb[r] if r < len(gb) else []
            for c in range(max(len(ra), len(rb))):
                va = ra[c] if c < len(ra) else ""
                vb = rb[c] if c < len(rb) else ""
                if va != vb:
                    table_diffs.append({
                        "table_index": idx + 1,
                        "row": r + 1,
                        "col": c + 1,
                        "before": va,
                        "after": vb,
                    })

    similarity = round(matcher.ratio() * 100.0, 1)

    return {
        "document_a": {"id": doc_a.id, "filename": _clean_name(doc_a.filename)},
        "document_b": {"id": doc_b.id, "filename": _clean_name(doc_b.filename)},
        "similarity_pct": similarity,
        "summary": {
            "added": sum(1 for c in changes if c["change_type"] == "ADDED"),
            "removed": sum(1 for c in changes if c["change_type"] == "REMOVED"),
            "changed": sum(1 for c in changes if c["change_type"] == "CHANGED"),
            "field_diffs": len(field_diffs),
            "table_cell_diffs": len(table_diffs),
        },
        "changes": changes[:100],
        "field_diffs": field_diffs,
        "table_diffs": table_diffs[:100],
        "dates_diff": {
            "removed": [d for d in dates_a if d not in dates_b],
            "added": [d for d in dates_b if d not in dates_a],
        },
        "amounts_diff": {
            "removed": [a for a in amts_a if a not in amts_b],
            "added": [a for a in amts_b if a not in amts_a],
        },
        "disclaimer": "Review assistance only: comparison highlights textual and numeric differences for human verification and does not constitute legal/financial advice or automatic approval.",
    }
