import re
from typing import Any, Dict, List, Optional


def _parse_amount(text: str) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"[-+]?\d[\d,]*(?:\.\d{1,2})?", text.replace(" ", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _detect_currency(text: str) -> str:
    if not text:
        return "USD"
    t = text.upper()
    if "$" in text or re.search(r"\bUSD\b", t):
        return "USD"
    if "₹" in text or re.search(r"\b(?:INR|RS)\b", t) or "RS." in t:
        return "INR"
    if "€" in text or re.search(r"\bEUR\b", t):
        return "EUR"
    if "£" in text or re.search(r"\bGBP\b", t):
        return "GBP"
    return "USD"


class DocumentClassifier:
    """
    Classifies uploaded files by business document type and normalizes canonical
    entities for cross-document reconciliation (Blueprint Section 3B & 3C).
    """

    RULES = [
        ("PURCHASE_ORDER", ("purchase order", "p.o.", "po number", "po #", "ship to", "requisition")),
        ("PAYMENT_RECEIPT", ("payment receipt", "receipt", "paid", "order #", "transaction id", "payment confirmation")),
        ("DELIVERY_NOTE", ("delivery note", "delivery challan", "bill of lading", "e-way bill", "proof of delivery", "dispatched")),
        ("INVOICE", ("invoice", "tax invoice", "bill to", "amount due", "grand total", "subtotal")),
        ("MEDICAL_REPORT", ("metabolic", "hematology", "patient", "specimen", "physician", "lab report", "hemoglobin")),
        ("GOVERNMENT_FORM", ("welfare scheme", "applicant details", "aadhaar", "eligibility", "government")),
        ("FINANCIAL_STATEMENT", ("balance sheet", "assets", "liabilities", "operating income", "cash flow")),
    ]

    def classify_and_normalize(
        self,
        filename: str,
        blocks: List[Dict[str, Any]],
        kvs: List[Dict[str, Any]],
        tables: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        fn_lower = (filename or "").lower()
        joined_blocks = " ".join((b.get("text") or "") for b in blocks).lower()
        joined_kvs = " ".join(f"{kv.get('key', '')} {kv.get('value', '')}" for kv in kvs).lower()
        corpus = f"{fn_lower} {joined_blocks} {joined_kvs}"

        doc_type = "GENERAL_DOCUMENT"
        if fn_lower.endswith((".csv", ".xlsx")):
            doc_type = "LEDGER_SPREADSHEET"
        else:
            best_hits = 0
            for dtype, kws in self.RULES:
                hits = sum(1 for kw in kws if kw in corpus)
                if dtype == "PURCHASE_ORDER" and "purchase order" in corpus:
                    hits += 2
                if dtype == "PAYMENT_RECEIPT" and ("receipt" in fn_lower or "payment receipt" in corpus):
                    hits += 2
                if dtype == "INVOICE" and ("invoice" in fn_lower or "invoice number" in corpus):
                    hits += 2
                if hits > best_hits:
                    best_hits = hits
                    doc_type = dtype

        kv_norm: Dict[str, str] = {}
        for kv in kvs:
            k = (kv.get("key") or "").strip().lower()
            v = (kv.get("value") or "").strip()
            if k and v:
                kv_norm[k] = v

        vendor = ""
        customer = ""
        invoice_no = ""
        po_no = ""
        doc_date = ""
        subtotal = None
        tax_amt = None
        total_amt = None

        for k, v in kv_norm.items():
            if not vendor and any(x in k for x in ("vendor", "supplier", "seller", "merchant", "from", "company")):
                vendor = v
            elif not customer and any(x in k for x in ("customer", "buyer", "bill to", "client", "applicant", "patient")):
                customer = v
            if not invoice_no and any(x in k for x in ("invoice number", "invoice no", "inv #", "invoice #", "receipt", "order #", "document id")):
                invoice_no = v
            if not po_no and any(x in k for x in ("po number", "po #", "purchase order", "p.o.")):
                po_no = v
            if not doc_date and ("date" in k and "due" not in k):
                doc_date = v
            if subtotal is None and ("subtotal" in k or "sub total" in k or "taxable" in k):
                subtotal = _parse_amount(v)
            if tax_amt is None and any(x in k for x in ("tax", "gst", "vat")) and "id" not in k:
                tax_amt = _parse_amount(v)
            if total_amt is None and "sub" not in k and any(x in k for x in ("grand total", "total amount", "total due", "amount due", "net total", "total")):
                total_amt = _parse_amount(v)

        if not vendor and blocks:
            # Often the first prominent uppercase/title line on receipts/invoices is the vendor/issuer
            for b in blocks[:4]:
                bt = (b.get("text") or "").strip()
                if bt and len(bt) >= 4 and not any(bad in bt.lower() for bad in ("invoice", "date", "page", "sample")):
                    vendor = bt[:64]
                    break

        if not invoice_no:
            m_inv = re.search(r"\b(INV[-# ]?\d[\w-]*|PO[-# ]?\d[\w-]*|ORD[-# ]?\d[\w-]*)\b", f"{joined_blocks}", re.I)
            if m_inv:
                invoice_no = m_inv.group(1).upper()
        if not po_no:
            m_po = re.search(r"\b(PO[-# ]?\d[\w-]*)\b", joined_blocks, re.I)
            if m_po:
                po_no = m_po.group(1).upper()

        gstin = ""
        m_gst = re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", f"{joined_blocks} {joined_kvs}".upper())
        if m_gst:
            gstin = m_gst.group(0)

        currency = _detect_currency(f"{joined_kvs} {joined_blocks[:600]}")

        return {
            "doc_type": doc_type,
            "vendor_name": vendor or "Unknown Entity",
            "customer_name": customer,
            "invoice_number": invoice_no,
            "po_number": po_no,
            "doc_date": doc_date,
            "subtotal": subtotal,
            "tax_amount": tax_amt,
            "total_amount": total_amt,
            "currency": currency,
            "gstin": gstin,
            "line_item_count": sum(max(0, len(t.get("grid") or []) - 1) for t in tables),
        }
