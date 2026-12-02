import io
import uuid
import pymupdf
from fastapi.testclient import TestClient

from app.main import app


def _make_pdf(lines):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((50, y), line)
        y += 24
    raw = doc.tobytes()
    doc.close()
    return raw


def _register_and_login(client: TestClient, tag: str) -> dict:
    email = f"{tag}_{uuid.uuid4().hex[:8]}@example.org"
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPass!123", "full_name": tag, "organisation_name": f"{tag} Org"},
    )
    assert reg.status_code in (200, 201), reg.text
    token = reg.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_cross_doc_reconciliation_duplicates_chat_math_and_csv_xlsx():
    with TestClient(app) as client:
        hdr_a = _register_and_login(client, "finance_a")
        hdr_b = _register_and_login(client, "finance_b")

        # 1. Provider registry lists vendor-independent adapters
        prov_res = client.get("/api/v1/providers")
        assert prov_res.status_code == 200
        ids = {p["provider_id"] for p in prov_res.json()["providers"]}
        assert {"pymupdf_native", "rapidocr_paddle_onnx", "google_document_ai", "azure_document_intelligence"}.issubset(ids)

        # 2. Upload Purchase Order, Invoice (with mismatch), Duplicate Invoice, and CSV Ledger into Tenant A
        po_pdf = _make_pdf([
            "PURCHASE ORDER",
            "PO Number: PO-2026-501",
            "Vendor: Acme Widgets Pvt Ltd",
            "Total Amount: $1,000.00",
        ])
        inv_pdf = _make_pdf([
            "TAX INVOICE",
            "Invoice Number: INV-2026-881",
            "PO Number: PO-2026-501",
            "Vendor: Acme Widgets Pvt Ltd",
            "Subtotal: $1,100.00",
            "Tax: $100.00",
            "Total Amount: $1,200.00",
        ])
        dup_pdf = _make_pdf([
            "TAX INVOICE",
            "Invoice Number: INV-2026-881",
            "Vendor: Acme Widgets Pvt Ltd",
            "Total Amount: $1,200.00",
        ])

        r_po = client.post("/api/v1/process", headers=hdr_a, files={"file": ("po_501.pdf", po_pdf, "application/pdf")})
        r_inv = client.post("/api/v1/process", headers=hdr_a, files={"file": ("inv_881.pdf", inv_pdf, "application/pdf")})
        r_dup = client.post("/api/v1/process", headers=hdr_a, files={"file": ("inv_881_copy.pdf", dup_pdf, "application/pdf")})
        assert r_po.status_code == 200 and r_inv.status_code == 200 and r_dup.status_code == 200
        assert r_po.json()["document_type"] == "PURCHASE_ORDER"
        assert r_inv.json()["document_type"] == "INVOICE"

        # Upload CSV financial spreadsheet
        csv_bytes = b"Date,Vendor,Reference,Amount\n2026-12-01,Acme Widgets Pvt Ltd,PAY-900,1200.00\n"
        r_csv = client.post("/api/v1/process", headers=hdr_a, files={"file": ("ledger.csv", csv_bytes, "text/csv")})
        assert r_csv.status_code == 200, r_csv.text
        assert r_csv.json()["document_type"] == "LEDGER_SPREADSHEET"
        assert len(r_csv.json()["pages"][0]["tables"]) == 1

        # Reject binary malware pretending to be CSV
        bad_csv = b"MZ\x90\x00\x00\x00BINARY_EXE_PAYLOAD"
        r_bad = client.post("/api/v1/process", headers=hdr_a, files={"file": ("evil.csv", bad_csv, "text/csv")})
        assert r_bad.status_code == 400

        # 3. Cross-Document Reconciliation detects Duplicate Candidate + PO/Invoice Mismatch + Vendor Totals
        rec = client.get("/api/v1/reconcile/overview", headers=hdr_a)
        assert rec.status_code == 200
        body = rec.json()
        exc_types = {e["type"] for e in body["exceptions"]}
        assert "POSSIBLE_DUPLICATE" in exc_types
        assert "PO_INVOICE_MISMATCH" in exc_types
        # Carefully avoids claiming definitive 'fraud'
        assert all("fraud" not in e["message"].lower() for e in body["exceptions"])
        assert any(v["invoiced_total"] == 2400.0 for v in body["vendors"])

        # Export multi-sheet Reconciliation Excel
        xlsx_res = client.get("/api/v1/reconcile/export", headers=hdr_a)
        assert xlsx_res.status_code == 200
        assert xlsx_res.content[:2] == b"PK"

        # 4. Deterministic Ledger Chat answers accurately AND respects tenant isolation
        chat_a = client.post("/api/v1/chat", headers=hdr_a, json={"query": "Check duplicates and vendor balances"})
        assert chat_a.status_code == 200
        ans_a = chat_a.json()["answer"]
        assert "2,400.00" in ans_a
        assert "Possible Duplicate" in ans_a

        chat_b = client.post("/api/v1/chat", headers=hdr_b, json={"query": "Check duplicates and vendor balances"})
        assert chat_b.status_code == 200
        assert "Acme" not in chat_b.json()["answer"]
