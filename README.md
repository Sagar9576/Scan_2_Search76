# 🛡️ Doc Trust AI — Intelligent Document Restoration, Reconciliation & Grounded Chat

An end-to-end, local-first document intelligence platform that restores blurry or degraded scans, extracts structured tables and key-value fields with source coordinates, reconciles Purchase Orders / Invoices / Receipts across vendors, flags duplicate or arithmetic exceptions for human review, and answers questions in simple everyday language with exact page citations.

---

## ✨ Platform Showcase

### 1. Clean Upload Workspace (`PDF`, `PNG/JPG`, `CSV`, `XLSX`)
Spacious drag-and-drop workspace with magic-byte upload screening, collapsible privacy retention & quality options, and instant sample workflows.

![Upload Workspace](docs/screenshots/01_upload_workspace.png)

### 2. Side-by-Side Restoration & Comparison (`Before / After`, `Interactive Slider`)
Automatically inspects page quality via `DocumentAIRouter` and executes **3-iteration progressive optical clearing** (deskew, 2D Wiener de-blurring, Sigmoid contrast, crack-only stroke repair, and scale-aware despeckling) before extraction on degraded scans—while keeping crisp digital PDFs lossless. Exports Searchable Clean PDF, Excel (`.xlsx`), CSV, JSON, and Markdown via a single **Download ▾** menu.

![Before and After Document Restoration](docs/screenshots/02_before_after_output.png)

### 3. Sequentially Ordered Structured Tables & Field Locate
Extracts structured tables cleanly without empty-box noise or scrambled headers, with click-to-highlight source bounding boxes and one-click Markdown / Excel export.

![Extracted Structured Tables](docs/screenshots/03_extracted_tables.png)

### 4. Plain-Language Document Chat with Source Proof
Conversational Q&A over authorised workspace documents that handles everyday phrasing, OCR spelling variations, summaries, deterministic vendor balance math, prompt-injection sanitization, and explicit *"Answer not found"* refusal when evidence is absent.

![Document Chat Interface](docs/screenshots/04_document_chat.png)

### 5. Cross-Document Reconciliation, Vendor Ledger & Version Diff
Links Purchase Orders, Invoices, and Payment Receipts across a tenant workspace, computes deterministic vendor balances, flags **Possible Duplicates** and **Arithmetic / PO Mismatches** for human review, and exports a 3-sheet Excel Reconciliation Workbook.

![Cross-Document Reconciliation and Vendor Ledger](docs/screenshots/05_reconcile_ledger.png)

---

## 🏛️ Architecture & Differentiators

```
Upload (PDF / Image / CSV / XLSX)
  │  └─ Magic-byte, OOXML, PDF active-dictionary & malware screening + Quarantine
  ▼
Inspect & Route (DocumentAIRouter)
  ├─ Crisp Digital PDF ──────► PyMuPDF Native Text & Tables (lossless)
  ├─ Clean Image Scan ───────► 1-Pass Optical Clear ──► RapidOCR (PP-OCR ONNX)
  └─ Blurry / Noisy Scan ────► 3-Iteration Clear (Deskew → Wiener + Sigmoid → Despeckle) ──► RapidOCR + Cross-Check
  ▼
Normalize, Classify & Validate
  ├─ DocumentClassifier (Invoice, Purchase Order, Receipt, Delivery Note, Ledger, Form)
  ├─ DocumentValidator (Subtotal + Tax = Total, GSTIN / PAN / IFSC / Email formats)
  └─ 5-Factor Reliability Scoring + Human Review Routing
  ▼
Intelligence, Reconciliation & Exports
  ├─ SQLite / PostgreSQL Relational Store + Alembic Migrations
  ├─ Hybrid Search (FAISS 384-d + BM25 + RRF, strictly tenant-filtered)
  ├─ Cross-Document Reconciliation (PO ↔ Invoice ↔ Receipt + Possible Duplicate Detection)
  └─ Searchable PDF, Excel (.xlsx), Reconciliation Report, CSV, JSON, Markdown, PII Redaction
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Locally
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open:
- **Web App**: http://127.0.0.1:8000
- **API Docs (Swagger)**: http://127.0.0.1:8000/docs

### 3. Run Automated Tests
```bash
python -m pytest tests/test_scan2search_features.py tests/test_router_clear_and_jobs.py tests/test_doctrust_platform.py -v
```

### 4. Docker Setup (PostgreSQL + API)
```bash
docker-compose up --build
```

---

## 📡 Key API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/process` | Upload PDF, Image, CSV, or XLSX for clearing, extraction & indexing |
| `POST` | `/api/v1/jobs/process` | Enqueue asynchronous document processing job (`202 QUEUED`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll asynchronous job progress and completion link |
| `GET` | `/api/v1/documents/{id}/clean-pdf` | Download searchable enhanced PDF |
| `GET` | `/api/v1/documents/{id}/export?format=xlsx\|csv\|json\|markdown` | Export extracted fields, text & tables |
| `POST` | `/api/v1/chat` | Plain-language, tenant-isolated Q&A + deterministic ledger math |
| `GET` | `/api/v1/reconcile/overview` | Vendor balances, PO↔Invoice↔Receipt links & duplicate/mismatch alerts |
| `GET` | `/api/v1/reconcile/export` | Export 3-sheet Cross-Document Reconciliation Excel report |
| `POST` | `/api/v1/compare` | Side-by-side diff across two document versions |
| `POST` | `/api/v1/documents/{id}/redact` | Irreversibly mask PII pixels and scrub text/search index |
| `GET` | `/api/v1/providers` | Inspect configured local and external OCR provider adapters |
| `GET` | `/api/v1/health` | Health check, active OCR backend & FAISS index count |
