# Doc Trust AI — Repository Audit, Architecture & Quality Boundaries

## 1. Architecture & Data Flow

```mermaid
flowchart LR
    U[Browser Dashboard] -->|Auth / Upload + Retention Mode| API[FastAPI + Auth/RBAC + UploadGuard]
    API -->|Validated Bytes| ORC[PipelineOrchestrator]
    ORC -->|PDF/Image Load + Corrupt Recovery| PDF[PDFLoader 250 DPI]
    ORC -->|Wiener Deconv + Sigmoid + Crack Repair| CV[ImagePreprocessor & Reprocessor]
    ORC -->|Windows OCR / Fitz OCR / Template| OCR[OCREngine + Script Detector]
    ORC -->|Structured Tables & Fields| EXT[TableExtractor & KeyValueExtractor]
    EXT -->|Field Confidence + Flag Reasons| DB[(SQLite / PostgreSQL)]
    ORC -->|Embeddings & Tokens| VEC[FAISS + BM25 HybridSearchEngine]
    API -->|Strict Tenant Scope Filter| CHAT[Grounded RAG & Comparator & Excel]
    API -->|DPDP Deletion / Irreversible Burn| PRIV[Privacy & Redaction Engine]
```

## 2. Module Implementation Status Audit

| Module | Implementation Status | Free / Local Stack Used | Verification Notes |
| --- | --- | --- | --- |
| Upload Guardrails | Implemented | Magic-byte checks, Pillow pixel cap, PDF operator check | Tested in `test_doctrust_platform.py` |
| Auth, Sessions & MFA | Implemented | stdlib `hashlib.scrypt`, HMAC tokens, RFC 6238 TOTP | Tested cross-tenant isolation & revocation |
| Optical Restoration | Implemented | OpenCV + NumPy 2D Wiener Deconv + S-curve + crack fill | Benchmarked on blurry/broken scans |
| OCR & Indic Script Check | Implemented (Latin tested; Devanagari detection ready) | OS Windows OCR / PyMuPDF / EasyOCR optional | Devanagari requires Indic OCR model/pack before claiming accuracy |
| Reliability / Quality Index | Experimental Indicator | 5-factor weighted heuristic (`0.35/0.20/0.15/0.15/0.15`) | Not calibrated as a probability; triggers human review |
| Explainable Review & Workflow | Implemented | `ExtractedFieldModel` + original value preservation + RBAC | Submitter blocked from self-approval |
| Grounded RAG Chat | Implemented | Tenant-filtered FAISS + BM25 + prompt-injection sanitizer | Refuses when evidence is missing |
| Smart Comparison | Implemented | `difflib` line/date/amount/table cell diff | Labeled as review assistance only |
| Excel (.xlsx) Export | Implemented | `xlsxwriter` multi-sheet workbook + duplicate/total flags | Single & batch export tested |
| PII Detection & Redaction | Implemented | Regex PII scan + OpenCV pixel burn + DB/PDF/vector scrub | Irreversibly scrubs underlying pixels & text |
| DPDP Deletion Lifecycle | Implemented | Multi-store delete (files + DB + FAISS + BM25 + audit) | Verified unretrievable after deletion |
| Billing & Usage Metering | Implemented (Local Simulation) | Usage counters + HMAC webhook handler + plan quotas | No live Razorpay keys embedded |

## 3. Scope Boundaries & Truthful Claims
- Quality / Reliability Index values are **heuristic quality indicators** intended to route uncertain documents to human review — not calibrated statistical probabilities.
- OCR accuracy depends on scan legibility; human review is preserved for all flagged fields and high-impact workflows.
- Hindi/Devanagari script detection (`[\u0900-\u097F]`) is implemented, while full Devanagari OCR accuracy requires installing an Indic OCR language pack (`tesseract-ocr-hin` in Docker or Windows Hindi OCR pack) and benchmarking on representative documents.
