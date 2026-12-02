# 📄 Intelligent Multi-Modal Document Processing & Hybrid Search Pipeline

An end-to-end production document intelligence system designed for automated ingestion, computer-vision preprocessing, layout detection, table extraction, OCR, **novel Reliability Analysis with adaptive re-processing**, vector database indexing, and semantic hybrid search.

---

## 🏛️ Architecture Pipeline

```
PDF / IMAGE
     │
     ▼
  PyMuPDF (High-DPI Page Rendering & Native Coordinates)
     │
     ▼
 OpenCV Preprocessing (Deskew, Denoise, CLAHE, Adaptive Binarization)
     │
     ▼
 YOLO / Layout Region Detection (TEXT, TABLE, IMAGE, HEADER, FOOTER)
     │
┌─────────────┼─────────────┐
▼             ▼             ▼
TEXT        TABLE         IMAGE
│             │             │
▼             ▼             ▼
PaddleOCR  Table Transformer Image Asset
│             │             & Metadata
▼             ▼
Text+BBoxes Rows/Cols/Cells
│             │
└──────┬──────┘
       ▼
 Key-Value & Table Extraction
       │
       ▼
┌────────────────────────────────────────────────────────┐
│               Reliability Analyzer                     │
│                 (YOUR RESEARCH)                        │
│                                                        │
│ Multi-Factor Scoring:                                  │
│ - OCR Token Confidence Metric                          │
│ - Table Structural Integrity (Grid & Cell Continuity)  │
│ - Layout Geometry & Overlap Monotonicity               │
│ - Image Quality (Laplacian Sharpness, Contrast)        │
│ - Key-Value Semantic Completeness                      │
└──────────────────────────┬─────────────────────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
        Reliable                     Uncertain
   (Score >= Threshold)         (Score < Threshold)
             │                           │
             │                    Re-Processing Loop
             │                    (Adaptive Filtering,
             │                     Sharpening, CLAHE,
             │                     Re-OCR / Table Retry)
             │                           │
             └─────────────┬─────────────┘
                           ▼
                    Structured Data
              (JSON / Markdown / Tables)
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
        PostgreSQL /             Sentence Transformer
          SQLite                         │
      (Relational &                      ▼
      Audit Trail)                     FAISS
                                  (Dense Embeddings)
                                         │
                                         ▼
                                 Semantic / Hybrid
                                      Search
                                 (FAISS + BM25 + RRF)
                                         │
                                         ▼
                                      FastAPI
                              (REST API + Modern UI)
```

---

## 🔬 Core Research: Multi-Factor Reliability Analyzer & Re-Processing Loop

The system features a research-grade uncertainty quantification engine that calculates a composite reliability index $R \in [0.0, 1.0]$ across 5 orthogonal dimensions:

$$R = w_1 S_{\text{ocr}} + w_2 S_{\text{table}} + w_3 S_{\text{layout}} + w_4 S_{\text{visual}} + w_5 S_{\text{kv}}$$

1. **OCR Token Confidence ($S_{\text{ocr}}$)**:
   $$\mu_{\text{conf}} \cdot (1 - \text{low\_conf\_ratio})^{0.5} \cdot (1 - \text{noise\_ratio})$$
   Measures token-level confidence and penalizes clusters of OCR errors or character noise.

2. **Table Structural Integrity ($S_{\text{table}}$)**:
   Measures grid continuity, row/column alignment regularity, header presence, and filled cell ratio.

3. **Layout Monotonicity & Coherence ($S_{\text{layout}}$)**:
   Calculates Intersection-over-Union (IoU) between bounding boxes to penalize unexpected overlaps and enforce reading flow.

4. **Visual Quality Index ($S_{\text{visual}}$)**:
   $$\min(1.0, \frac{\text{Var}(\text{Laplacian})}{80.0}) \times 0.45 + \min(1.0, \frac{\sigma_{\text{contrast}}}{45.0}) \times 0.35 + e^{-|\theta_{\text{skew}}| / 5.0} \times 0.20$$
   Quantifies blur/defocus, illumination variance, and page skew.

5. **Key-Value Completeness ($S_{\text{kv}}$)**:
   Validates spatial proximity alignment and regex pattern validity for resolved entity pairs.

### Adaptive Re-Processing Feedback Loop
When $R < \tau_{\text{threshold}}$ (default `0.75`), the document is gated into the automated **Re-Processing Loop**:
- Blur flagged $\rightarrow$ Applies Unsharp Mask sharpening kernel $(3 \times 3, \text{weight } 1.6)$.
- Low contrast flagged $\rightarrow$ Applies multi-tile CLAHE histogram equalization.
- Skew flagged $\rightarrow$ Executes secondary fine-angle Hough transform rotation.
- Table grid irregularity $\rightarrow$ Morphological line dilation re-extraction.
- Re-scores quality and commits audit trail.

---

## 🚀 Quick Start Guide

### 1. Installation

```bash
# Clone or unzip repository
cd intelligent-doc-pipeline

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Application

```bash
# Launch FastAPI server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then visit:
- **Interactive UI Dashboard**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Documentation (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 3. Docker Deployment (PostgreSQL + API)

```bash
docker-compose up --build
```

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/process` | Upload PDF/image and run full pipeline with reliability gating |
| `GET` | `/api/v1/documents` | List all processed documents & summary metrics |
| `GET` | `/api/v1/documents/{id}` | Get structured blocks, tables, KV pairs, and reliability report |
| `GET` | `/api/v1/documents/{id}/export?format=json\|markdown\|csv` | Export document structured data |
| `POST` | `/api/v1/search/hybrid` | Hybrid Search (FAISS dense + BM25 sparse + Reciprocal Rank Fusion) |
| `POST` | `/api/v1/search/semantic` | Purely dense vector similarity search via FAISS |
| `GET` | `/api/v1/health` | System status, database type, and index stats |

---

## 🔎 Hybrid Search & Reciprocal Rank Fusion (RRF)

Combines dense vector similarity (FAISS cosine distance) with sparse keyword matching (BM25) using reciprocal rank fusion:

$$\text{RRF\_Score}(d) = \frac{\alpha}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1 - \alpha}{60 + \text{rank}_{\text{sparse}}(d)}$$

Where $\alpha \in [0.0, 1.0]$ is the configurable weight balancing semantic exploration vs exact keyword matching.
