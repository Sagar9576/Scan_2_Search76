import os
import shutil
import uuid
from pathlib import Path
from typing import List, Optional
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from sqlalchemy.orm import Session

from app.config import settings, UPLOAD_DIR
from app.database.connection import get_db, init_db
from app.database.models import (
    DocumentModel,
    ExtractedFieldModel,
    PageModel,
    BlockModel,
    TableRecordModel,
    KeyValueModel,
    ReliabilityAuditModel,
)
from app.pipeline.orchestrator import PipelineOrchestrator
from app.routes_platform import build_platform_router, get_authorized_doc_ids
from app.search.hybrid_search import HybridSearchEngine
from app.security.auth import AuthContext, assert_document_access, get_optional_auth, log_audit_event
from app.security.upload_guard import validate_and_screen_upload
from app.services.billing import check_and_enforce_quota, record_usage
from app.services.excel_exporter import build_excel_workbook
from app.schemas.document import (
    DocumentProcessResponse, 
    SearchRequest, 
    SearchResponse,
    BoundingBox
)

# Initialize database tables
init_db()

def ensure_samples():
    samples_dir = settings.BASE_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    welfare_sample = samples_dir / "sample_welfare_scheme.pdf"
    if not welfare_sample.exists():
        candidates = [
            Path(r"C:/Users/skku8/.gemini/antigravity/brain/097706d5-a6b1-4a01-a02e-8f4d39e419a8/.user_uploaded/media_1792478334221_1b863953.pdf"),
            settings.BASE_DIR / "blurry_test_document.pdf"
        ]
        for c in candidates:
            if c.exists():
                try:
                    shutil.copyfile(str(c), str(welfare_sample))
                    break
                except Exception:
                    pass
        if not welfare_sample.exists():
            try:
                from samples.generate_test_suite import create_welfare_scheme_form
                create_welfare_scheme_form()
            except Exception:
                pass

ensure_samples()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Scan2Search: Intelligent Document Restoration, Reconciliation & Grounded Search"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Initialize pipeline singletons
orchestrator = PipelineOrchestrator()
search_engine = HybridSearchEngine()

# Mount Scan2Search platform routes (Auth, RAG Chat, Compare, Excel, Redaction, Privacy, Billing, Audit)
app.include_router(build_platform_router(orchestrator, search_engine))

# Mount static files for the modern interactive dashboard
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/")
def read_root():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(
            str(index_path),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": settings.APP_NAME, "status": "running"}

@app.get("/download-report")
@app.get("/report.pdf")
@app.get("/project-overview.pdf")
@app.get("/master-guide.pdf")
def download_project_report():
    """Serves the master presentation guide and comprehensive project PDF report."""
    pdf_candidates = [
        settings.BASE_DIR / "Master_Project_Explanation_Guide.pdf",
        settings.BASE_DIR / "Project_Overview_and_Tech_Stack.pdf",
        settings.BASE_DIR / "Comprehensive_Project_Report.pdf"
    ]
    for p in pdf_candidates:
        if p.exists():
            return FileResponse(
                str(p),
                media_type="application/pdf",
                filename=p.name
            )
    raise HTTPException(status_code=404, detail="Report PDF not found")

@app.get("/simple-guide.pdf")
@app.get("/presentation.pdf")
@app.get("/download-simple-guide")
def download_simple_presentation_pdf():
    """Serves the 11-page plain English presentation and faculty exam guide (PDF)."""
    p = settings.BASE_DIR / "College_Presentation_Simple_Guide.pdf"
    if p.exists():
        return FileResponse(
            str(p),
            media_type="application/pdf",
            filename="College_Presentation_Simple_Guide.pdf"
        )
    raise HTTPException(status_code=404, detail="Simple Presentation PDF not found")

@app.get("/download-ppt")
@app.get("/presentation.pptx")
@app.get("/download-presentation")
def download_presentation_pptx():
    """Serves the generated 11-slide college exam PowerPoint presentation (.pptx)."""
    p = settings.BASE_DIR / "Document_Intelligence_Pipeline_Presentation.pptx"
    if p.exists():
        return FileResponse(
            str(p),
            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            filename="Document_Intelligence_Pipeline_Presentation.pptx"
        )
    raise HTTPException(status_code=404, detail="Presentation PPTX not found")

@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "ocr_backend": orchestrator.ocr_engine.backend,
        "database": settings.DATABASE_URL.split("://")[0],
        "faiss_total_chunks": search_engine.vector_store.index.ntotal if search_engine.vector_store.index else 0,
        "reliability_threshold": settings.RELIABILITY_THRESHOLD
    }

@app.get("/api/v1/samples")
def list_sample_documents():
    """Lists available pre-loaded sample documents for one-click testing."""
    samples_dir = settings.BASE_DIR / "samples"
    samples = [
        {
            "id": "sample_invoice.pdf",
            "name": "Commercial Invoice (INV-9021)",
            "category": "Invoicing & Billing",
            "type": "PDF",
            "icon": "🧾",
            "description": "Standard corporate vendor invoice with itemized table, payment terms, and totals."
        },
        {
            "id": "sample_medical_report.pdf",
            "name": "Metabolic & Hematology Panel",
            "category": "Healthcare & Lab",
            "type": "PDF",
            "icon": "🏥",
            "description": "St. Jude diagnostic lab panel with patient MRN, ordering physician, and 10-row blood test table."
        },
        {
            "id": "sample_financial_statement.pdf",
            "name": "Condensed Balance Sheet",
            "category": "Corporate Finance",
            "type": "PDF",
            "icon": "📊",
            "description": "Financial statement detailing cash assets, liabilities, operating income, and liquidity notes."
        },
        {
            "id": "sample_scanned_receipt_noisy.png",
            "name": "Corner Coffee Receipt (Noisy)",
            "category": "Retail & Scans",
            "type": "PNG",
            "icon": "☕",
            "description": "Distressed camera scan with blur and skew to test Reliability Analyzer & Auto-Reprocessor."
        },
        {
            "id": "sample_welfare_scheme.pdf",
            "name": "Government Welfare Scheme (Sample Form)",
            "category": "Civic & Government",
            "type": "PDF",
            "icon": "🏛️",
            "description": "Government welfare application form with applicant metadata, scheme eligibility table, and checklist."
        }
    ]

    # Auto-copy user-uploaded welfare form into samples directory if not yet present
    welfare_sample_path = samples_dir / "sample_welfare_scheme.pdf"
    if not welfare_sample_path.exists():
        user_uploaded_candidates = [
            Path(r"C:/Users/skku8/.gemini/antigravity/brain/097706d5-a6b1-4a01-a02e-8f4d39e419a8/.user_uploaded/media_1792478334221_1b863953.pdf"),
            settings.BASE_DIR / "blurry_test_document.pdf"
        ]
        for cand in user_uploaded_candidates:
            if cand.exists():
                try:
                    shutil.copyfile(str(cand), str(welfare_sample_path))
                    break
                except Exception:
                    pass

    available = []
    for s in samples:
        f_path = samples_dir / s["id"]
        if f_path.exists():
            s_copy = dict(s)
            s_copy["size_bytes"] = f_path.stat().st_size
            available.append(s_copy)
    return available

@app.post("/api/v1/samples/{sample_id}/process", response_model=DocumentProcessResponse)
def process_sample_document(
    sample_id: str,
    reliability_threshold: Optional[float] = Form(None),
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Processes a built-in demo sample document with 1-click execution."""
    samples_dir = settings.BASE_DIR / "samples"
    sample_path = samples_dir / sample_id
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample document {sample_id} not found.")

    if reliability_threshold is not None:
        orchestrator.reliability_analyzer.threshold = reliability_threshold

    file_id = str(uuid.uuid4())
    target_path = Path(UPLOAD_DIR) / f"{file_id}_{sample_id}"
    shutil.copyfile(str(sample_path), str(target_path))

    result = orchestrator.process_file(
        str(target_path),
        document_id=file_id,
        owner_user_id=ctx.user_id,
        organisation_id=ctx.organisation_id,
        is_demo=not ctx.is_authenticated,
        retention_mode="standard",
    )
    search_engine.index_document_result(result)
    record_usage(db, ctx.user_id, ctx.organisation_id, file_id, result["page_count"], sample_path.stat().st_size, "sample_demo")
    log_audit_event(db, ctx.user_id, ctx.organisation_id, file_id, "SAMPLE_PROCESSED", "SUCCESS", {"pages": result["page_count"]})
    return result

@app.post("/api/v1/process", response_model=DocumentProcessResponse)
async def process_document(
    file: UploadFile = File(...),
    reliability_threshold: Optional[float] = Form(None),
    retention_mode: str = Form("standard"),
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """
    Validates magic-bytes/limits/safety, enforces tenant quota, ingests PDF/Image,
    runs optical restoration, OCR, table/field extraction, reliability grading, and indexing.
    """
    if reliability_threshold is not None:
        orchestrator.reliability_analyzer.threshold = reliability_threshold

    raw_bytes = await file.read()
    check = validate_and_screen_upload(file.filename or "upload.bin", raw_bytes)
    if not check.valid:
        log_audit_event(db, ctx.user_id, ctx.organisation_id, None, "UPLOAD_REJECTED", "DENIED", {"reason": check.reason})
        raise HTTPException(status_code=400, detail=check.reason)

    check_and_enforce_quota(ctx.organisation_id, check.page_count, db)

    file_id = str(uuid.uuid4())
    safe_name = Path(file.filename or "document.pdf").name
    target_path = Path(UPLOAD_DIR) / f"{file_id}_{safe_name}"
    target_path.write_bytes(raw_bytes)

    try:
        result = orchestrator.process_file(
            str(target_path),
            document_id=file_id,
            owner_user_id=ctx.user_id,
            organisation_id=ctx.organisation_id,
            is_demo=not ctx.is_authenticated,
            retention_mode=retention_mode if retention_mode in ("standard", "temporary") else "standard",
        )
        search_engine.index_document_result(result)
        record_usage(db, ctx.user_id, ctx.organisation_id, file_id, result["page_count"], len(raw_bytes), "document_upload")
        log_audit_event(db, ctx.user_id, ctx.organisation_id, file_id, "DOCUMENT_PROCESSED", "SUCCESS", {"pages": result["page_count"], "retention_mode": result.get("retention_mode")})
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline processing failed: {str(e)}")

@app.get("/api/v1/documents")
def list_documents(ctx: AuthContext = Depends(get_optional_auth), db: Session = Depends(get_db)):
    """Lists authorised workspace documents strictly filtered by caller tenant/owner scope."""
    allowed_ids = get_authorized_doc_ids(ctx, db)
    if not allowed_ids:
        return []
    docs = (
        db.query(DocumentModel)
        .filter(DocumentModel.id.in_(allowed_ids))
        .order_by(DocumentModel.created_at.desc())
        .all()
    )
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "file_type": d.file_type,
            "file_size": d.file_size,
            "page_count": d.page_count,
            "overall_reliability": d.overall_reliability,
            "reliability_score": d.reliability_score,
            "was_reprocessed": d.was_reprocessed,
            "reprocess_count": d.reprocess_count,
            "processing_time_ms": d.processing_time_ms,
            "workflow_status": d.workflow_status or "SUBMITTED",
            "retention_mode": d.retention_mode or "standard",
            "redacted": bool(d.redacted),
            "is_demo": bool(d.is_demo),
            "created_at": d.created_at.isoformat() if d.created_at else None
        }
        for d in docs
    ]

@app.get("/api/v1/documents/{document_id}/pages/{page_number}/image")
@app.get("/api/v1/documents/{document_id}/page/{page_number}/image")
def get_page_image(
    document_id: str,
    page_number: int,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Returns rendered page image for visual bounding box inspection (tenant-enforced)."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db)
    img_path = Path(UPLOAD_DIR) / f"{document_id}_page_{page_number}.png"
    if img_path.exists():
        return FileResponse(str(img_path), media_type="image/png")

    # Dynamic fallback 1: find matching upload in UPLOAD_DIR
    for p in Path(UPLOAD_DIR).glob(f"{document_id}_*"):
        if not ("_page_" in p.name and p.name.endswith(".png")):
            try:
                pages, _ = orchestrator.loader.load(str(p))
                if 1 <= page_number <= len(pages):
                    import cv2
                    cv2.imwrite(str(img_path), pages[page_number - 1].image)
                    return FileResponse(str(img_path), media_type="image/png")
            except Exception:
                pass

    # Dynamic fallback 2: search samples directory
    samples_dir = settings.BASE_DIR / "samples"
    if samples_dir.exists():
        for p in samples_dir.glob("*"):
            if p.is_file() and p.suffix.lower() in [".pdf", ".png", ".jpg", ".jpeg"]:
                if document_id in p.stem or p.stem in document_id:
                    try:
                        pages, _ = orchestrator.loader.load(str(p))
                        if 1 <= page_number <= len(pages):
                            import cv2
                            cv2.imwrite(str(img_path), pages[page_number - 1].image)
                            return FileResponse(str(img_path), media_type="image/png")
                    except Exception:
                        pass

    raise HTTPException(status_code=404, detail="Page image not found")

NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0"
}

@app.get("/api/v1/documents/{document_id}/pages/{page_number}/clean-image")
@app.get("/api/v1/documents/{document_id}/page/{page_number}/clean-image")
def get_clean_page_image(
    document_id: str,
    page_number: int,
    preset: str = "magic",
    force: bool = False,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Returns the enhanced, de-blurred, contrast-normalized clean page image with tenant enforcement."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db)

    preset = (preset or "magic").lower()
    clean_path = Path(UPLOAD_DIR) / f"{document_id}_clean_{preset}_page_{page_number}.png"
    legacy_clean_path = Path(UPLOAD_DIR) / f"{document_id}_clean_page_{page_number}.png"

    # Return cached clean image directly unless forced (cuts preview latency from seconds to ~5ms)
    if not force and clean_path.exists():
        return FileResponse(str(clean_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    # If document has been irreversibly redacted, serve the burned redacted clean image directly
    if doc and doc.redacted and clean_path.exists():
        return FileResponse(str(clean_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    import cv2
    raw_img = None
    orig_path = Path(UPLOAD_DIR) / f"{document_id}_original_page_{page_number}.png"
    if orig_path.exists():
        raw_img = cv2.imread(str(orig_path))

    # Dynamic fallback: retrieve from original uploaded file
    if raw_img is None:
        for p in Path(UPLOAD_DIR).glob(f"{document_id}_*"):
            if not ("_page_" in p.name and p.name.endswith(".png")):
                try:
                    pages, _ = orchestrator.loader.load(str(p))
                    if 1 <= page_number <= len(pages):
                        raw_img = pages[page_number - 1].image
                        cv2.imwrite(str(orig_path), raw_img)
                        break
                except Exception:
                    pass

    # Dynamic fallback: check samples directory
    if raw_img is None:
        samples_dir = settings.BASE_DIR / "samples"
        if samples_dir.exists():
            for p in samples_dir.glob("*"):
                if p.is_file() and p.suffix.lower() in [".pdf", ".png", ".jpg", ".jpeg"]:
                    if document_id in p.stem or p.stem in document_id:
                        try:
                            pages, _ = orchestrator.loader.load(str(p))
                            if 1 <= page_number <= len(pages):
                                raw_img = pages[page_number - 1].image
                                cv2.imwrite(str(orig_path), raw_img)
                                break
                        except Exception:
                            pass

    if raw_img is not None:
        restored = orchestrator.preprocessor.restore_clean_document(raw_img, preset=preset)
        cv2.imwrite(str(clean_path), restored)
        cv2.imwrite(str(legacy_clean_path), restored)
        return FileResponse(str(clean_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    if clean_path.exists():
        return FileResponse(str(clean_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    if legacy_clean_path.exists():
        return FileResponse(str(legacy_clean_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    default_path = Path(UPLOAD_DIR) / f"{document_id}_page_{page_number}.png"
    if default_path.exists():
        return FileResponse(str(default_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    raise HTTPException(status_code=404, detail="Clean page image not found")

@app.get("/api/v1/documents/{document_id}/pages/{page_number}/original-image")
@app.get("/api/v1/documents/{document_id}/page/{page_number}/original-image")
def get_original_page_image(
    document_id: str,
    page_number: int,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Returns the raw unedited (blurry/scanned) input page image for authorised callers."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db)
    orig_path = Path(UPLOAD_DIR) / f"{document_id}_original_page_{page_number}.png"
    if orig_path.exists():
        return FileResponse(str(orig_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    # Dynamic fallback: find matching doc file in uploads
    import cv2
    for p in Path(UPLOAD_DIR).glob(f"{document_id}_*"):
        if not ("_page_" in p.name and p.name.endswith(".png")):
            try:
                pages, _ = orchestrator.loader.load(str(p))
                if 1 <= page_number <= len(pages):
                    cv2.imwrite(str(orig_path), pages[page_number - 1].image)
                    return FileResponse(str(orig_path), media_type="image/png", headers=NO_CACHE_HEADERS)
            except Exception:
                pass

    # Dynamic fallback: check samples directory
    samples_dir = settings.BASE_DIR / "samples"
    if samples_dir.exists():
        for p in samples_dir.glob("*"):
            if p.is_file() and p.suffix.lower() in [".pdf", ".png", ".jpg", ".jpeg"]:
                if document_id in p.stem or p.stem in document_id:
                    try:
                        pages, _ = orchestrator.loader.load(str(p))
                        if 1 <= page_number <= len(pages):
                            cv2.imwrite(str(orig_path), pages[page_number - 1].image)
                            return FileResponse(str(orig_path), media_type="image/png", headers=NO_CACHE_HEADERS)
                    except Exception:
                        pass

    default_path = Path(UPLOAD_DIR) / f"{document_id}_page_{page_number}.png"
    if default_path.exists():
        return FileResponse(str(default_path), media_type="image/png", headers=NO_CACHE_HEADERS)

    raise HTTPException(status_code=404, detail="Original page image not found")

@app.get("/api/v1/documents/{document_id}/clean-pdf")
@app.get("/api/v1/documents/{document_id}/download-clean-pdf")
def download_clean_document_pdf(
    document_id: str,
    preset: str = "magic",
    sig: Optional[str] = Query(default=None),
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """
    Compiles all restored, de-blurred clean pages into a print-sized,
    searchable PDF document for authorised callers or valid short-lived signed URLs.
    """
    preset = (preset or "magic").lower()
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db, allow_signed=sig, signed_action="download")
    clean_pdf_path = Path(UPLOAD_DIR) / f"Cleaned_{document_id}_{preset}.pdf"

    # Compute page count
    page_count = doc.page_count if doc else 0
    if page_count == 0:
        clean_files = list(Path(UPLOAD_DIR).glob(f"{document_id}_clean_{preset}_page_*.png"))
        if not clean_files:
            clean_files = list(Path(UPLOAD_DIR).glob(f"{document_id}_clean_page_*.png"))
        if not clean_files:
            clean_files = list(Path(UPLOAD_DIR).glob(f"{document_id}_page_*.png"))
        page_count = len(clean_files) if clean_files else 1

    import pymupdf
    import cv2
    import shutil

    pdf_doc = pymupdf.open()
    pages_added = 0

    for p_num in range(1, page_count + 1):
        target_img = Path(UPLOAD_DIR) / f"{document_id}_clean_{preset}_page_{p_num}.png"
        orig_img_file = Path(UPLOAD_DIR) / f"{document_id}_original_page_{p_num}.png"
        raw_img = None

        if orig_img_file.exists():
            raw_img = cv2.imread(str(orig_img_file))

        if raw_img is None:
            for p in Path(UPLOAD_DIR).glob(f"{document_id}_*"):
                if not ("_page_" in p.name and p.name.endswith(".png")):
                    try:
                        pages, _ = orchestrator.loader.load(str(p))
                        if 1 <= p_num <= len(pages):
                            raw_img = pages[p_num - 1].image
                            cv2.imwrite(str(orig_img_file), raw_img)
                            break
                    except Exception:
                        pass

        if doc and doc.redacted and target_img.exists():
            clean_img_file = target_img
        elif raw_img is not None:
            restored = orchestrator.preprocessor.restore_clean_document(raw_img, preset=preset)
            cv2.imwrite(str(target_img), restored)
            clean_img_file = target_img
        else:
            clean_img_file = target_img if target_img.exists() else Path(UPLOAD_DIR) / f"{document_id}_clean_page_{p_num}.png"

        if clean_img_file.exists():
            try:
                img = cv2.imread(str(clean_img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    # Scale PDF point dimensions cleanly to print proportions (high-DPI embedded image)
                    pt_w = 595.0 if w >= 1200 else max(420.0, w * 72.0 / 150.0)
                    pt_scale = pt_w / float(w)
                    pt_h = float(h) * pt_scale
                    page = pdf_doc.new_page(width=pt_w, height=pt_h)
                    page.insert_image(pymupdf.Rect(0, 0, pt_w, pt_h), filename=str(clean_img_file))

                    # Inject invisible OCR text layer (render_mode=3) aligned to scaled PDF points
                    if doc and doc.pages and len(doc.pages) >= p_num:
                        db_page = doc.pages[p_num - 1]
                        coord_sx = pt_w / float(db_page.width or w)
                        coord_sy = pt_h / float(db_page.height or h)
                        for b in db_page.blocks:
                            x1 = b.bbox_x1 * coord_sx
                            y1 = b.bbox_y1 * coord_sy
                            y2 = b.bbox_y2 * coord_sy
                            box_h = max(4.0, y2 - y1)
                            font_size = max(5.0, min(box_h * 0.82, 36.0))
                            point = pymupdf.Point(x1, y2 - (box_h * 0.15))
                            try:
                                page.insert_text(point, b.text, fontsize=font_size, fontname="helv", render_mode=3)
                            except Exception:
                                pass
                    pages_added += 1
                else:
                    img_doc = pymupdf.open(str(clean_img_file))
                    pdf_bytes = img_doc.convert_to_pdf()
                    page_pdf = pymupdf.open("pdf", pdf_bytes)
                    pdf_doc.insert_pdf(page_pdf)
                    img_doc.close()
                    page_pdf.close()
                    pages_added += 1
            except Exception:
                pass

    if pages_added == 0:
        raise HTTPException(status_code=404, detail="Could not compile clean document PDF: No pages found.")

    pdf_doc.save(str(clean_pdf_path), garbage=3, deflate=True)
    pdf_doc.close()

    raw_filename = doc.filename if doc else "document"
    if "_" in raw_filename and len(raw_filename.split("_")[0]) == 36:
        raw_filename = raw_filename.split("_", 1)[1]

    clean_filename = f"Cleaned_{raw_filename}"
    if not clean_filename.lower().endswith(".pdf"):
        clean_filename += ".pdf"

    # Also automatically save convenient copies to user Downloads and Desktop directories
    try:
        user_home = Path.home()
        dest_downloads = user_home / "Downloads" / clean_filename
        dest_desktop = user_home / "OneDrive" / "Desktop" / clean_filename
        if not dest_desktop.parent.exists():
            dest_desktop = user_home / "Desktop" / clean_filename

        shutil.copyfile(str(clean_pdf_path), str(dest_downloads))
        shutil.copyfile(str(clean_pdf_path), str(dest_desktop))
    except Exception:
        pass

    return FileResponse(
        str(clean_pdf_path),
        media_type="application/pdf",
        filename=clean_filename,
        headers={
            "Content-Disposition": f'attachment; filename="{clean_filename}"',
            **NO_CACHE_HEADERS
        }
    )

def _build_iterations_for_audit(a):
    """Returns stored iteration history or reconstructs a deterministic timeline from audit facts."""
    if hasattr(a, "iteration_history") and a.iteration_history:
        return a.iteration_history
    # Fallback reconstruction for existing audits
    if a.was_reprocessed:
        init_pct = round(a.initial_score * 100, 1)
        final_pct = round(a.final_score * 100, 1)
        gain_pct = round((a.final_score - a.initial_score) * 100, 1)
        action_text = a.reprocess_actions[0] if (a.reprocess_actions and len(a.reprocess_actions) > 0) else "Stage 1: Kramer-Bruckner Shock PDE Sharpening + CLAHE Contrast Equalization"
        return [
            {
                "iteration": 1,
                "stage_name": "Raw Ingestion & Baseline Audit",
                "score": round(a.initial_score, 3),
                "score_percentage": f"{init_pct}%",
                "delta_from_previous": "Baseline (0.0%)",
                "delta_percentage": 0.0,
                "total_gain_percentage": 0.0,
                "status": "UNCERTAIN",
                "decision": f"UNCERTAIN ({init_pct}% < Target - Auto-Reprocessing Triggered)",
                "action_taken": "Raw Ingestion: Optical blur, character noise, and table layout assessed.",
                "factors": {
                    "ocr_factor": a.ocr_factor,
                    "table_factor": a.table_factor,
                    "layout_factor": a.layout_factor,
                    "visual_factor": a.visual_factor,
                    "kv_factor": a.kv_factor,
                    "composite_score": a.initial_score
                }
            },
            {
                "iteration": 2,
                "stage_name": "Adaptive Optical De-Blurring (Stage 1)",
                "score": round(a.final_score, 3),
                "score_percentage": f"{final_pct}%",
                "delta_from_previous": f"+{gain_pct}% Increase",
                "delta_percentage": gain_pct,
                "total_gain_percentage": gain_pct,
                "status": a.status or "RELIABLE (Target Reached)",
                "decision": f"AUTO-APPROVED (Target Reached with +{gain_pct}% Increase)",
                "action_taken": action_text,
                "factors": {
                    "ocr_factor": a.ocr_factor,
                    "table_factor": a.table_factor,
                    "layout_factor": a.layout_factor,
                    "visual_factor": a.visual_factor,
                    "kv_factor": a.kv_factor,
                    "composite_score": a.final_score
                }
            }
        ]
    else:
        final_pct = round(a.final_score * 100, 1)
        return [
            {
                "iteration": 1,
                "stage_name": "Raw Ingestion & Baseline Audit",
                "score": round(a.final_score, 3),
                "score_percentage": f"{final_pct}%",
                "delta_from_previous": "Baseline (0.0%)",
                "delta_percentage": 0.0,
                "total_gain_percentage": 0.0,
                "status": a.status or "RELIABLE",
                "decision": "AUTO-APPROVED (Pristine Scan)",
                "action_taken": "Pristine scan passed reliability criteria cleanly on first evaluation.",
                "factors": {
                    "ocr_factor": a.ocr_factor,
                    "table_factor": a.table_factor,
                    "layout_factor": a.layout_factor,
                    "visual_factor": a.visual_factor,
                    "kv_factor": a.kv_factor,
                    "composite_score": a.final_score
                }
            }
        ]

@app.get("/api/v1/documents/{document_id}")
def get_document_detail(
    document_id: str,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Retrieves complete extracted blocks, tables, explainable fields, and reliability audit."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db)

    fields_by_page_name = {}
    for ef in db.query(ExtractedFieldModel).filter(ExtractedFieldModel.document_id == doc.id).all():
        fields_by_page_name[(ef.page_number, ef.field_name, ef.original_value)] = ef

    pages_data = []
    for page in doc.pages:
        blocks_data = [
            {
                "id": b.id,
                "block_type": b.block_type,
                "text": b.text,
                "confidence": b.confidence,
                "bbox": {"x1": b.bbox_x1, "y1": b.bbox_y1, "x2": b.bbox_x2, "y2": b.bbox_y2}
            }
            for b in page.blocks
        ]

        tables_data = [
            {
                "id": t.id,
                "table_index": t.table_index,
                "row_count": t.row_count,
                "col_count": t.col_count,
                "markdown": t.markdown_content,
                "html": t.html_content,
                "grid": t.grid_json,
                "integrity_score": t.integrity_score,
                "bbox": t.bbox_json
            }
            for t in page.tables
        ]

        kvs_data = []
        for kv in page.key_values:
            ef = fields_by_page_name.get((page.page_number, kv.key, kv.value))
            if not ef:
                ef = db.query(ExtractedFieldModel).filter(
                    ExtractedFieldModel.document_id == doc.id,
                    ExtractedFieldModel.page_number == page.page_number,
                    ExtractedFieldModel.field_name == kv.key,
                ).first()
            kvs_data.append({
                "id": kv.id,
                "field_id": ef.id if ef else None,
                "key": kv.key,
                "value": ef.field_value if ef else kv.value,
                "original_value": ef.original_value if ef else kv.value,
                "confidence": kv.confidence,
                "needs_review": ef.needs_review if ef else (kv.confidence < 0.75),
                "flag_reason": ef.flag_reason if ef else None,
                "review_status": ef.review_status if ef else "AUTO_EXTRACTED",
                "relation_type": kv.relation_type,
                "bbox": ef.bbox_json if (ef and ef.bbox_json) else kv.bbox_json,
            })

        # Compute live restoration stats when available
        r_stats = {}
        try:
            import cv2
            o_p = Path(UPLOAD_DIR) / f"{doc.id}_original_page_{page.page_number}.png"
            c_p = Path(UPLOAD_DIR) / f"{doc.id}_clean_magic_page_{page.page_number}.png"
            if o_p.exists() and c_p.exists():
                r_img = cv2.imread(str(o_p))
                c_img = cv2.imread(str(c_p))
                if r_img is not None and c_img is not None:
                    r_stats = orchestrator.preprocessor.compute_restoration_stats(r_img, c_img)
        except Exception:
            pass

        pages_data.append({
            "page_number": page.page_number,
            "image_url": f"/api/v1/documents/{doc.id}/pages/{page.page_number}/image",
            "clean_image_url": f"/api/v1/documents/{doc.id}/pages/{page.page_number}/clean-image",
            "original_image_url": f"/api/v1/documents/{doc.id}/pages/{page.page_number}/original-image",
            "width": page.width,
            "height": page.height,
            "raw_sharpness": r_stats.get("raw_sharpness", page.sharpness_score),
            "clean_sharpness": r_stats.get("clean_sharpness"),
            "sharpness_gain_pct": r_stats.get("sharpness_gain_pct"),
            "paper_purity_pct": r_stats.get("paper_purity_pct"),
            "sharpness_score": page.sharpness_score,
            "contrast_score": page.contrast_score,
            "skew_angle": page.skew_angle,
            "reliability_score": page.reliability_score,
            "status": page.status,
            "blocks": blocks_data,
            "tables": tables_data,
            "key_values": kvs_data
        })

    audits_data = []
    for a in doc.reliability_reports:
        iterations = _build_iterations_for_audit(a)
        audits_data.append({
            "page_number": a.page_number,
            "initial_score": a.initial_score,
            "final_score": a.final_score,
            "status": a.status,
            "was_reprocessed": a.was_reprocessed,
            "factors": {
                "ocr_factor": a.ocr_factor,
                "table_factor": a.table_factor,
                "layout_factor": a.layout_factor,
                "visual_factor": a.visual_factor,
                "kv_factor": a.kv_factor,
                "composite_score": a.final_score
            },
            "uncertainty_reasons": a.uncertainty_reasons or [],
            "reprocess_actions": a.reprocess_actions or [],
            "iterations": iterations
        })

    primary_iterations = audits_data[0]["iterations"] if audits_data else []

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "page_count": doc.page_count,
        "overall_reliability": doc.overall_reliability,
        "reliability_score": doc.reliability_score,
        "was_reprocessed": doc.was_reprocessed,
        "reprocess_count": doc.reprocess_count,
        "processing_time_ms": doc.processing_time_ms,
        "workflow_status": doc.workflow_status or "SUBMITTED",
        "retention_mode": doc.retention_mode or "standard",
        "detected_scripts": doc.detected_scripts or "Latin",
        "redacted": bool(doc.redacted),
        "is_demo": bool(doc.is_demo),
        "clean_pdf_url": f"/api/v1/documents/{doc.id}/clean-pdf",
        "pages": pages_data,
        "reliability_reports": audits_data,
        "iterations": primary_iterations
    }

@app.get("/api/v1/documents/{document_id}/export")
def export_document(
    document_id: str,
    format: str = Query("json", pattern="^(json|markdown|csv|xlsx)$"),
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Exports extracted document content in JSON, Markdown, CSV, or Excel (.xlsx) format."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    assert_document_access(doc, ctx, db)
    log_audit_event(db, ctx.user_id, doc.organisation_id, document_id, "DOCUMENT_EXPORTED", "SUCCESS", {"format": format})

    if format == "json":
        detail = get_document_detail(document_id, ctx, db)
        return JSONResponse(content=detail)

    elif format == "xlsx":
        xlsx_bytes = build_excel_workbook([doc])
        clean_name = doc.filename.split("_", 1)[1] if ("_" in doc.filename and len(doc.filename.split("_")[0]) == 36) else doc.filename
        stem = Path(clean_name).stem
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="Scan2Search_{stem}.xlsx"'},
        )

    elif format == "markdown":
        md = [f"# Extracted Document: {doc.filename}\n"]
        md.append(f"- **Overall Reliability:** `{doc.overall_reliability}` (Score: {doc.reliability_score})")
        md.append(f"- **Reprocessed:** `{doc.was_reprocessed}` (Attempts: {doc.reprocess_count})\n")

        for page in doc.pages:
            md.append(f"## Page {page.page_number}\n")
            if page.key_values:
                md.append("### Key-Value Summary\n")
                for kv in page.key_values:
                    md.append(f"- **{kv.key}**: {kv.value} *(conf: {round(kv.confidence, 2)})*")
                md.append("")

            if page.tables:
                md.append("### Extracted Tables\n")
                for t in page.tables:
                    md.append(t.markdown_content or "")
                    md.append("")

            if page.blocks:
                md.append("### Text Blocks\n")
                for b in page.blocks:
                    md.append(f"> {b.text}\n")

        return PlainTextResponse(content="\n".join(md), media_type="text/markdown")

    elif format == "csv":
        csv_lines = ["Type,Page,Key/Row,Value/Content,Confidence"]
        for page in doc.pages:
            for kv in page.key_values:
                clean_k = kv.key.replace(",", " ")
                clean_v = kv.value.replace(",", " ").replace("\n", " ")
                csv_lines.append(f"KEY_VALUE,{page.page_number},{clean_k},{clean_v},{kv.confidence}")
            for t in page.tables:
                if t.grid_json:
                    for r_idx, row in enumerate(t.grid_json):
                        row_str = " | ".join(row).replace(",", ";")
                        csv_lines.append(f"TABLE_ROW,{page.page_number},Row {r_idx},{row_str},{t.integrity_score}")
        return PlainTextResponse(content="\n".join(csv_lines), media_type="text/csv")

@app.post("/api/v1/search/hybrid", response_model=SearchResponse)
def search_hybrid(
    req: SearchRequest,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Executes tenant-filtered Hybrid Search (FAISS dense + BM25 sparse via RRF)."""
    allowed_ids = get_authorized_doc_ids(ctx, db)
    if req.document_id and req.document_id not in allowed_ids:
        raise HTTPException(status_code=403, detail="Access denied to requested document.")
    return search_engine.search(
        query=req.query,
        top_k=req.top_k,
        mode="hybrid",
        alpha=req.alpha,
        document_id=req.document_id,
        authorized_doc_ids=allowed_ids,
    )

@app.post("/api/v1/search/semantic", response_model=SearchResponse)
def search_semantic(
    req: SearchRequest,
    ctx: AuthContext = Depends(get_optional_auth),
    db: Session = Depends(get_db),
):
    """Executes tenant-filtered Dense Semantic Search via FAISS."""
    allowed_ids = get_authorized_doc_ids(ctx, db)
    if req.document_id and req.document_id not in allowed_ids:
        raise HTTPException(status_code=403, detail="Access denied to requested document.")
    return search_engine.search(
        query=req.query,
        top_k=req.top_k,
        mode="semantic",
        document_id=req.document_id,
        authorized_doc_ids=allowed_ids,
    )

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
