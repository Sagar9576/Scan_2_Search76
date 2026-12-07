import json
import logging
import time
import uuid
import copy
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional
from pathlib import Path
import cv2
import numpy as np

from app.config import settings
from app.pipeline.pdf_loader import PDFLoader, DocumentPage
from app.pipeline.preprocessor import ImagePreprocessor
from app.pipeline.layout_detector import LayoutDetector, LayoutRegion
from app.pipeline.ocr_engine import OCREngine, OCRLine
from app.pipeline.table_extractor import TableExtractor, ExtractedTable
from app.pipeline.kv_extractor import KeyValueExtractor, ExtractedKeyValue
from app.pipeline.reliability_analyzer import ReliabilityAnalyzer, ReliabilityReport
from app.pipeline.reprocessor import AdaptiveReprocessor
from app.pipeline.model_router import DocumentAIRouter
from app.pipeline.validator import DocumentValidator
from app.pipeline.classifier import DocumentClassifier
from app.pipeline.provider_adapter import ExtractionProviderRegistry

logger = logging.getLogger("scan2search.pipeline")

from app.database.connection import SessionLocal
from app.database.models import (
    DocumentModel,
    ExtractedFieldModel,
    PageModel,
    BlockModel,
    ProcessingJobModel,
    TableRecordModel,
    KeyValueModel,
    ReliabilityAuditModel,
)

class PipelineOrchestrator:
    def __init__(self):
        self.loader = PDFLoader(dpi=200)
        self.pdf_loader = self.loader
        self.preprocessor = ImagePreprocessor()
        self.layout_detector = LayoutDetector()
        self.ocr_engine = OCREngine(use_paddle=True)
        self.table_extractor = TableExtractor()
        self.kv_extractor = KeyValueExtractor()
        self.reliability_analyzer = ReliabilityAnalyzer()
        self.model_router = DocumentAIRouter()
        self.validator = DocumentValidator()
        self.classifier = DocumentClassifier()
        self.provider_registry = ExtractionProviderRegistry(self.ocr_engine)
        self.reprocessor = AdaptiveReprocessor(
            self.ocr_engine,
            self.table_extractor,
            self.kv_extractor,
            self.reliability_analyzer
        )

    @staticmethod
    def _rescale_bbox(bbox: Optional[List[float]], sx: float, sy: float) -> Optional[List[float]]:
        if not bbox or len(bbox) < 4:
            return bbox
        return [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]

    def _rescale_extractions(
        self,
        lines: List[OCRLine],
        tables: List[ExtractedTable],
        kvs: List[ExtractedKeyValue],
        sx: float,
        sy: float,
    ) -> None:
        if abs(sx - 1.0) < 1e-3 and abs(sy - 1.0) < 1e-3:
            return
        for l in lines:
            l.bbox = self._rescale_bbox(l.bbox, sx, sy)
            for wd in getattr(l, "words", []) or []:
                wd.bbox = self._rescale_bbox(wd.bbox, sx, sy)
        for t in tables:
            if t.bbox:
                t.bbox = self._rescale_bbox(t.bbox, sx, sy)
        for kv in kvs:
            kv.key_bbox = self._rescale_bbox(kv.key_bbox, sx, sy)
            kv.val_bbox = self._rescale_bbox(kv.val_bbox, sx, sy)

    def process_file(
        self,
        file_path: str,
        document_id: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        organisation_id: str = "org_public_demo",
        is_demo: bool = False,
        retention_mode: str = "standard",
    ) -> Dict[str, Any]:
        """Executes the full end-to-end document intelligence pipeline with tenant & field provenance."""
        start_time = time.time()
        doc_id = document_id or str(uuid.uuid4())
        file_path_obj = Path(file_path)

        # 1. PyMuPDF Loading (Extracts pages, text, and native tables)
        pages, doc_meta = self.loader.load(file_path)

        processed_pages = []
        overall_reliability_scores = []
        doc_was_reprocessed = False
        reprocess_count = 0
        all_reliability_audits = []
        detected_scripts_set = set()

        now_utc = datetime.now(timezone.utc)
        if retention_mode == "temporary":
            retention_exp = now_utc + timedelta(hours=settings.TEMP_MODE_HOURS)
        else:
            retention_exp = now_utc + timedelta(days=settings.DEFAULT_RETENTION_DAYS)

        db = SessionLocal()
        job_id = str(uuid.uuid4())
        try:
            doc_record = DocumentModel(
                id=doc_id,
                owner_user_id=owner_user_id,
                organisation_id=organisation_id,
                is_demo=is_demo,
                filename=file_path_obj.name,
                file_type=file_path_obj.suffix.upper().replace(".", ""),
                file_size=file_path_obj.stat().st_size if file_path_obj.exists() else 0,
                page_count=len(pages),
                overall_reliability="RELIABLE",
                reliability_score=1.0,
                was_reprocessed=False,
                reprocess_count=0,
                retention_mode=retention_mode,
                retention_expires_at=retention_exp,
                workflow_status="SUBMITTED",
            )
            db.add(doc_record)
            db.add(ProcessingJobModel(
                id=job_id,
                document_id=doc_id,
                organisation_id=organisation_id,
                status="RUNNING",
                stage="EXTRACTION",
                started_at=now_utc,
            ))
            db.commit()

            for page in pages:
                h, w = page.image.shape[:2]

                # Save raw original page image
                try:
                    if page.image is not None:
                        orig_path = Path(settings.UPLOAD_DIR) / f"{doc_id}_original_page_{page.page_number}.png"
                        cv2.imwrite(str(orig_path), page.image)
                except Exception:
                    pass

                # Stage 1: Inspect baseline raw image quality metrics
                t_ins = time.perf_counter()
                vis_metrics = self.preprocessor.compute_quality_metrics(page.image)
                raw_sharpness = vis_metrics["sharpness"]
                raw_contrast = vis_metrics["contrast"]
                inspect_ms = round((time.perf_counter() - t_ins) * 1000, 1)

                # Stage 2: Route page (PyMuPDF fast native vs 1-pass clean vs 3-iter pre-clear)
                route_decision = self.model_router.route_page(
                    native_blocks=page.native_blocks,
                    quality_metrics=vis_metrics,
                    has_native_tables=bool(page.native_tables),
                )

                # Stage 3: Clear image BEFORE data extraction (1 pass if crisp scan, 3 progressive iterations if blurry/noisy)
                t_clr = time.perf_counter()
                reprocess_actions: List[str] = [f"Router -> {route_decision.route_name} ({route_decision.reason})"]
                clear_meta: Dict[str, Any] = {"iterations_completed": 1, "stage_metrics": []}

                if route_decision.use_native_text:
                    # Crisp native digital PDF: preserve lossless sharp raster (deskew only if needed)
                    best_clean, _ = self.preprocessor.deskew(page.image)
                    if best_clean is None:
                        best_clean = page.image
                    extract_img = page.image
                    layout_regions = self.layout_detector.detect_regions(extract_img, native_tables=page.native_tables)
                    clear_ms = round((time.perf_counter() - t_clr) * 1000, 1)

                    t_ext = time.perf_counter()
                    ocr_lines = self.ocr_engine.extract_text_and_bboxes(extract_img, native_blocks=page.native_blocks)
                    table_bboxes = [r.bbox for r in layout_regions if r.region_type == "TABLE"]
                    extracted_tables = self.table_extractor.extract_tables(extract_img, table_bboxes, ocr_lines, native_tables=page.native_tables)
                    extracted_kvs = self.kv_extractor.extract_key_values(ocr_lines)
                    extract_ms = round((time.perf_counter() - t_ext) * 1000, 1)
                    was_page_reprocessed = False
                    post_vis = self.preprocessor.compute_quality_metrics(best_clean)
                else:
                    best_clean, clear_meta = self.preprocessor.clear_image_progressive(
                        page.image,
                        iterations=route_decision.clear_iterations,
                        preset="magic",
                    )
                    clear_ms = round((time.perf_counter() - t_clr) * 1000, 1)
                    reprocess_actions.append(
                        f"Pre-extraction image clearing ({clear_meta.get('iterations_completed', 1)} iteration(s)): "
                        f"sharpness {clear_meta.get('raw_sharpness', raw_sharpness)} -> {clear_meta.get('final_sharpness', raw_sharpness)}"
                    )

                    # Extract data directly FROM the cleared image
                    t_ext = time.perf_counter()
                    extract_img = best_clean
                    eh, ew = extract_img.shape[:2]
                    layout_regions = self.layout_detector.detect_regions(extract_img, native_tables=page.native_tables)
                    ocr_lines = self.ocr_engine.extract_text_and_bboxes(extract_img, native_blocks=None)
                    table_bboxes = [r.bbox for r in layout_regions if r.region_type == "TABLE"]
                    extracted_tables = self.table_extractor.extract_tables(extract_img, table_bboxes, ocr_lines, native_tables=page.native_tables)
                    extracted_kvs = self.kv_extractor.extract_key_values(ocr_lines)

                    # Map cleared image bounding boxes cleanly back to original (w, h) page coordinates
                    sx = w / max(1.0, float(ew))
                    sy = h / max(1.0, float(eh))
                    if abs(sx - 1.0) >= 1e-3 or abs(sy - 1.0) >= 1e-3:
                        for lr in layout_regions:
                            lr.bbox = self._rescale_bbox(lr.bbox, sx, sy)
                    self._rescale_extractions(ocr_lines, extracted_tables, extracted_kvs, sx, sy)
                    extract_ms = round((time.perf_counter() - t_ext) * 1000, 1)

                    was_page_reprocessed = clear_meta.get("iterations_completed", 1) > 1
                    if was_page_reprocessed:
                        doc_was_reprocessed = True
                        reprocess_count += clear_meta.get("iterations_completed", 3) - 1
                    post_vis = self.preprocessor.compute_quality_metrics(best_clean)

                # Stage 4: Validate schema/arithmetic & grade post-clearing 5-factor reliability
                t_val = time.perf_counter()
                validation_summary = self.validator.validate(ocr_lines, extracted_tables, extracted_kvs)
                reliability_report = self.reliability_analyzer.analyze(
                    ocr_lines=ocr_lines,
                    tables=extracted_tables,
                    layout_regions=layout_regions,
                    key_values=extracted_kvs,
                    visual_metrics=post_vis,
                    img_w=w,
                    img_h=h,
                )

                # Second-pass cross-check with alternate OCR backend ONLY if cleared scan still falls below target gate
                target_thresh = self.reliability_analyzer.threshold
                if (
                    not route_decision.use_native_text
                    and settings.ENABLE_REPROCESSING
                    and (reliability_report.composite_score < target_thresh or len(ocr_lines) < 3)
                ):
                    alt_lines = self.ocr_engine.extract_secondary_crosscheck(best_clean)
                    if alt_lines:
                        eh, ew = best_clean.shape[:2]
                        alt_tables = self.table_extractor.extract_tables(best_clean, [r.bbox for r in layout_regions if r.region_type == "TABLE"], alt_lines, native_tables=page.native_tables)
                        alt_kvs = self.kv_extractor.extract_key_values(alt_lines)
                        self._rescale_extractions(alt_lines, alt_tables, alt_kvs, w / max(1.0, float(ew)), h / max(1.0, float(eh)))
                        alt_rep = self.reliability_analyzer.analyze(alt_lines, alt_tables, layout_regions, alt_kvs, post_vis, img_w=w, img_h=h)
                        if alt_rep.composite_score > reliability_report.composite_score:
                            ocr_lines, extracted_tables, extracted_kvs, reliability_report = alt_lines, alt_tables, alt_kvs, alt_rep
                            validation_summary = self.validator.validate(ocr_lines, extracted_tables, extracted_kvs)
                            reprocess_actions.append("Secondary OCR cross-check improved extraction certainty.")

                for warn in validation_summary.get("warnings", []):
                    if warn not in reliability_report.uncertainty_reasons:
                        reliability_report.uncertainty_reasons.append(warn)
                validate_ms = round((time.perf_counter() - t_val) * 1000, 1)

                initial_score = reliability_report.composite_score
                enhanced_img = best_clean
                iteration_history = [{
                    "iteration": 1,
                    "stage_name": f"Pre-Clear ({clear_meta.get('iterations_completed', 1)}x) + {route_decision.ocr_strategy}",
                    "score": round(initial_score, 3),
                    "score_percentage": f"{round(initial_score * 100, 1)}%",
                    "delta_from_previous": "Cleared Before Extract",
                    "delta_percentage": 0.0,
                    "total_gain_percentage": 0.0,
                    "status": reliability_report.status,
                    "decision": route_decision.route_name,
                    "action_taken": route_decision.reason,
                    "factors": copy.deepcopy(reliability_report.factors),
                    "clear_stages": clear_meta.get("stage_metrics", []),
                }]
                reliability_report.iterations = iteration_history

                logger.info(json.dumps({
                    "event": "page_processed",
                    "document_id": doc_id,
                    "page": page.page_number,
                    "route": route_decision.route_name,
                    "clear_iterations": clear_meta.get("iterations_completed", 1),
                    "ocr_backend": self.ocr_engine.backend if not route_decision.use_native_text else "pymupdf_native",
                    "inspect_ms": inspect_ms,
                    "clear_ms": clear_ms,
                    "extract_ms": extract_ms,
                    "validate_ms": validate_ms,
                    "validation_passed": validation_summary.get("validation_passed", True),
                    "score": round(reliability_report.composite_score, 3),
                }))

                restoration_stats = self.preprocessor.compute_restoration_stats(page.image, best_clean)
                try:
                    clean_path = Path(settings.UPLOAD_DIR) / f"{doc_id}_clean_page_{page.page_number}.png"
                    clean_magic_path = Path(settings.UPLOAD_DIR) / f"{doc_id}_clean_magic_page_{page.page_number}.png"
                    default_path = Path(settings.UPLOAD_DIR) / f"{doc_id}_page_{page.page_number}.png"
                    cv2.imwrite(str(clean_path), best_clean)
                    cv2.imwrite(str(clean_magic_path), best_clean)
                    cv2.imwrite(str(default_path), best_clean)
                except Exception:
                    pass

                overall_reliability_scores.append(reliability_report.composite_score)

                # Persist Page to DB
                final_vis = self.preprocessor.compute_quality_metrics(enhanced_img) if hasattr(self.preprocessor, "compute_quality_metrics") else vis_metrics
                page_record = PageModel(
                    document_id=doc_id,
                    page_number=page.page_number,
                    width=w,
                    height=h,
                    sharpness_score=final_vis.get("sharpness", raw_sharpness),
                    contrast_score=final_vis.get("contrast", raw_contrast),
                    skew_angle=final_vis.get("skew_angle", 0.0),
                    reliability_score=reliability_report.composite_score,
                    status=reliability_report.status
                )
                db.add(page_record)
                db.commit()
                db.refresh(page_record)

                # Persist Blocks
                block_schemas = []
                for line in ocr_lines:
                    b_type = "TEXT"
                    for r in layout_regions:
                        if (r.bbox[0] <= line.bbox[0] <= r.bbox[2]) and (r.bbox[1] <= line.bbox[1] <= r.bbox[3]):
                            b_type = r.region_type
                            break

                    blk = BlockModel(
                        page_id=page_record.id,
                        block_type=b_type,
                        text=line.text,
                        confidence=line.confidence,
                        bbox_x1=line.bbox[0],
                        bbox_y1=line.bbox[1],
                        bbox_x2=line.bbox[2],
                        bbox_y2=line.bbox[3],
                        metadata_json={"words": [w.to_dict() for w in line.words]}
                    )
                    db.add(blk)
                    block_schemas.append({
                        "page_number": page.page_number,
                        "block_type": b_type,
                        "text": line.text,
                        "confidence": round(line.confidence, 3),
                        "bbox": {
                            "x1": round(line.bbox[0], 1),
                            "y1": round(line.bbox[1], 1),
                            "x2": round(line.bbox[2], 1),
                            "y2": round(line.bbox[3], 1)
                        }
                    })

                # Persist Tables
                table_schemas = []
                for t in extracted_tables:
                    trec = TableRecordModel(
                        page_id=page_record.id,
                        table_index=t.table_index,
                        row_count=t.row_count,
                        col_count=t.col_count,
                        markdown_content=t.markdown,
                        html_content=t.html,
                        grid_json=t.grid,
                        integrity_score=t.integrity_score,
                        bbox_json=t.bbox
                    )
                    db.add(trec)
                    table_schemas.append({
                        "page_number": page.page_number,
                        "table_index": t.table_index,
                        "row_count": t.row_count,
                        "col_count": t.col_count,
                        "markdown": t.markdown,
                        "html": t.html,
                        "grid": t.grid,
                        "integrity_score": round(t.integrity_score, 3),
                        "bbox": {
                            "x1": round(t.bbox[0], 1),
                            "y1": round(t.bbox[1], 1),
                            "x2": round(t.bbox[2], 1),
                            "y2": round(t.bbox[3], 1)
                        } if t.bbox else None
                    })

                # Persist Key-Value Pairs + Explainable ExtractedFieldModel entries
                for scr in self.ocr_engine.detect_scripts(ocr_lines):
                    detected_scripts_set.add(scr)

                kv_schemas = []
                for kv in extracted_kvs:
                    kvrec = KeyValueModel(
                        page_id=page_record.id,
                        key=kv.key,
                        value=kv.value,
                        confidence=kv.confidence,
                        relation_type=kv.relation_type,
                        bbox_json={"key_bbox": kv.key_bbox, "val_bbox": kv.val_bbox}
                    )
                    db.add(kvrec)

                    # Flag uncertain or missing/anomalous fields for human review
                    flag_reasons = []
                    if kv.confidence < 0.75:
                        flag_reasons.append(f"Low extraction confidence ({round(kv.confidence * 100)}%)")
                    if not (kv.value or "").strip():
                        flag_reasons.append("Missing extracted value")
                    if reliability_report.factors.get("visual_factor", 1.0) < 0.65:
                        flag_reasons.append("Weak source scan sharpness/contrast")
                    needs_rev = len(flag_reasons) > 0

                    ef = ExtractedFieldModel(
                        document_id=doc_id,
                        page_number=page.page_number,
                        field_name=kv.key,
                        original_value=kv.value,
                        field_value=kv.value,
                        confidence=round(kv.confidence, 3),
                        needs_review=needs_rev,
                        flag_reason="; ".join(flag_reasons) if flag_reasons else None,
                        bbox_json={"x1": round(kv.val_bbox[0], 1), "y1": round(kv.val_bbox[1], 1), "x2": round(kv.val_bbox[2], 1), "y2": round(kv.val_bbox[3], 1)},
                        review_status="PENDING" if needs_rev else "AUTO_EXTRACTED",
                    )
                    db.add(ef)
                    db.flush()

                    kv_schemas.append({
                        "field_id": ef.id,
                        "page_number": page.page_number,
                        "key": kv.key,
                        "value": kv.value,
                        "original_value": kv.value,
                        "confidence": round(kv.confidence, 3),
                        "needs_review": needs_rev,
                        "flag_reason": ef.flag_reason,
                        "review_status": ef.review_status,
                        "relation_type": kv.relation_type,
                        "bbox": {
                            "x1": round(kv.val_bbox[0], 1),
                            "y1": round(kv.val_bbox[1], 1),
                            "x2": round(kv.val_bbox[2], 1),
                            "y2": round(kv.val_bbox[3], 1)
                        }
                    })

                # Persist Reliability Audit Record
                audit = ReliabilityAuditModel(
                    document_id=doc_id,
                    page_number=page.page_number,
                    initial_score=initial_score,
                    final_score=reliability_report.composite_score,
                    status=reliability_report.status,
                    was_reprocessed=was_page_reprocessed,
                    ocr_factor=reliability_report.factors.get("ocr_factor", 0.0),
                    table_factor=reliability_report.factors.get("table_factor", 0.0),
                    layout_factor=reliability_report.factors.get("layout_factor", 0.0),
                    visual_factor=reliability_report.factors.get("visual_factor", 0.0),
                    kv_factor=reliability_report.factors.get("kv_factor", 0.0),
                    uncertainty_reasons=reliability_report.uncertainty_reasons,
                    reprocess_actions=reprocess_actions,
                    iteration_history=iteration_history
                )
                db.add(audit)
                db.commit()

                report_schema = {
                    "document_id": doc_id,
                    "page_number": page.page_number,
                    "status": reliability_report.status,
                    "initial_score": round(initial_score, 3),
                    "final_score": round(reliability_report.composite_score, 3),
                    "was_reprocessed": was_page_reprocessed,
                    "factors": reliability_report.factors,
                    "uncertainty_reasons": reliability_report.uncertainty_reasons,
                    "reprocess_actions": reprocess_actions,
                    "iterations": iteration_history
                }
                all_reliability_audits.append(report_schema)

                processed_pages.append({
                    "page_number": page.page_number,
                    "image_url": f"/api/v1/documents/{doc_id}/pages/{page.page_number}/image",
                    "original_image_url": f"/api/v1/documents/{doc_id}/pages/{page.page_number}/original-image",
                    "clean_image_url": f"/api/v1/documents/{doc_id}/pages/{page.page_number}/clean-image",
                    "width": w,
                    "height": h,
                    "raw_sharpness": restoration_stats["raw_sharpness"],
                    "clean_sharpness": restoration_stats["clean_sharpness"],
                    "sharpness_gain_pct": restoration_stats["sharpness_gain_pct"],
                    "paper_purity_pct": restoration_stats["paper_purity_pct"],
                    "sharpness_score": final_vis.get("sharpness", raw_sharpness),
                    "contrast_score": final_vis.get("contrast", raw_contrast),
                    "skew_angle": final_vis.get("skew_angle", 0.0),
                    "status": reliability_report.status,
                    "reliability_score": reliability_report.composite_score,
                    "blocks": block_schemas,
                    "tables": table_schemas,
                    "key_values": kv_schemas,
                    "reliability": report_schema
                })

            # Update Document summary record
            proc_duration = round((time.time() - start_time) * 1000, 2)
            mean_rel_score = float(sum(overall_reliability_scores) / max(1, len(overall_reliability_scores)))
            doc_status = "RELIABLE" if all(s >= self.reliability_analyzer.threshold for s in overall_reliability_scores) else "UNCERTAIN"

            doc_record.reliability_score = round(mean_rel_score, 3)
            doc_record.overall_reliability = doc_status
            doc_record.was_reprocessed = doc_was_reprocessed
            doc_record.reprocess_count = reprocess_count
            doc_record.processing_time_ms = proc_duration
            doc_record.detected_scripts = ", ".join(sorted(detected_scripts_set)) or "Latin"
            # Safety boundary: route uncertain, validation-flagged, or restored low-quality scans under strict gates for human review
            needs_human_gate = (
                doc_status != "RELIABLE"
                or mean_rel_score < self.reliability_analyzer.threshold
                or not validation_summary.get("validation_passed", True)
                or (doc_was_reprocessed and self.reliability_analyzer.threshold >= 0.85)
            )
            doc_record.workflow_status = "NEEDS_REVIEW" if needs_human_gate else "SUBMITTED"
            job_rec = db.query(ProcessingJobModel).filter(ProcessingJobModel.id == job_id).first()
            if job_rec:
                job_rec.status = "COMPLETED"
                job_rec.stage = "INDEXED"
                job_rec.completed_at = datetime.now(timezone.utc)
            db.commit()

            first_blk = processed_pages[0]["blocks"] if processed_pages else []
            first_kv = processed_pages[0]["key_values"] if processed_pages else []
            first_tbl = processed_pages[0]["tables"] if processed_pages else []
            doc_profile = self.classifier.classify_and_normalize(file_path_obj.name, first_blk, first_kv, first_tbl)

            return {
                "document_id": doc_id,
                "filename": file_path_obj.name,
                "file_type": file_path_obj.suffix.upper().replace(".", ""),
                "file_size": file_path_obj.stat().st_size if file_path_obj.exists() else 0,
                "page_count": len(pages),
                "document_type": doc_profile["doc_type"],
                "vendor_name": doc_profile["vendor_name"],
                "overall_reliability": doc_status,
                "reliability_score": round(mean_rel_score, 3),
                "was_reprocessed": doc_was_reprocessed,
                "reprocess_count": reprocess_count,
                "processing_time_ms": proc_duration,
                "workflow_status": doc_record.workflow_status,
                "retention_mode": doc_record.retention_mode,
                "detected_scripts": doc_record.detected_scripts,
                "is_demo": doc_record.is_demo,
                "clean_pdf_url": f"/api/v1/documents/{doc_id}/clean-pdf",
                "pages": processed_pages,
                "reliability_reports": all_reliability_audits,
                "iterations": all_reliability_audits[0]["iterations"] if all_reliability_audits else []
            }
        finally:
            db.close()
