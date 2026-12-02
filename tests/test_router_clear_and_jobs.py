import time
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.model_router import DocumentAIRouter
from app.pipeline.preprocessor import ImagePreprocessor
from app.pipeline.validator import DocumentValidator
from app.pipeline.kv_extractor import ExtractedKeyValue


def test_model_router_decisions():
    router = DocumentAIRouter()

    # 1. Crisp digital PDF with complete selectable text -> PyMuPDF fast route
    r1 = router.route_page(
        native_blocks=[
            {"text": "COMMERCIAL INVOICE INV-9021"},
            {"text": "Vendor: Acme Supply Ltd · Total: $1,250.00"},
        ],
        quality_metrics={"sharpness": 240.0, "contrast": 55.0, "skew_angle": 0.0, "illumination_ratio": 0.8},
    )
    assert r1.route_name == "pymupdf_native_fast"
    assert r1.use_native_text is True

    # 2. Sharp non-blurry scanned image -> 1-pass clear BEFORE extraction
    r2 = router.route_page(
        native_blocks=[],
        quality_metrics={"sharpness": 210.0, "contrast": 52.0, "skew_angle": 0.4, "illumination_ratio": 0.75},
    )
    assert r2.route_name == "clean_scan_clear_then_extract"
    assert r2.clear_iterations == 1
    assert r2.use_native_text is False

    # 3. Blurry / degraded scan -> 3-iteration progressive clear BEFORE extraction
    r3 = router.route_page(
        native_blocks=[],
        quality_metrics={"sharpness": 24.5, "contrast": 28.0, "skew_angle": 2.4, "illumination_ratio": 0.30},
    )
    assert r3.route_name == "degraded_3iter_clear_extract"
    assert r3.clear_iterations == 3
    assert r3.use_native_text is False


def test_3_iteration_progressive_clearing():
    import cv2

    prep = ImagePreprocessor()
    canvas = np.full((300, 600, 3), 235, dtype=np.uint8)
    cv2.putText(canvas, "INVOICE #4021 TOTAL $850.00", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (45, 45, 45), 2)
    blurry = cv2.GaussianBlur(canvas, (7, 7), 1.8)

    cleared, meta = prep.clear_image_progressive(blurry, iterations=3)
    assert cleared is not None
    assert meta["iterations_completed"] == 3
    assert len(meta["stage_metrics"]) == 3
    assert meta["final_sharpness"] > meta["raw_sharpness"]


def test_validator_catches_arithmetic_mismatch():
    v = DocumentValidator()
    kvs = [
        ExtractedKeyValue(key="Subtotal", value="$100.00", confidence=0.95, key_bbox=[0, 0, 10, 10], val_bbox=[20, 0, 40, 10]),
        ExtractedKeyValue(key="Tax", value="$10.00", confidence=0.95, key_bbox=[0, 20, 10, 30], val_bbox=[20, 20, 40, 30]),
        ExtractedKeyValue(key="Total", value="$150.00", confidence=0.95, key_bbox=[0, 40, 10, 50], val_bbox=[20, 40, 40, 50]),
    ]
    res = v.validate([], [], kvs)
    assert res["validation_passed"] is False
    assert any("Arithmetic check mismatch" in w for w in res["warnings"])


def test_async_job_queue_endpoint():
    with TestClient(app) as client:
        with open("samples/sample_invoice.pdf", "rb") as f:
            resp = client.post(
                "/api/v1/jobs/process",
                files={"file": ("sample_invoice.pdf", f, "application/pdf")},
                data={"reliability_threshold": "0.75"},
            )
        assert resp.status_code == 202
        payload = resp.json()
        assert payload["status"] == "QUEUED"
        job_id = payload["job_id"]

        status_res = client.get(f"/api/v1/jobs/{job_id}")
        assert status_res.status_code == 200
        job_data = status_res.json()
        assert job_data["document_id"] == payload["document_id"]
        assert job_data["status"] in ("QUEUED", "RUNNING", "COMPLETED")
