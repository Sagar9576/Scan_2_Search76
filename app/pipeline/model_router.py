from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class PageRouteDecision:
    """
    Document AI Model Router decision matching the Technology Stack Upgrade Guide:
    - pymupdf_native_fast: Digital PDF with complete selectable text -> PyMuPDF direct extraction + light clean preview
    - clean_scan_clear_then_extract: Non-blurry scan -> 1-pass optical normalization -> Neural OCR/table extraction after clearing
    - degraded_3iter_clear_extract: Blurry, noisy, low-contrast or skewed scan -> 3-iteration progressive image clearing -> Neural OCR/table extraction after clearing
    """
    route_name: str
    quality_profile: str
    clear_iterations: int
    ocr_strategy: str
    use_native_text: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route_name": self.route_name,
            "quality_profile": self.quality_profile,
            "clear_iterations": self.clear_iterations,
            "ocr_strategy": self.ocr_strategy,
            "use_native_text": self.use_native_text,
            "reason": self.reason,
        }


class DocumentAIRouter:
    """
    Inspects page metadata and OpenCV quality metrics to route each page to the
    fastest accurate clearing and extraction strategy before OCR/parsing executes.
    """

    def __init__(
        self,
        blur_sharpness_threshold: float = 135.0,
        min_contrast_threshold: float = 36.0,
        max_clean_skew_deg: float = 1.8,
        min_illumination_ratio: float = 0.35,
    ):
        self.blur_sharpness_threshold = blur_sharpness_threshold
        self.min_contrast_threshold = min_contrast_threshold
        self.max_clean_skew_deg = max_clean_skew_deg
        self.min_illumination_ratio = min_illumination_ratio

    def is_blurry_or_degraded(self, quality_metrics: Dict[str, float]) -> bool:
        sharpness = float(quality_metrics.get("sharpness", 0.0))
        contrast = float(quality_metrics.get("contrast", 0.0))
        skew = abs(float(quality_metrics.get("skew_angle", 0.0)))
        illum = float(quality_metrics.get("illumination_ratio", 1.0))

        return (
            sharpness < self.blur_sharpness_threshold
            or (contrast < self.min_contrast_threshold and sharpness < 180.0)
            or skew >= self.max_clean_skew_deg
            or illum < self.min_illumination_ratio
        )

    def route_page(
        self,
        native_blocks: Optional[List[Dict[str, Any]]],
        quality_metrics: Dict[str, float],
        has_native_tables: bool = False,
    ) -> PageRouteDecision:
        native_chars = sum(len((b.get("text") or "").strip()) for b in (native_blocks or []))
        has_rich_native_text = bool(native_blocks and len(native_blocks) >= 2 and native_chars >= 40)
        is_degraded = self.is_blurry_or_degraded(quality_metrics)
        sharpness = float(quality_metrics.get("sharpness", 0.0))

        # Route 1: Digitally generated PDF with complete usable selectable text -> PyMuPDF native fast path
        if has_rich_native_text and sharpness >= 85.0:
            return PageRouteDecision(
                route_name="pymupdf_native_fast",
                quality_profile="crisp_digital_pdf",
                clear_iterations=1,
                ocr_strategy="pymupdf_native",
                use_native_text=True,
                reason=f"Selectable native PDF text ({native_chars} chars, sharpness={sharpness:.1f}); extracting natively via PyMuPDF.",
            )

        # Route 2: Blurry, noisy, low-contrast, or skewed page (including scanned PDFs) -> 3-iteration clear BEFORE extraction
        if is_degraded or not has_rich_native_text:
            if is_degraded:
                return PageRouteDecision(
                    route_name="degraded_3iter_clear_extract",
                    quality_profile="blurry_or_degraded",
                    clear_iterations=3,
                    ocr_strategy="rapidocr_ppocr_onnx",
                    use_native_text=False,
                    reason=(
                        f"Degraded scan quality detected (sharpness={sharpness:.1f}, "
                        f"contrast={quality_metrics.get('contrast', 0):.1f}, skew={quality_metrics.get('skew_angle', 0):.1f}°); "
                        "executing 3-iteration optical clearing prior to OCR/table extraction."
                    ),
                )

            # Route 3: Non-blurry image scan -> 1-pass clean normalization BEFORE extraction
            return PageRouteDecision(
                route_name="clean_scan_clear_then_extract",
                quality_profile="clean_scan",
                clear_iterations=1,
                ocr_strategy="rapidocr_ppocr_onnx",
                use_native_text=False,
                reason=(
                    f"Sharp non-blurry image scan (sharpness={sharpness:.1f}); "
                    "clearing background/contrast once prior to neural OCR extraction."
                ),
            )

        # Fallback: rich native text on slightly degraded raster overlay -> still clear 3 iterations if blurry image, preserve native text if complete
        return PageRouteDecision(
            route_name="pymupdf_native_fast",
            quality_profile="hybrid_digital_pdf",
            clear_iterations=3 if is_degraded else 1,
            ocr_strategy="pymupdf_native",
            use_native_text=True,
            reason="Hybrid digital PDF with complete native text layer and optical preview restoration.",
        )
