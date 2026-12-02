import math
from typing import List, Dict, Any, Tuple
import numpy as np

from app.config import settings
from app.pipeline.ocr_engine import OCRLine
from app.pipeline.table_extractor import ExtractedTable
from app.pipeline.kv_extractor import ExtractedKeyValue
from app.pipeline.layout_detector import LayoutRegion

class ReliabilityReport:
    def __init__(
        self,
        composite_score: float,
        status: str, # RELIABLE or UNCERTAIN
        factors: Dict[str, float],
        uncertainty_reasons: List[str],
        recommended_actions: List[str],
        iterations: List[Dict[str, Any]] = None
    ):
        self.composite_score = round(composite_score, 3)
        self.status = status
        self.factors = {k: round(v, 3) for k, v in factors.items()}
        self.uncertainty_reasons = uncertainty_reasons
        self.recommended_actions = recommended_actions
        self.iterations = iterations or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "composite_score": self.composite_score,
            "status": self.status,
            "factors": self.factors,
            "uncertainty_reasons": self.uncertainty_reasons,
            "recommended_actions": self.recommended_actions,
            "iterations": self.iterations
        }

class ReliabilityAnalyzer:
    """
    Core Research Module: Multi-Factor Uncertainty Quantification & Reliability Analysis.
    Evaluates extraction confidence across 5 orthogonal dimensions:
      1. OCR Token Confidence (S_ocr)
      2. Table Structural Integrity (S_table)
      3. Layout Geometry & Spatial Monotonicity (S_layout)
      4. Visual Sharpness & Contrast (S_visual)
      5. Key-Value Semantic Completeness (S_kv)
    """

    def __init__(
        self,
        threshold: float = None,
        min_ocr_conf: float = None,
        min_sharpness: float = None,
        max_skew: float = None
    ):
        self.threshold = threshold or settings.RELIABILITY_THRESHOLD
        self.min_ocr_conf = min_ocr_conf or settings.MIN_OCR_CONFIDENCE
        self.min_sharpness = min_sharpness or settings.MIN_SHARPNESS_LAPLACIAN
        self.max_skew = max_skew or settings.MAX_SKEW_ANGLE

        self.w_ocr = settings.WEIGHT_OCR
        self.w_table = settings.WEIGHT_TABLE
        self.w_layout = settings.WEIGHT_LAYOUT
        self.w_visual = settings.WEIGHT_VISUAL
        self.w_kv = settings.WEIGHT_KV

    def analyze(
        self,
        ocr_lines: List[OCRLine],
        tables: List[ExtractedTable],
        layout_regions: List[LayoutRegion],
        key_values: List[ExtractedKeyValue],
        visual_metrics: Dict[str, float],
        img_w: int,
        img_h: int
    ) -> ReliabilityReport:
        uncertainty_reasons = []
        recommended_actions = []

        # 1. Visual Image Quality (S_visual) - Primary optical foundation
        s_visual, visual_reasons, visual_action = self._compute_visual_factor(visual_metrics)
        uncertainty_reasons.extend(visual_reasons)
        if visual_action:
            recommended_actions.append(visual_action)

        # 2. OCR Confidence Factor (S_ocr)
        s_ocr, ocr_reasons = self._compute_ocr_factor(ocr_lines)
        uncertainty_reasons.extend(ocr_reasons)
        if s_ocr < self.min_ocr_conf:
            recommended_actions.append("APPLY_CONTRAST_ENHANCEMENT_AND_REOCR")

        # 3. Table Structural Integrity (S_table)
        s_table, table_reasons = self._compute_table_factor(tables, s_ocr, s_visual)
        uncertainty_reasons.extend(table_reasons)
        if s_table < settings.MIN_TABLE_INTEGRITY and len(tables) > 0:
            recommended_actions.append("DILATE_GRID_LINES_AND_REEXTRACT_TABLE")

        # 4. Layout Coherence & Monotonicity (S_layout)
        s_layout, layout_reasons = self._compute_layout_factor(layout_regions, img_w, img_h)
        uncertainty_reasons.extend(layout_reasons)

        # 5. Key-Value Completeness (S_kv)
        s_kv, kv_reasons = self._compute_kv_factor(key_values, s_ocr, s_visual)
        uncertainty_reasons.extend(kv_reasons)

        # Composite Reliability Index calculation
        # Dynamically balance weights based on active content presence
        has_tables = len(tables) > 0 or any(r.region_type == "TABLE" for r in layout_regions)
        has_kvs = len(key_values) > 0

        w_tab = self.w_table if has_tables else 0.05
        w_k = self.w_kv if has_kvs else 0.05
        w_lay = self.w_layout
        w_vis = self.w_visual + (0.15 if not has_tables else 0.0) # Blur dominates when no tables
        w_oc = self.w_ocr + (0.10 if not has_kvs else 0.0)

        total_w = w_tab + w_k + w_lay + w_vis + w_oc
        norm_tab = w_tab / total_w
        norm_k = w_k / total_w
        norm_lay = w_lay / total_w
        norm_vis = w_vis / total_w
        norm_oc = w_oc / total_w

        composite_score = (
            (norm_oc * s_ocr) +
            (norm_tab * s_table) +
            (norm_lay * s_layout) +
            (norm_vis * s_visual) +
            (norm_k * s_kv)
        )

        # Strict Quality Interlock: If image is blurry or OCR confidence is poor, cap the composite score!
        if s_visual < 0.60:
            # Defocus/motion blur prevents full trust
            composite_score = min(composite_score, 0.64)
            if "Document image blur detected" not in " ".join(uncertainty_reasons):
                uncertainty_reasons.append("Severe optical blur: stroke gradients lack high-frequency edge energy")
        elif s_ocr < self.min_ocr_conf:
            composite_score = min(composite_score, 0.68)
            if "OCR character certainty is low" not in " ".join(uncertainty_reasons):
                uncertainty_reasons.append(f"Low overall OCR certainty (score: {round(s_ocr, 2)} < {self.min_ocr_conf})")

        composite_score = max(0.0, min(1.0, composite_score))

        # Gating Decision: Reliable vs Uncertain
        status = "RELIABLE" if composite_score >= self.threshold else "UNCERTAIN"

        factors = {
            "ocr_factor": s_ocr,
            "table_factor": s_table,
            "layout_factor": s_layout,
            "visual_factor": s_visual,
            "kv_factor": s_kv,
            "composite_score": composite_score
        }

        return ReliabilityReport(
            composite_score=composite_score,
            status=status,
            factors=factors,
            uncertainty_reasons=uncertainty_reasons,
            recommended_actions=recommended_actions
        )

    def _compute_ocr_factor(self, ocr_lines: List[OCRLine]) -> Tuple[float, List[str]]:
        reasons = []
        if not ocr_lines:
            return 0.10, ["No text detected by OCR engine"]

        confidences = [l.confidence for l in ocr_lines]
        avg_conf = float(np.mean(confidences))
        low_conf_count = sum(1 for c in confidences if c < self.min_ocr_conf)
        low_conf_ratio = low_conf_count / max(1, len(confidences))

        # Check character noise (e.g. unprintable or garbled symbols)
        total_chars = sum(len(l.text) for l in ocr_lines)
        garbled_chars = sum(len([ch for ch in l.text if not (ch.isalnum() or ch in " ,.-/$%()[]:;!?\n\r_#@|&*+=<>'\"~")]) for l in ocr_lines)
        noise_ratio = garbled_chars / max(1, total_chars)

        score = avg_conf * (1.0 - (low_conf_ratio * 0.4)) * (1.0 - (noise_ratio * 0.5))
        score = max(0.0, min(1.0, score))

        if low_conf_ratio > 0.25:
            reasons.append(f"High ratio of low-confidence OCR lines ({round(low_conf_ratio*100, 1)}% below {self.min_ocr_conf})")
        if noise_ratio > 0.08:
            reasons.append(f"Significant OCR character noise detected ({round(noise_ratio*100, 1)}% irregular characters)")

        return score, reasons

    def _compute_table_factor(self, tables: List[ExtractedTable], s_ocr: float, s_visual: float) -> Tuple[float, List[str]]:
        reasons = []
        if not tables:
            # If no tables exist on page, inherit visual-optical clarity baseline
            return max(0.60, min(1.0, (s_ocr + s_visual) / 2.0)), []

        scores = [t.integrity_score for t in tables]
        avg_integrity = float(np.mean(scores))

        for idx, t in enumerate(tables):
            if t.integrity_score < settings.MIN_TABLE_INTEGRITY:
                reasons.append(f"Table {idx+1} exhibits low structural integrity ({round(t.integrity_score, 2)}): incomplete grid or empty cells")

        return avg_integrity, reasons

    def _compute_layout_factor(self, regions: List[LayoutRegion], w: int, h: int) -> Tuple[float, List[str]]:
        reasons = []
        if len(regions) <= 1:
            return 1.0, []

        # Check bounding box overlaps between non-table text blocks
        overlap_penalty = 0.0
        n = len(regions)
        overlap_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                r1 = regions[i].bbox
                r2 = regions[j].bbox
                # Compute IoU intersection
                ix1 = max(r1[0], r2[0])
                iy1 = max(r1[1], r2[1])
                ix2 = min(r1[2], r2[2])
                iy2 = min(r1[3], r2[3])

                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    r1_area = (r1[2] - r1[0]) * (r1[3] - r1[1])
                    r2_area = (r2[2] - r2[0]) * (r2[3] - r2[1])
                    union_area = (r1_area + r2_area) - inter_area
                    if union_area > 0 and (inter_area / union_area) > 0.35:
                        overlap_count += 1

        if overlap_count > 0:
            overlap_penalty = min(0.35, overlap_count * 0.08)
            reasons.append(f"Detected {overlap_count} overlapping layout regions violating spatial monotonicity")

        score = max(0.5, 1.0 - overlap_penalty)
        return score, reasons

    def _compute_visual_factor(self, metrics: Dict[str, float]) -> Tuple[float, List[str], str]:
        reasons = []
        action = ""
        sharpness = metrics.get("sharpness", 120.0)
        contrast = metrics.get("contrast", 60.0)
        skew = abs(metrics.get("skew_angle", 0.0))

        # Sharpness score (variance of Laplacian scaled against minimum threshold)
        s_sharp = min(1.0, sharpness / max(1.0, self.min_sharpness))
        if sharpness < self.min_sharpness:
            reasons.append(f"Document image blur detected: Laplacian variance {round(sharpness, 1)} < {self.min_sharpness}")
            action = "APPLY_UNSHARP_MASK_SHARPENING"

        # Contrast score
        s_contrast = min(1.0, contrast / 45.0)
        if contrast < 35.0:
            reasons.append(f"Document contrast is weak (intensity std dev: {round(contrast, 1)})")
            if not action:
                action = "APPLY_CLAHE_CONTRAST_ENHANCEMENT"

        # Skew score
        s_skew = max(0.0, 1.0 - (skew / max(1.0, self.max_skew * 2.0)))
        if skew > self.max_skew:
            reasons.append(f"Significant page skew detected ({round(skew, 1)} deg > threshold {self.max_skew} deg)")
            action = "APPLY_SECONDARY_DESKEW"

        score = (s_sharp * 0.50) + (s_contrast * 0.35) + (s_skew * 0.15)
        score = max(0.0, min(1.0, score))
        return score, reasons, action

    def _compute_kv_factor(self, key_values: List[ExtractedKeyValue], s_ocr: float, s_visual: float) -> Tuple[float, List[str]]:
        reasons = []
        if not key_values:
            return max(0.60, min(0.95, (s_ocr + s_visual) / 2.0)), []

        confidences = [kv.confidence for kv in key_values]
        avg_conf = float(np.mean(confidences))
        low_kv = sum(1 for c in confidences if c < 0.7)

        if low_kv > 0:
            reasons.append(f"{low_kv} extracted key-value pairs have low spatial alignment confidence")

        score = max(0.4, avg_conf)
        return score, reasons
