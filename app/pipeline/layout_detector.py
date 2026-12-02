from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np
import cv2

class LayoutRegion:
    def __init__(self, region_type: str, bbox: List[float], confidence: float = 0.95, metadata: Optional[Dict[str, Any]] = None):
        self.region_type = region_type # TEXT, TABLE, IMAGE, HEADER, FOOTER
        self.bbox = bbox # [x1, y1, x2, y2]
        self.confidence = confidence
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.region_type,
            "bbox": self.bbox,
            "confidence": round(self.confidence, 3),
            "metadata": self.metadata
        }

class LayoutDetector:
    def __init__(self, yolo_model_path: Optional[str] = None):
        self.yolo_model_path = yolo_model_path
        self.yolo_model = None
        self._load_yolo_if_available()

    def _load_yolo_if_available(self):
        if self.yolo_model_path and Path(self.yolo_model_path).exists():
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(self.yolo_model_path)
            except Exception:
                self.yolo_model = None

    def detect_regions(self, image: np.ndarray, native_tables: Optional[List[Dict[str, Any]]] = None) -> List[LayoutRegion]:
        """Detects layout regions (TEXT, TABLE, IMAGE, HEADER, FOOTER), integrating native PDF tables."""
        if self.yolo_model is not None:
            try:
                return self._detect_yolo(image)
            except Exception:
                pass

        return self._detect_cv_layout(image, native_tables=native_tables)

    def _detect_yolo(self, image: np.ndarray) -> List[LayoutRegion]:
        results = self.yolo_model(image, verbose=False)[0]
        regions = []
        names = results.names
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            cls_name = names.get(cls_id, "text").upper()

            label_map = {
                "TEXT": "TEXT",
                "PARAGRAPH": "TEXT",
                "TABLE": "TABLE",
                "PICTURE": "IMAGE",
                "IMAGE": "IMAGE",
                "FIGURE": "IMAGE",
                "TITLE": "HEADER",
                "HEADER": "HEADER",
                "FOOTER": "FOOTER"
            }
            mapped_type = label_map.get(cls_name, "TEXT")
            regions.append(LayoutRegion(mapped_type, xyxy, confidence=conf))
        return regions

    def _detect_cv_layout(self, image: np.ndarray, native_tables: Optional[List[Dict[str, Any]]] = None) -> List[LayoutRegion]:
        """Advanced CV layout detector using grid morphology, color variance, and RLSA text grouping."""
        h, w = image.shape[:2]
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        regions: List[LayoutRegion] = []
        occupied_mask = np.zeros((h, w), dtype=np.uint8)

        # 1. Register Native PDF Tables first (Highest Precision)
        if native_tables:
            for n_tbl in native_tables:
                t_bbox = n_tbl["bbox"]
                x1, y1, x2, y2 = [int(v) for v in t_bbox]
                cv2.rectangle(occupied_mask, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 255, -1)
                regions.append(LayoutRegion("TABLE", t_bbox, confidence=0.99, metadata={"source": "native_pdf"}))

        # 2. Detect Tables via CV morphological line intersections if no native table registered for that area
        cv_tables = self._detect_tables_morphological(gray, w, h)
        for t_bbox, conf in cv_tables:
            x1, y1, x2, y2 = [int(v) for v in t_bbox]
            # Check if this area is already occupied by a native table
            sub_mask = occupied_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if np.mean(sub_mask) < 50:
                cv2.rectangle(occupied_mask, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 255, -1)
                regions.append(LayoutRegion("TABLE", t_bbox, confidence=conf, metadata={"detector": "morph_grid"}))

        # 3. Detect Images / Figures
        if len(image.shape) == 3:
            img_regions = self._detect_image_regions(image, occupied_mask, w, h)
            for i_bbox, conf in img_regions:
                x1, y1, x2, y2 = [int(v) for v in i_bbox]
                cv2.rectangle(occupied_mask, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 255, -1)
                regions.append(LayoutRegion("IMAGE", i_bbox, confidence=conf, metadata={"detector": "color_entropy"}))

        # 4. Detect Text Blocks with horizontal dilation (RLSA)
        text_regions = self._detect_text_blocks(gray, occupied_mask, w, h)
        for tb in text_regions:
            regions.append(tb)

        # Sort reading order: Top-to-bottom, left-to-right
        regions.sort(key=lambda r: (r.bbox[1] // 30, r.bbox[0]))
        return regions

    def _detect_tables_morphological(self, gray: np.ndarray, w: int, h: int) -> List[Tuple[List[float], float]]:
        """Detects tables by identifying rectangular grid frameworks."""
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )

        scale = max(15, w // 45)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (scale, 1))
        h_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel, iterations=1)

        v_scale = max(12, h // 55)
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_scale))
        v_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel, iterations=1)

        table_grid = cv2.add(h_lines, v_lines)
        table_grid = cv2.dilate(table_grid, cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4)), iterations=2)

        contours, _ = cv2.findContours(table_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tables = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            # Flexible criteria: table width at least 15% of page, height at least 30px
            if cw > w * 0.15 and ch > 30 and (cw * ch) < (w * h * 0.85):
                aspect = cw / float(ch)
                if 0.2 < aspect < 15.0:
                    tables.append(([float(x), float(y), float(x + cw), float(y + ch)], 0.92))
        return tables

    def _detect_image_regions(self, image: np.ndarray, occupied_mask: np.ndarray, w: int, h: int) -> List[Tuple[List[float], float]]:
        """Detects photographic or illustration regions with color variation."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        _, sat_thresh = cv2.threshold(sat, 40, 255, cv2.THRESH_BINARY)
        sat_thresh[occupied_mask > 0] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(sat_thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        images = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw > w * 0.12 and ch > 30 and (cw * ch) < (w * h * 0.6):
                images.append(([float(x), float(y), float(x + cw), float(y + ch)], 0.88))
        return images

    def _detect_text_blocks(self, gray: np.ndarray, occupied_mask: np.ndarray, w: int, h: int) -> List[LayoutRegion]:
        """Detects text regions using morphological connected component bounding."""
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 8
        )
        thresh[occupied_mask > 0] = 0

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        dilated = cv2.dilate(thresh, h_kernel, iterations=1)
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 6))
        dilated = cv2.dilate(dilated, v_kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        text_regions = []

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw > 15 and ch > 8 and (cw * ch) < (w * h * 0.7):
                region_type = "TEXT"
                if y < h * 0.12 and cw > w * 0.2:
                    region_type = "HEADER"
                elif y > h * 0.90:
                    region_type = "FOOTER"

                bbox = [float(x), float(y), float(x + cw), float(y + ch)]
                text_regions.append(LayoutRegion(region_type, bbox, confidence=0.90))

        return text_regions
