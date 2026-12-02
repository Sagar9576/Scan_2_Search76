from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2

from app.pipeline.ocr_engine import OCRLine

class TableCell:
    def __init__(self, row_idx: int, col_idx: int, text: str, bbox: List[float], confidence: float = 1.0):
        self.row_idx = row_idx
        self.col_idx = col_idx
        self.text = text.strip()
        self.bbox = bbox
        self.confidence = float(confidence)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "row": self.row_idx,
            "col": self.col_idx,
            "text": self.text,
            "bbox": [round(c, 1) for c in self.bbox],
            "confidence": round(self.confidence, 3)
        }

class ExtractedTable:
    def __init__(
        self,
        table_index: int,
        bbox: List[float],
        grid: List[List[str]],
        cells: List[TableCell],
        integrity_score: float
    ):
        self.table_index = table_index
        self.bbox = bbox
        self.grid = grid
        self.cells = cells
        self.row_count = len(grid)
        self.col_count = len(grid[0]) if grid else 0
        self.integrity_score = integrity_score
        self.markdown = self._generate_markdown()
        self.html = self._generate_html()

    def _generate_markdown(self) -> str:
        if not self.grid or not self.grid[0]:
            return ""
        lines = []
        # Header row
        header = "| " + " | ".join(cell.replace("\n", " ").strip() for cell in self.grid[0]) + " |"
        separator = "| " + " | ".join("---" for _ in self.grid[0]) + " |"
        lines.append(header)
        lines.append(separator)
        # Data rows
        for row in self.grid[1:]:
            line = "| " + " | ".join(cell.replace("\n", " ").strip() for cell in row) + " |"
            lines.append(line)
        return "\n".join(lines)

    def _generate_html(self) -> str:
        if not self.grid:
            return ""
        html = ["<table border='1' class='extracted-table'>"]
        if len(self.grid) > 0:
            html.append("  <thead><tr>")
            for c in self.grid[0]:
                html.append(f"    <th>{c}</th>")
            html.append("  </tr></thead>")
        html.append("  <tbody>")
        for row in self.grid[1:]:
            html.append("    <tr>")
            for c in row:
                html.append(f"      <td>{c}</td>")
            html.append("    </tr>")
        html.append("  </tbody>")
        html.append("</table>")
        return "\n".join(html)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "table_index": self.table_index,
            "bbox": [round(c, 1) for c in self.bbox],
            "row_count": self.row_count,
            "col_count": self.col_count,
            "integrity_score": round(self.integrity_score, 3),
            "markdown": self.markdown,
            "html": self.html,
            "grid": self.grid,
            "cells": [c.to_dict() for c in self.cells]
        }

class TableExtractor:
    def __init__(self, use_tatr: bool = False):
        self.use_tatr = use_tatr
        self.tatr_model = None

    def extract_tables(
        self,
        image: np.ndarray,
        table_bboxes: List[List[float]],
        ocr_lines: List[OCRLine],
        native_tables: Optional[List[Dict[str, Any]]] = None
    ) -> List[ExtractedTable]:
        """Extracts tabular structures (rows, columns, cells) with native and computer-vision fusion."""
        extracted_tables = []
        registered_areas = []

        # 1. Process Native PDF Tables first (Highest Fidelity)
        if native_tables:
            for idx, n_tbl in enumerate(native_tables):
                grid = self._prune_grid(n_tbl.get("grid", []))
                bbox = n_tbl.get("bbox", [0, 0, 0, 0])
                if grid and len(grid) > 0 and len(grid[0]) > 0:
                    cells = []
                    r_count = len(grid)
                    c_count = len(grid[0])
                    for r_i in range(r_count):
                        for c_i in range(c_count):
                            cells.append(TableCell(
                                row_idx=r_i,
                                col_idx=c_i,
                                text=grid[r_i][c_i],
                                bbox=bbox,
                                confidence=0.99
                            ))

                    filled = sum(1 for row in grid for c in row if c)
                    total = max(1, r_count * c_count)
                    integrity = min(1.0, (filled / total) * 0.7 + 0.3)

                    extracted_tables.append(ExtractedTable(
                        table_index=idx,
                        bbox=bbox,
                        grid=grid,
                        cells=cells,
                        integrity_score=integrity
                    ))
                    registered_areas.append(bbox)

        # 2. Process CV detected table regions (skipped if high-fidelity native PDF tables already captured the page structure unless strong non-overlapping grid)
        for bbox in table_bboxes:
            if self._is_overlapping_any(bbox, registered_areas):
                continue

            t = self._extract_single_table(image, bbox, ocr_lines, len(extracted_tables))
            if t is not None:
                if native_tables and t.integrity_score < 0.72:
                    continue
                extracted_tables.append(t)
                registered_areas.append(bbox)

        # 3. Fallback: If no tables were detected yet, scan the full page for potential tables
        if len(extracted_tables) == 0:
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)
            h_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w//30), 1)))
            v_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h//40))))
            grid_map = cv2.add(h_lines, v_lines)
            contours, _ = cv2.findContours(grid_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw > w * 0.2 and ch > 40:
                    fb_bbox = [float(x), float(y), float(x + cw), float(y + ch)]
                    t = self._extract_single_table(image, fb_bbox, ocr_lines, len(extracted_tables))
                    if t is not None:
                        extracted_tables.append(t)

        # Sort tables cleanly in visual reading sequence (top -> bottom, left -> right) and renumber
        extracted_tables.sort(key=lambda tbl: (tbl.bbox[1] if tbl.bbox else 0.0, tbl.bbox[0] if tbl.bbox else 0.0))
        for seq_idx, tbl in enumerate(extracted_tables):
            tbl.table_index = seq_idx

        return extracted_tables

    @staticmethod
    def _prune_grid(grid: List[List[str]]) -> List[List[str]]:
        if not grid:
            return []
        non_empty_rows = [[str(c or "").strip() for c in row] for row in grid if any(str(c or "").strip() for c in row)]
        if not non_empty_rows:
            return []
        max_cols = max(len(r) for r in non_empty_rows)
        active_cols = [
            ci for ci in range(max_cols)
            if any(ci < len(r) and r[ci] for r in non_empty_rows)
        ]
        if not active_cols:
            return []
        return [[r[ci] if ci < len(r) else "" for ci in active_cols] for r in non_empty_rows]

    def _is_overlapping_any(self, bbox: List[float], registered: List[List[float]]) -> bool:
        bx1, by1, bx2, by2 = bbox
        for rx1, ry1, rx2, ry2 in registered:
            ix1 = max(bx1, rx1)
            iy1 = max(by1, ry1)
            ix2 = min(bx2, rx2)
            iy2 = min(by2, ry2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                b_area = (bx2 - bx1) * (by2 - by1)
                if b_area > 0 and (inter / b_area) > 0.4:
                    return True
        return False

    def _extract_single_table(
        self,
        image: np.ndarray,
        table_bbox: List[float],
        ocr_lines: List[OCRLine],
        table_idx: int
    ) -> Optional[ExtractedTable]:
        x1, y1, x2, y2 = [int(v) for v in table_bbox]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        table_lines = []
        for l in ocr_lines:
            lx1, ly1, lx2, ly2 = l.bbox
            cx, cy = (lx1 + lx2) / 2, (ly1 + ly2) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                table_lines.append(l)

        table_crop = image[y1:y2, x1:x2]
        crop_h, crop_w = table_crop.shape[:2]
        gray = cv2.cvtColor(table_crop, cv2.COLOR_BGR2GRAY) if len(table_crop.shape) == 3 else table_crop.copy()

        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)

        h_len = max(15, crop_w // 25)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
        h_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)

        v_len = max(10, crop_h // 30)
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
        v_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)

        row_bounds = self._find_line_boundaries(h_lines, axis=0, max_dim=crop_h)
        col_bounds = self._find_line_boundaries(v_lines, axis=1, max_dim=crop_w)

        if len(row_bounds) < 2 and len(table_lines) > 0:
            row_bounds = self._infer_row_boundaries(table_lines, y1, crop_h)

        if len(col_bounds) < 3 and len(table_lines) > 0:
            inferred_cols = self._infer_col_boundaries(table_lines, x1, crop_w)
            if len(inferred_cols) > len(col_bounds):
                col_bounds = inferred_cols

        if len(row_bounds) < 2:
            row_bounds = [0, crop_h]
        if len(col_bounds) < 2:
            col_bounds = [0, crop_w]

        row_count = max(1, len(row_bounds) - 1)
        col_count = max(1, len(col_bounds) - 1)

        grid = [["" for _ in range(col_count)] for _ in range(row_count)]
        cells = []

        for r in range(row_count):
            ry1 = row_bounds[r]
            ry2 = row_bounds[r + 1]
            for c in range(col_count):
                cx1 = col_bounds[c]
                cx2 = col_bounds[c + 1]
                abs_cell_bbox = [x1 + cx1, y1 + ry1, x1 + cx2, y1 + ry2]

                word_hits = []
                for line in table_lines:
                    if line.words and len(line.words) > 0:
                        for w in line.words:
                            wx1, wy1, wx2, wy2 = w.bbox
                            w_mid_x, w_mid_y = (wx1 + wx2) / 2.0, (wy1 + wy2) / 2.0
                            if (x1 + cx1 <= w_mid_x <= x1 + cx2) and (y1 + ry1 <= w_mid_y <= y1 + ry2):
                                word_hits.append((wy1, wx1, w.text))
                    else:
                        lx1, ly1, lx2, ly2 = line.bbox
                        mid_x, mid_y = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
                        if (x1 + cx1 <= mid_x <= x1 + cx2) and (y1 + ry1 <= mid_y <= y1 + ry2):
                            word_hits.append((ly1, lx1, line.text))

                word_hits.sort(key=lambda item: (round(item[0] / 8.0), item[1]))
                cell_str = " ".join(item[2] for item in word_hits).strip()
                grid[r][c] = cell_str
                cells.append(TableCell(
                    row_idx=r,
                    col_idx=c,
                    text=cell_str,
                    bbox=abs_cell_bbox,
                    confidence=0.92 if cell_str else 1.0
                ))

        grid = self._prune_grid(grid)
        if not grid:
            return None
        row_count = len(grid)
        col_count = len(grid[0]) if grid else 0
        total_cells = row_count * col_count
        filled_cells = sum(1 for row in grid for c in row if c)
        fill_ratio = filled_cells / max(1, total_cells)

        # Reject empty boxes, fragmented single-word column noise, or Key-Value metadata panels
        if row_count < 2 or col_count < 2 or filled_cells < 4 or fill_ratio < 0.28 or col_count > 8:
            return None
        colon_cells = sum(1 for c in grid[0] if c.endswith(":"))
        if colon_cells >= 2:
            return None

        # Rebuild normalized cell indices after pruning spacer rows/cols
        cells = [
            TableCell(row_idx=r_i, col_idx=c_i, text=grid[r_i][c_i], bbox=table_bbox, confidence=0.92 if grid[r_i][c_i] else 1.0)
            for r_i in range(row_count)
            for c_i in range(col_count)
        ]

        header_bonus = 0.2 if (row_count > 1 and any(grid[0])) else 0.0
        grid_regularity = 0.8 if (row_count > 1 and col_count > 1) else 0.5
        integrity_score = min(1.0, (fill_ratio * 0.5) + header_bonus + (grid_regularity * 0.3))

        return ExtractedTable(
            table_index=table_idx,
            bbox=table_bbox,
            grid=grid,
            cells=cells,
            integrity_score=integrity_score
        )

    def _find_line_boundaries(self, binary_lines: np.ndarray, axis: int, max_dim: int) -> List[int]:
        proj = np.sum(binary_lines, axis=1 if axis == 0 else 0)
        max_p = np.max(proj)
        thresh = max_p * 0.15 if max_p > 0 else 1
        peaks = np.where(proj > thresh)[0]

        if len(peaks) == 0:
            return []

        clusters = []
        curr = [peaks[0]]
        for p in peaks[1:]:
            if p - curr[-1] <= 6:
                curr.append(p)
            else:
                clusters.append(int(np.mean(curr)))
                curr = [p]
        if curr:
            clusters.append(int(np.mean(curr)))

        bounds = [0] + [c for c in clusters if 4 < c < max_dim - 4] + [max_dim]
        return sorted(list(set(bounds)))

    def _infer_row_boundaries(self, lines: List[OCRLine], off_y: int, crop_h: int) -> List[int]:
        y_centers = sorted([(l.bbox[1] + l.bbox[3]) / 2 - off_y for l in lines])
        if not y_centers:
            return [0, crop_h]

        y_bounds = [0]
        for i in range(len(y_centers) - 1):
            mid = (y_centers[i] + y_centers[i + 1]) / 2
            if mid - y_bounds[-1] > 12:
                y_bounds.append(int(mid))
        y_bounds.append(crop_h)
        return sorted(list(set(y_bounds)))

    def _infer_col_boundaries(self, lines: List[OCRLine], off_x: int, crop_w: int) -> List[int]:
        # Collect word bounding boxes
        words = []
        for l in lines:
            if l.words and len(l.words) > 0:
                words.extend(l.words)

        if words:
            # Word centers relative to table origin
            x_pts = sorted([(w.bbox[0] + w.bbox[2]) / 2.0 - off_x for w in words])
            x_pts = [x for x in x_pts if 5 < x < crop_w - 5]
        else:
            x_pts = sorted([l.bbox[0] - off_x for l in lines])

        if not x_pts:
            return [0, crop_w]

        # Cluster word centers into distinct column bands
        min_gap = max(30.0, crop_w * 0.10)
        clusters = [[x_pts[0]]]
        for x in x_pts[1:]:
            if x - clusters[-1][-1] < min_gap:
                clusters[-1].append(x)
            else:
                clusters.append([x])

        if len(clusters) >= 2:
            bounds = [0]
            for i in range(len(clusters) - 1):
                c_max = max(clusters[i])
                next_min = min(clusters[i + 1])
                bounds.append(int((c_max + next_min) / 2.0))
            bounds.append(crop_w)
            return sorted(list(set(bounds)))

        # Fallback 3-column split if lines have wide text spread
        return [0, int(crop_w * 0.36), int(crop_w * 0.62), crop_w]
