import os
import io
import uuid
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

from app.config import settings

class DocumentPage:
    def __init__(
        self, 
        page_number: int, 
        image: np.ndarray, 
        native_blocks: Optional[List[Dict[str, Any]]] = None,
        native_tables: Optional[List[Dict[str, Any]]] = None,
        width: int = 0, 
        height: int = 0
    ):
        self.page_number = page_number
        self.image = image # BGR numpy array
        self.native_blocks = native_blocks or []
        self.native_tables = native_tables or []
        self.width = width or (image.shape[1] if image is not None else 0)
        self.height = height or (image.shape[0] if image is not None else 0)
        self.extracted_images: List[str] = []

class PDFLoader:
    def __init__(self, dpi: int = 200):
        self.dpi = dpi
        self.zoom = dpi / 72.0 # Standard PDF point is 1/72 inch

    def load(self, file_path: str) -> Tuple[List[DocumentPage], Dict[str, Any]]:
        """Loads a PDF or Image file, returns list of DocumentPage objects and metadata."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"]:
            return self._load_image(file_path)
        elif ext == ".pdf":
            return self._load_pdf(file_path)
        elif ext in [".csv", ".xlsx"]:
            return self._load_spreadsheet(file_path, ext)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _load_spreadsheet(self, file_path: str, ext: str) -> Tuple[List[DocumentPage], Dict[str, Any]]:
        """Loads CSV or XLSX ledger spreadsheets into native tables, blocks, and a clean raster preview."""
        import csv
        import zipfile
        from PIL import ImageDraw
        import defusedxml.ElementTree as ET

        grid: List[List[str]] = []
        if ext == ".csv":
            with open(file_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                for r_i, row in enumerate(reader):
                    if r_i >= 120:
                        break
                    if any(str(c).strip() for c in row):
                        grid.append([str(c).strip() for c in row[:12]])
        else:
            with zipfile.ZipFile(file_path, "r") as zf:
                shared_strings: List[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in ss_root.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"):
                        texts = [t.text or "" for t in si.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
                        shared_strings.append("".join(texts))

                sheet_names = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
                if sheet_names:
                    s_root = ET.fromstring(zf.read(sheet_names[0]))
                    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                    for r_i, row_el in enumerate(s_root.findall(f".//{ns}sheetData/{ns}row")):
                        if r_i >= 120:
                            break
                        row_vals: List[str] = []
                        for c_el in row_el.findall(f"{ns}c"):
                            ctype = c_el.get("t", "")
                            v_el = c_el.find(f"{ns}v")
                            is_el = c_el.find(f"{ns}is/{ns}t")
                            if is_el is not None and is_el.text:
                                val = is_el.text
                            elif v_el is not None and v_el.text is not None:
                                if ctype == "s":
                                    idx_s = int(v_el.text)
                                    val = shared_strings[idx_s] if idx_s < len(shared_strings) else v_el.text
                                else:
                                    val = v_el.text
                            else:
                                val = ""
                            row_vals.append(str(val).strip())
                        if any(row_vals):
                            grid.append(row_vals[:12])

        # Normalize rectangular shape
        max_cols = max((len(r) for r in grid), default=1)
        norm_grid = [r + [""] * (max_cols - len(r)) for r in grid] if grid else [["Empty"]]

        # Render clean white tabular visual preview
        w, h = 1600, max(900, 140 + len(norm_grid) * 38)
        pil_canvas = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(pil_canvas)
        draw.rectangle([(40, 30), (w - 40, 86)], fill=(15, 23, 42))
        draw.text((58, 50), f"Ledger Spreadsheet ({Path(file_path).name})", fill=(255, 255, 255))

        native_blocks: List[Dict[str, Any]] = []
        col_w = max(120, (w - 80) // max(1, max_cols))
        for r_idx, row in enumerate(norm_grid[:45]):
            y_pos = 105 + r_idx * 34
            bg_col = (241, 245, 249) if r_idx == 0 else ((248, 250, 252) if r_idx % 2 == 0 else (255, 255, 255))
            draw.rectangle([(40, y_pos), (w - 40, y_pos + 32)], fill=bg_col, outline=(203, 213, 225))
            for c_idx, cell_v in enumerate(row):
                draw.text((48 + c_idx * col_w, y_pos + 9), cell_v[:28], fill=(15, 23, 42))
            row_txt = " | ".join(c for c in row if c)
            if row_txt:
                native_blocks.append({"bbox": [40.0, float(y_pos), float(w - 40), float(y_pos + 32)], "text": row_txt, "type": "TABLE" if r_idx > 0 else "HEADER"})

        img_bgr = cv2.cvtColor(np.array(pil_canvas), cv2.COLOR_RGB2BGR)
        native_tables = [{"bbox": [40.0, 105.0, float(w - 40), float(min(h - 20, 105 + len(norm_grid) * 34))], "grid": norm_grid}]
        page = DocumentPage(page_number=1, image=img_bgr, native_blocks=native_blocks, native_tables=native_tables, width=w, height=h)
        return [page], {"page_count": 1, "format": ext.replace(".", "").upper(), "width": w, "height": h}

    def _load_image(self, file_path: str) -> Tuple[List[DocumentPage], Dict[str, Any]]:
        img = cv2.imread(file_path)
        if img is None:
            pil_img = Image.open(file_path).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        h, w = img.shape[:2]
        native_blocks = []
        native_tables = []

        # Attempt high-fidelity PyMuPDF OCR extraction if available
        if fitz is not None:
            try:
                img_doc = fitz.open(file_path)
                if len(img_doc) > 0:
                    page = img_doc[0]
                    try:
                        textpage = page.get_textpage_ocr(language='eng', dpi=self.dpi)
                        p_dict = page.get_text("dict", textpage=textpage)
                        for blk in p_dict.get("blocks", []):
                            if blk.get("type") == 0:
                                for line in blk.get("lines", []):
                                    l_bbox = [float(c) for c in line["bbox"]]
                                    l_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                                    if l_text:
                                        native_blocks.append({"bbox": l_bbox, "text": l_text, "type": "TEXT"})
                    except Exception:
                        pass
            except Exception:
                pass

        page = DocumentPage(
            page_number=1,
            image=img,
            native_blocks=native_blocks,
            native_tables=native_tables,
            width=w,
            height=h
        )
        metadata = {
            "page_count": 1,
            "format": Path(file_path).suffix.upper().replace(".", ""),
            "width": w,
            "height": h
        }
        return [page], metadata

    def _open_pdf_with_recovery(self, file_path: str):
        """Opens standard or broken/damaged PDFs using stream repair and fallback heuristics."""
        try:
            doc = fitz.open(file_path)
            if doc.needs_pass:
                doc.authenticate("")
            if len(doc) > 0:
                return doc
        except Exception:
            pass

        # Recovery attempt 1: open raw bytes explicitly as PDF (fixes bad extension / broken header offset)
        try:
            with open(file_path, "rb") as f:
                raw_bytes = f.read()
            pdf_idx = raw_bytes.find(b"%PDF")
            if pdf_idx > 0:
                raw_bytes = raw_bytes[pdf_idx:]
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            if doc.needs_pass:
                doc.authenticate("")
            if len(doc) > 0:
                return doc
        except Exception:
            pass

        return None

    def _render_page_with_recovery(self, doc, page, mat: Any) -> Optional[np.ndarray]:
        """Renders a PDF page, falling back to embedded image extraction if stream operators are broken."""
        try:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

        # Fallback 1: Lower zoom rasterization for oversized/broken stream buffers
        try:
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
            img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            return cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

        # Fallback 2: Reconstruct page directly from largest embedded image XObject
        try:
            best_img = None
            best_area = 0
            for img_meta in page.get_images(full=True):
                try:
                    base = doc.extract_image(img_meta[0])
                    arr = np.frombuffer(base["image"], dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is not None:
                        area = decoded.shape[0] * decoded.shape[1]
                        if area > best_area:
                            best_area = area
                            best_img = decoded
                except Exception:
                    continue
            if best_img is not None:
                return best_img
        except Exception:
            pass

        return None

    def _load_pdf(self, file_path: str) -> Tuple[List[DocumentPage], Dict[str, Any]]:
        if fitz is None:
            raise RuntimeError("PyMuPDF (fitz) is not installed.")

        doc = self._open_pdf_with_recovery(file_path)
        if doc is None:
            # Final fallback: check if a disguised image was uploaded as .pdf
            try:
                return self._load_image(file_path)
            except Exception as exc:
                raise ValueError(f"Broken or unreadable PDF file: {exc}")

        pages: List[DocumentPage] = []
        mat = fitz.Matrix(self.zoom, self.zoom)

        for page_idx in range(len(doc)):
            try:
                page = doc[page_idx]
            except Exception:
                continue

            bgr_image = self._render_page_with_recovery(doc, page, mat)
            if bgr_image is None:
                continue
            pix_h, pix_w = bgr_image.shape[:2]

            # Extract line-level native text blocks for maximum spatial precision
            native_blocks = []
            try:
                page_dict = page.get_text("dict")
                for blk in page_dict.get("blocks", []):
                    if blk.get("type") == 0:  # Text block
                        for line in blk.get("lines", []):
                            line_bbox = [c * self.zoom for c in line["bbox"]]
                            line_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                            if line_text:
                                native_blocks.append({
                                    "bbox": line_bbox,
                                    "text": line_text,
                                    "type": "TEXT"
                                })
            except Exception:
                try:
                    text_dict = page.get_text("blocks")
                    for b in text_dict:
                        if len(b) >= 5 and b[4].strip():
                            x0, y0, x1, y1 = [coord * self.zoom for coord in b[:4]]
                            native_blocks.append({
                                "bbox": [x0, y0, x1, y1],
                                "text": b[4].strip(),
                                "type": "TEXT" if (len(b) < 7 or b[6] == 0) else "IMAGE"
                            })
                except Exception:
                    pass

            # If no native text blocks found, attempt PyMuPDF OCR
            if len(native_blocks) == 0:
                try:
                    textpage = page.get_textpage_ocr(language='eng', dpi=self.dpi)
                    ocr_dict = page.get_text("dict", textpage=textpage)
                    for blk in ocr_dict.get("blocks", []):
                        if blk.get("type") == 0:
                            for line in blk.get("lines", []):
                                line_bbox = [c * self.zoom for c in line["bbox"]]
                                line_text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                                if line_text:
                                    native_blocks.append({
                                        "bbox": line_bbox,
                                        "text": line_text,
                                        "type": "TEXT"
                                    })
                except Exception:
                    pass

            # Extract native tables using PyMuPDF table finder
            native_tables = []
            try:
                tabs = page.find_tables()
                for t_idx, tab in enumerate(tabs.tables):
                    x0, y0, x1, y1 = [coord * self.zoom for coord in tab.bbox]
                    raw_grid = tab.extract()
                    clean_grid = [[(cell or "").strip() for cell in row] for row in raw_grid]
                    native_tables.append({
                        "table_index": t_idx,
                        "bbox": [x0, y0, x1, y1],
                        "row_count": tab.row_count,
                        "col_count": tab.col_count,
                        "grid": clean_grid
                    })
            except Exception:
                pass

            doc_page = DocumentPage(
                page_number=page_idx + 1,
                image=bgr_image,
                native_blocks=native_blocks,
                native_tables=native_tables,
                width=pix_w,
                height=pix_h
            )

            # Extract embedded images
            image_list = page.get_images(full=True)
            for img_index, img_meta in enumerate(image_list):
                try:
                    xref = img_meta[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    img_ext = base_image["ext"]
                    img_filename = f"{Path(file_path).stem}_p{page_idx+1}_img{img_index}.{img_ext}"
                    img_save_path = Path(settings.EXTRACTED_IMAGES_DIR) / img_filename
                    with open(img_save_path, "wb") as f:
                        f.write(image_bytes)
                    doc_page.extracted_images.append(str(img_save_path))
                except Exception:
                    pass

            pages.append(doc_page)

        metadata = {
            "page_count": len(doc),
            "format": "PDF",
            "title": doc.metadata.get("title", ""),
            "author": doc.metadata.get("author", ""),
            "subject": doc.metadata.get("subject", ""),
            "keywords": doc.metadata.get("keywords", "")
        }
        doc.close()
        return pages, metadata
