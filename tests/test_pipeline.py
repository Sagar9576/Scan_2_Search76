import os
import unittest
from pathlib import Path
import numpy as np

from app.config import settings
from app.pipeline.pdf_loader import PDFLoader
from app.pipeline.preprocessor import ImagePreprocessor
from app.pipeline.layout_detector import LayoutDetector
from app.pipeline.ocr_engine import OCREngine
from app.pipeline.table_extractor import TableExtractor
from app.pipeline.kv_extractor import KeyValueExtractor
from app.pipeline.reliability_analyzer import ReliabilityAnalyzer
from app.pipeline.orchestrator import PipelineOrchestrator
from app.search.embedder import SentenceEmbedder
from app.search.vector_store import FAISSVectorStore
from app.search.hybrid_search import HybridSearchEngine

class TestDocumentIntelligencePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_pdf = Path(__file__).resolve().parent.parent / "samples" / "sample_invoice.pdf"
        if not cls.sample_pdf.exists():
            from samples.generate_sample import generate_sample_pdf
            generate_sample_pdf()

    def test_01_pdf_loader(self):
        loader = PDFLoader(dpi=150)
        pages, meta = loader.load(str(self.sample_pdf))
        self.assertGreater(len(pages), 0)
        self.assertEqual(meta["format"], "PDF")
        self.assertGreater(pages[0].width, 500)
        self.assertGreater(pages[0].height, 500)

    def test_02_preprocessor(self):
        loader = PDFLoader(dpi=150)
        pages, _ = loader.load(str(self.sample_pdf))
        preproc = ImagePreprocessor()
        enhanced, meta = preproc.preprocess(pages[0].image)
        self.assertEqual(enhanced.shape, pages[0].image.shape)
        self.assertIn("sharpness", meta["final_metrics"])
        self.assertGreater(meta["final_metrics"]["sharpness"], 0.0)

    def test_03_layout_and_ocr(self):
        loader = PDFLoader(dpi=150)
        pages, _ = loader.load(str(self.sample_pdf))
        preproc = ImagePreprocessor()
        enhanced, _ = preproc.preprocess(pages[0].image)

        detector = LayoutDetector()
        regions = detector.detect_regions(enhanced)
        self.assertGreater(len(regions), 0)

        ocr = OCREngine(use_paddle=False)
        lines = ocr.extract_text_and_bboxes(enhanced, native_blocks=pages[0].native_blocks)
        self.assertGreater(len(lines), 0)
        # Check that some text exists
        full_text = " ".join(l.text for l in lines)
        self.assertTrue(any(term in full_text for term in ["Invoice", "CyberCorp", "Total", "Services"]))

    def test_04_table_and_kv_extraction(self):
        loader = PDFLoader(dpi=150)
        pages, _ = loader.load(str(self.sample_pdf))
        ocr = OCREngine(use_paddle=False)
        lines = ocr.extract_text_and_bboxes(pages[0].image, native_blocks=pages[0].native_blocks)

        kv_extractor = KeyValueExtractor()
        kvs = kv_extractor.extract_key_values(lines)
        self.assertGreater(len(kvs), 0)

        # Check table extraction
        table_extractor = TableExtractor()
        tables = table_extractor.extract_tables(pages[0].image, [[50, 200, 550, 450]], lines)
        self.assertGreater(len(tables), 0)
        self.assertGreater(tables[0].integrity_score, 0.4)

    def test_05_reliability_analyzer(self):
        loader = PDFLoader(dpi=150)
        pages, _ = loader.load(str(self.sample_pdf))
        ocr = OCREngine(use_paddle=False)
        lines = ocr.extract_text_and_bboxes(pages[0].image, native_blocks=pages[0].native_blocks)

        analyzer = ReliabilityAnalyzer(threshold=0.70)
        report = analyzer.analyze(
            ocr_lines=lines,
            tables=[],
            layout_regions=[],
            key_values=[],
            visual_metrics={"sharpness": 150.0, "contrast": 50.0, "skew_angle": 0.0},
            img_w=pages[0].width,
            img_h=pages[0].height
        )
        self.assertIn(report.status, ["RELIABLE", "UNCERTAIN"])
        self.assertGreater(report.composite_score, 0.0)
        self.assertIn("ocr_factor", report.factors)

    def test_06_orchestrator_end_to_end(self):
        orchestrator = PipelineOrchestrator()
        result = orchestrator.process_file(str(self.sample_pdf))
        self.assertEqual(result["page_count"], 1)
        self.assertIn("overall_reliability", result)
        self.assertGreater(len(result["pages"][0]["blocks"]), 0)

        # Test search engine indexing & hybrid search
        search_engine = HybridSearchEngine()
        search_engine.index_document_result(result)
        search_res = search_engine.search(query="CyberCorp Invoice Amount Due", mode="hybrid")
        self.assertGreater(search_res.total_hits, 0)
        top_match = search_res.results[0]
        self.assertIsNotNone(top_match.text)

if __name__ == "__main__":
    unittest.main()
