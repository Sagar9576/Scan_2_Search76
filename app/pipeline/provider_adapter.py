import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np


class BaseExtractionProvider(ABC):
    """Provider-independent extraction interface (Upgrade Addendum Section 5 & 6)."""

    provider_id: str = "base"
    display_name: str = "Base Provider"

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def extract(self, image: np.ndarray, native_blocks: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        ...


class PyMuPDFNativeProvider(BaseExtractionProvider):
    provider_id = "pymupdf_native"
    display_name = "PyMuPDF Embedded Text Extractor"

    def __init__(self, ocr_engine: Any):
        self.ocr_engine = ocr_engine

    def is_available(self) -> bool:
        return True

    def extract(self, image: np.ndarray, native_blocks: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        if native_blocks:
            return self.ocr_engine._extract_from_native_blocks(native_blocks)
        return []


class LocalPaddleONNXProvider(BaseExtractionProvider):
    provider_id = "rapidocr_paddle_onnx"
    display_name = "Local PaddleOCR (PP-OCR ONNX Runtime)"

    def __init__(self, ocr_engine: Any):
        self.ocr_engine = ocr_engine

    def is_available(self) -> bool:
        return getattr(self.ocr_engine, "rapid_ocr", None) is not None

    def extract(self, image: np.ndarray, native_blocks: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        return self.ocr_engine.extract_text_and_bboxes(image, native_blocks=None)


class GoogleDocumentAIAdapter(BaseExtractionProvider):
    """Configurable adapter for Google Cloud Document AI (only active when credentials env vars are set)."""

    provider_id = "google_document_ai"
    display_name = "Google Cloud Document AI"

    def is_available(self) -> bool:
        return bool(os.getenv("GOOGLE_DOCAI_PROCESSOR") and os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))

    def extract(self, image: np.ndarray, native_blocks: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        if not self.is_available():
            raise RuntimeError("Google Document AI credentials are not configured in this local environment.")
        return []


class AzureDocumentIntelligenceAdapter(BaseExtractionProvider):
    """Configurable adapter for Azure AI Document Intelligence (only active when endpoint/key env vars are set)."""

    provider_id = "azure_document_intelligence"
    display_name = "Azure AI Document Intelligence"

    def is_available(self) -> bool:
        return bool(os.getenv("AZURE_DOCINTEL_ENDPOINT") and os.getenv("AZURE_DOCINTEL_KEY"))

    def extract(self, image: np.ndarray, native_blocks: Optional[List[Dict[str, Any]]] = None) -> List[Any]:
        if not self.is_available():
            raise RuntimeError("Azure AI Document Intelligence credentials are not configured in this local environment.")
        return []


class ExtractionProviderRegistry:
    """Routes extraction requests without locking schemas or workflows to a single vendor."""

    def __init__(self, ocr_engine: Any):
        self.providers: List[BaseExtractionProvider] = [
            PyMuPDFNativeProvider(ocr_engine),
            LocalPaddleONNXProvider(ocr_engine),
            GoogleDocumentAIAdapter(),
            AzureDocumentIntelligenceAdapter(),
        ]

    def list_status(self) -> List[Dict[str, Any]]:
        return [
            {
                "provider_id": p.provider_id,
                "name": p.display_name,
                "configured": p.is_available(),
                "mode": "local_free" if "google" not in p.provider_id and "azure" not in p.provider_id else "optional_cloud",
            }
            for p in self.providers
        ]
