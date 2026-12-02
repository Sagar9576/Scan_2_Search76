from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class TextBlockSchema(BaseModel):
    id: Optional[int] = None
    page_number: int
    block_type: str = "TEXT" # TEXT, TABLE, IMAGE, HEADER, FOOTER
    text: str
    confidence: float
    bbox: BoundingBox
    metadata: Optional[Dict[str, Any]] = None

class TableCellSchema(BaseModel):
    row_idx: int
    col_idx: int
    text: str
    confidence: float = 1.0
    bbox: Optional[BoundingBox] = None

class TableSchema(BaseModel):
    id: Optional[int] = None
    page_number: int
    table_index: int
    row_count: int
    col_count: int
    markdown: str
    html: Optional[str] = None
    grid: List[List[str]] = []
    integrity_score: float = 1.0
    bbox: Optional[BoundingBox] = None

class KeyValueSchema(BaseModel):
    id: Optional[int] = None
    field_id: Optional[int] = None
    page_number: int
    key: str
    value: str
    original_value: Optional[str] = None
    confidence: float = 1.0
    needs_review: Optional[bool] = False
    flag_reason: Optional[str] = None
    review_status: Optional[str] = "AUTO_EXTRACTED"
    relation_type: str = "HORIZONTAL" # HORIZONTAL, VERTICAL, PATTERN
    bbox: Optional[BoundingBox] = None

class ReliabilityFactors(BaseModel):
    ocr_factor: float
    table_factor: float
    layout_factor: float
    visual_factor: float
    kv_factor: float
    composite_score: float

class ReliabilityReportSchema(BaseModel):
    document_id: str
    page_number: int
    status: str = "RELIABLE" # RELIABLE or UNCERTAIN
    initial_score: float
    final_score: float
    was_reprocessed: bool = False
    factors: ReliabilityFactors
    uncertainty_reasons: List[str] = []
    reprocess_actions: List[str] = []
    iterations: Optional[List[Dict[str, Any]]] = []

class PageResultSchema(BaseModel):
    page_number: int
    image_url: Optional[str] = None
    original_image_url: Optional[str] = None
    clean_image_url: Optional[str] = None
    width: int
    height: int
    raw_sharpness: Optional[float] = None
    clean_sharpness: Optional[float] = None
    sharpness_gain_pct: Optional[float] = None
    paper_purity_pct: Optional[float] = None
    sharpness_score: float
    contrast_score: float
    skew_angle: float
    status: str = "RELIABLE"
    reliability_score: float
    blocks: List[TextBlockSchema] = []
    tables: List[TableSchema] = []
    key_values: List[KeyValueSchema] = []
    reliability: ReliabilityReportSchema

class DocumentProcessResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size: int
    page_count: int
    document_type: Optional[str] = "GENERAL_DOCUMENT"
    vendor_name: Optional[str] = None
    overall_reliability: str
    reliability_score: float
    was_reprocessed: bool
    reprocess_count: int = 0
    processing_time_ms: float
    workflow_status: Optional[str] = "SUBMITTED"
    retention_mode: Optional[str] = "standard"
    detected_scripts: Optional[str] = "Latin"
    is_demo: Optional[bool] = False
    clean_pdf_url: Optional[str] = None
    pages: List[PageResultSchema] = []
    reliability_reports: List[ReliabilityReportSchema] = []
    iterations: Optional[List[Dict[str, Any]]] = []

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    mode: str = "hybrid" # hybrid, semantic, keyword
    alpha: float = 0.5 # 1.0 = purely dense, 0.0 = purely sparse
    document_id: Optional[str] = None

class SearchResultItem(BaseModel):
    document_id: str
    filename: str
    page_number: int
    block_type: str
    text: str
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    bbox: Optional[BoundingBox] = None

class SearchResponse(BaseModel):
    query: str
    mode: str
    total_hits: int
    results: List[SearchResultItem] = []
