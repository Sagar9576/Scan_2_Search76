from pathlib import Path
import os
import secrets

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXTRACTED_IMAGES_DIR = DATA_DIR / "extracted_images"
EXTRACTED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
QUARANTINE_DIR = DATA_DIR / "quarantine"
QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR = DATA_DIR / "exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def _load_or_create_local_secret() -> str:
    env_secret = (os.getenv("SCAN2SEARCH_SECRET_KEY", "").strip() or os.getenv("DOCTRUST_SECRET_KEY", "").strip())
    if env_secret:
        return env_secret
    key_file = DATA_DIR / ".local_signing_key"
    if key_file.exists():
        val = key_file.read_text(encoding="utf-8").strip()
        if len(val) >= 32:
            return val
    generated = secrets.token_urlsafe(48)
    key_file.write_text(generated, encoding="utf-8")
    return generated


class Settings:
    APP_NAME: str = "Scan2Search"
    APP_VERSION: str = "2.0.0"

    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = DATA_DIR
    UPLOAD_DIR: Path = UPLOAD_DIR
    EXTRACTED_IMAGES_DIR: Path = EXTRACTED_IMAGES_DIR
    QUARANTINE_DIR: Path = QUARANTINE_DIR
    EXPORT_DIR: Path = EXPORT_DIR

    # Security & Token Signing (free local key or environment KMS secret; never commit production keys)
    SECRET_KEY: str = _load_or_create_local_secret()
    TOKEN_TTL_SECONDS: int = int(os.getenv("TOKEN_TTL_SECONDS", "86400"))
    SIGNED_URL_TTL_SECONDS: int = int(os.getenv("SIGNED_URL_TTL_SECONDS", "600"))
    WEBHOOK_SECRET: str = os.getenv("RAZORPAY_WEBHOOK_SECRET", "local_dev_webhook_secret_change_in_prod")

    # Upload Guardrails (anti-DoS & decompression-bomb limits)
    MAX_UPLOAD_SIZE_BYTES: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25")) * 1024 * 1024
    MAX_PDF_PAGES: int = int(os.getenv("MAX_PDF_PAGES", "40"))
    MAX_IMAGE_PIXELS: int = int(os.getenv("MAX_IMAGE_PIXELS", str(45_000_000)))

    # Default Retention Policy (DPDP-aligned configurable lifecycle)
    DEFAULT_RETENTION_DAYS: int = int(os.getenv("DEFAULT_RETENTION_DAYS", "30"))
    TEMP_MODE_HOURS: int = int(os.getenv("TEMP_MODE_HOURS", "24"))

    # Database: PostgreSQL with SQLite fallback
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{DATA_DIR / 'documind.db'}"
    )
    
    # Vector Index Configuration
    FAISS_INDEX_PATH: str = str(DATA_DIR / "faiss.index")
    FAISS_METADATA_PATH: str = str(DATA_DIR / "faiss_metadata.json")
    EMBEDDING_DIM: int = 384
    
    # Reliability Analyzer Thresholds ("YOUR RESEARCH" hyperparameters)
    RELIABILITY_THRESHOLD: float = float(os.getenv("RELIABILITY_THRESHOLD", "0.75"))
    MIN_OCR_CONFIDENCE: float = float(os.getenv("MIN_OCR_CONFIDENCE", "0.60"))
    MIN_SHARPNESS_LAPLACIAN: float = float(os.getenv("MIN_SHARPNESS_LAPLACIAN", "80.0"))
    MAX_SKEW_ANGLE: float = float(os.getenv("MAX_SKEW_ANGLE", "3.0")) # degrees
    MIN_TABLE_INTEGRITY: float = float(os.getenv("MIN_TABLE_INTEGRITY", "0.70"))
    
    # Reliability Weighting Coefficients (sum = 1.0)
    WEIGHT_OCR: float = 0.35
    WEIGHT_TABLE: float = 0.20
    WEIGHT_LAYOUT: float = 0.15
    WEIGHT_VISUAL: float = 0.15
    WEIGHT_KV: float = 0.15
    
    # Adaptive Re-Processing Feedback Loop
    ENABLE_REPROCESSING: bool = True
    MAX_REPROCESS_ATTEMPTS: int = 3

settings = Settings()
