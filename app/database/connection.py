import logging
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, scoped_session
from app.config import settings, DATA_DIR
from app.database.models import Base

logger = logging.getLogger(__name__)

connect_args = {}
db_url = settings.DATABASE_URL
if db_url.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

try:
    engine = create_engine(
        db_url,
        connect_args=connect_args,
        pool_pre_ping=True
    )
    with engine.connect() as conn:
        pass
except Exception as e:
    logger.warning(f"Failed connecting to configured DATABASE_URL {db_url}: {e}. Falling back to SQLite local database.")
    fallback_path = DATA_DIR / "documind.db"
    db_url = f"sqlite:///{fallback_path}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})

SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))

def _ensure_document_columns():
    """Safely adds new tenant/retention/workflow columns when upgrading existing SQLite databases."""
    if not db_url.startswith("sqlite"):
        return
    new_cols = {
        "owner_user_id": "VARCHAR(64)",
        "organisation_id": "VARCHAR(64)",
        "is_demo": "BOOLEAN DEFAULT 0",
        "retention_mode": "VARCHAR(32) DEFAULT 'standard'",
        "retention_expires_at": "DATETIME",
        "deletion_pending": "BOOLEAN DEFAULT 0",
        "deleted_at": "DATETIME",
        "workflow_status": "VARCHAR(32) DEFAULT 'NEEDS_REVIEW'",
        "detected_scripts": "VARCHAR(128) DEFAULT 'Latin'",
        "redacted": "BOOLEAN DEFAULT 0",
    }
    with engine.connect() as conn:
        existing = {row[1] for row in conn.execute(text("PRAGMA table_info(documents)")).fetchall()}
        for col, col_type in new_cols.items():
            if col not in existing:
                conn.execute(text(f"ALTER TABLE documents ADD COLUMN {col} {col_type}"))
        conn.commit()


def init_db():
    Base.metadata.create_all(bind=engine)
    _ensure_document_columns()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
