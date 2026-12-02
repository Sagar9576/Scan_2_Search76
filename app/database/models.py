from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, Boolean, Text, ForeignKey, DateTime, JSON
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

def get_utc_now():
    return datetime.now(timezone.utc)

class UserModel(Base):
    __tablename__ = "users"

    id = Column(String(64), primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), default="")
    password_hash = Column(String(512), nullable=False)
    status = Column(String(32), default="ACTIVE")
    email_verified = Column(Boolean, default=True)
    mfa_enabled = Column(Boolean, default=False)
    mfa_secret = Column(String(128), nullable=True)
    consent_accepted = Column(Boolean, default=True)
    consent_timestamp = Column(DateTime, default=get_utc_now)
    created_at = Column(DateTime, default=get_utc_now)


class OrganisationModel(Base):
    __tablename__ = "organisations"

    id = Column(String(64), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    plan_id = Column(String(32), default="free")
    monthly_page_quota = Column(Integer, default=30)
    default_retention_days = Column(Integer, default=30)
    review_threshold = Column(Float, default=0.75)
    created_at = Column(DateTime, default=get_utc_now)


class MembershipModel(Base):
    __tablename__ = "memberships"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    organisation_id = Column(String(64), ForeignKey("organisations.id"), nullable=False, index=True)
    role = Column(String(32), default="admin")  # submitter, reviewer, approver, admin
    created_at = Column(DateTime, default=get_utc_now)


class SessionModel(Base):
    __tablename__ = "sessions"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    revoked = Column(Boolean, default=False)
    expires_at = Column(DateTime, nullable=False)
    user_agent = Column(String(255), default="browser")
    created_at = Column(DateTime, default=get_utc_now)


class DocumentModel(Base):
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True, index=True)
    owner_user_id = Column(String(64), nullable=True, index=True)
    organisation_id = Column(String(64), nullable=True, index=True)
    is_demo = Column(Boolean, default=False)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(32), nullable=False)
    file_size = Column(Integer, nullable=False)
    page_count = Column(Integer, default=1)
    overall_reliability = Column(String(32), default="RELIABLE")
    reliability_score = Column(Float, default=1.0)
    was_reprocessed = Column(Boolean, default=False)
    reprocess_count = Column(Integer, default=0)
    processing_time_ms = Column(Float, default=0.0)
    retention_mode = Column(String(32), default="standard")  # standard | temporary
    retention_expires_at = Column(DateTime, nullable=True)
    deletion_pending = Column(Boolean, default=False)
    deleted_at = Column(DateTime, nullable=True)
    workflow_status = Column(String(32), default="NEEDS_REVIEW")  # SUBMITTED | NEEDS_REVIEW | APPROVED | REJECTED
    detected_scripts = Column(String(128), default="Latin")
    redacted = Column(Boolean, default=False)
    created_at = Column(DateTime, default=get_utc_now)

    pages = relationship("PageModel", back_populates="document", cascade="all, delete-orphan")
    reliability_reports = relationship("ReliabilityAuditModel", back_populates="document", cascade="all, delete-orphan")
    extracted_fields = relationship("ExtractedFieldModel", back_populates="document", cascade="all, delete-orphan")

class PageModel(Base):
    __tablename__ = "pages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    sharpness_score = Column(Float, default=0.0)
    contrast_score = Column(Float, default=0.0)
    skew_angle = Column(Float, default=0.0)
    reliability_score = Column(Float, default=1.0)
    status = Column(String(32), default="RELIABLE")

    document = relationship("DocumentModel", back_populates="pages")
    blocks = relationship("BlockModel", back_populates="page", cascade="all, delete-orphan")
    tables = relationship("TableRecordModel", back_populates="page", cascade="all, delete-orphan")
    key_values = relationship("KeyValueModel", back_populates="page", cascade="all, delete-orphan")

class BlockModel(Base):
    __tablename__ = "blocks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    page_id = Column(Integer, ForeignKey("pages.id"), nullable=False, index=True)
    block_type = Column(String(32), nullable=False)
    text = Column(Text, nullable=True)
    confidence = Column(Float, default=1.0)
    bbox_x1 = Column(Float, default=0.0)
    bbox_y1 = Column(Float, default=0.0)
    bbox_x2 = Column(Float, default=0.0)
    bbox_y2 = Column(Float, default=0.0)
    metadata_json = Column(JSON, nullable=True)

    page = relationship("PageModel", back_populates="blocks")

class TableRecordModel(Base):
    __tablename__ = "tables"

    id = Column(Integer, primary_key=True, autoincrement=True)
    page_id = Column(Integer, ForeignKey("pages.id"), nullable=False, index=True)
    table_index = Column(Integer, default=0)
    row_count = Column(Integer, default=0)
    col_count = Column(Integer, default=0)
    markdown_content = Column(Text, nullable=True)
    html_content = Column(Text, nullable=True)
    grid_json = Column(JSON, nullable=True)
    integrity_score = Column(Float, default=1.0)
    bbox_json = Column(JSON, nullable=True)

    page = relationship("PageModel", back_populates="tables")

class KeyValueModel(Base):
    __tablename__ = "key_values"

    id = Column(Integer, primary_key=True, autoincrement=True)
    page_id = Column(Integer, ForeignKey("pages.id"), nullable=False, index=True)
    key = Column(String(255), nullable=False)
    value = Column(Text, nullable=False)
    confidence = Column(Float, default=1.0)
    relation_type = Column(String(32), default="HORIZONTAL")
    bbox_json = Column(JSON, nullable=True)

    page = relationship("PageModel", back_populates="key_values")

class ReliabilityAuditModel(Base):
    __tablename__ = "reliability_audits"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id"), nullable=False, index=True)
    page_number = Column(Integer, default=1)
    initial_score = Column(Float, default=0.0)
    final_score = Column(Float, default=0.0)
    status = Column(String(32), default="RELIABLE")
    was_reprocessed = Column(Boolean, default=False)
    ocr_factor = Column(Float, default=0.0)
    table_factor = Column(Float, default=0.0)
    layout_factor = Column(Float, default=0.0)
    visual_factor = Column(Float, default=0.0)
    kv_factor = Column(Float, default=0.0)
    uncertainty_reasons = Column(JSON, nullable=True)
    reprocess_actions = Column(JSON, nullable=True)
    iteration_history = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=get_utc_now)

    document = relationship("DocumentModel", back_populates="reliability_reports")


class ExtractedFieldModel(Base):
    __tablename__ = "extracted_fields"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id"), nullable=False, index=True)
    page_number = Column(Integer, default=1)
    field_name = Column(String(255), nullable=False)
    original_value = Column(Text, nullable=False)
    field_value = Column(Text, nullable=False)
    confidence = Column(Float, default=1.0)
    needs_review = Column(Boolean, default=False)
    flag_reason = Column(String(255), nullable=True)
    bbox_json = Column(JSON, nullable=True)
    review_status = Column(String(32), default="PENDING")  # PENDING | VERIFIED | CORRECTED
    reviewed_by = Column(String(64), nullable=True)
    updated_at = Column(DateTime, default=get_utc_now)

    document = relationship("DocumentModel", back_populates="extracted_fields")


class ProcessingJobModel(Base):
    __tablename__ = "processing_jobs"

    id = Column(String(64), primary_key=True)
    document_id = Column(String(64), nullable=True, index=True)
    organisation_id = Column(String(64), nullable=True, index=True)
    status = Column(String(32), default="COMPLETED")  # QUEUED | RUNNING | COMPLETED | FAILED
    stage = Column(String(64), default="DONE")
    error_code = Column(String(128), nullable=True)
    started_at = Column(DateTime, default=get_utc_now)
    completed_at = Column(DateTime, nullable=True)


class AuditEventModel(Base):
    __tablename__ = "audit_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    actor_id = Column(String(64), nullable=True, index=True)
    organisation_id = Column(String(64), nullable=True, index=True)
    resource_id = Column(String(64), nullable=True, index=True)
    action = Column(String(64), nullable=False)
    outcome = Column(String(32), default="SUCCESS")
    details_json = Column(JSON, nullable=True)
    timestamp = Column(DateTime, default=get_utc_now)


class UsageRecordModel(Base):
    __tablename__ = "usage_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), nullable=True, index=True)
    organisation_id = Column(String(64), nullable=True, index=True)
    document_id = Column(String(64), nullable=True, index=True)
    pages_used = Column(Integer, default=1)
    file_size_bytes = Column(Integer, default=0)
    processing_type = Column(String(64), default="document_ocr")
    billing_period = Column(String(16), nullable=False)  # YYYY-MM
    created_at = Column(DateTime, default=get_utc_now)


class PaymentEventModel(Base):
    __tablename__ = "payment_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    webhook_event_id = Column(String(128), unique=True, nullable=False, index=True)
    organisation_id = Column(String(64), nullable=False, index=True)
    plan_id = Column(String(32), nullable=False)
    amount_inr = Column(Integer, default=0)
    status = Column(String(32), default="CAPTURED")
    created_at = Column(DateTime, default=get_utc_now)
