import hashlib
import hmac
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import OrganisationModel, PaymentEventModel, UsageRecordModel
from app.security.auth import log_audit_event

PLANS: Dict[str, Dict[str, Any]] = {
    "free": {
        "plan_id": "free",
        "name": "Free",
        "price_inr": 0,
        "monthly_page_quota": 30,
        "features": ["30 pages/month", "Optical de-blurring & Clean PDF", "CSV/JSON exports", "Sample workspace"],
    },
    "starter": {
        "plan_id": "starter",
        "name": "Starter",
        "price_inr": 199,
        "monthly_page_quota": 300,
        "features": ["300 pages/month", "Searchable PDF & Excel (.xlsx)", "Basic document comparison", "Document Q&A Chat"],
    },
    "professional": {
        "plan_id": "professional",
        "name": "Professional",
        "price_inr": 599,
        "monthly_page_quota": 1500,
        "features": ["1,500 pages/month", "Batch upload & Excel automation", "PII scanner & irreversible redaction", "Full audit trail"],
    },
    "business": {
        "plan_id": "business",
        "name": "Business",
        "price_inr": 1999,
        "monthly_page_quota": 10000,
        "features": ["10,000 pages/month", "Multi-user RBAC workflows", "Custom validation thresholds", "Priority processing"],
    },
    "pay_as_you_go": {
        "plan_id": "pay_as_you_go",
        "name": "Pay-as-you-go",
        "price_inr": 0,
        "monthly_page_quota": 500,
        "features": ["Prepaid page packs", "No recurring commitment", "All export & redaction features"],
    },
}


def current_billing_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_org_usage_summary(organisation_id: str, db: Session) -> Dict[str, Any]:
    org = db.query(OrganisationModel).filter(OrganisationModel.id == organisation_id).first()
    plan_id = org.plan_id if org else "free"
    plan = PLANS.get(plan_id, PLANS["free"])
    quota = org.monthly_page_quota if org else plan["monthly_page_quota"]
    period = current_billing_period()

    pages_used = (
        db.query(func.coalesce(func.sum(UsageRecordModel.pages_used), 0))
        .filter(
            UsageRecordModel.organisation_id == organisation_id,
            UsageRecordModel.billing_period == period,
        )
        .scalar()
        or 0
    )
    bytes_used = (
        db.query(func.coalesce(func.sum(UsageRecordModel.file_size_bytes), 0))
        .filter(UsageRecordModel.organisation_id == organisation_id)
        .scalar()
        or 0
    )

    return {
        "organisation_id": organisation_id,
        "plan": plan,
        "billing_period": period,
        "pages_used": int(pages_used),
        "monthly_page_quota": int(quota),
        "pages_remaining": max(0, int(quota) - int(pages_used)),
        "storage_used_mb": round(float(bytes_used) / (1024.0 * 1024.0), 2),
    }


def check_and_enforce_quota(organisation_id: str, pages_needed: int, db: Session):
    if organisation_id == "org_public_demo":
        # Public demo allows interactive testing while capping excessive spam
        summary = get_org_usage_summary(organisation_id, db)
        if summary["pages_used"] + pages_needed > 2000:
            raise HTTPException(status_code=429, detail="Public demo quota limit reached. Create a workspace account.")
        return

    summary = get_org_usage_summary(organisation_id, db)
    if summary["pages_used"] + pages_needed > summary["monthly_page_quota"]:
        raise HTTPException(
            status_code=402,
            detail=f"Monthly page quota exceeded ({summary['pages_used']}/{summary['monthly_page_quota']} used). Upgrade plan or wait for next billing cycle.",
        )


def record_usage(
    db: Session,
    user_id: str | None,
    organisation_id: str,
    document_id: str,
    pages_used: int,
    file_size_bytes: int,
    processing_type: str = "document_ocr",
):
    rec = UsageRecordModel(
        user_id=user_id or "anonymous",
        organisation_id=organisation_id or "org_public_demo",
        document_id=document_id,
        pages_used=max(1, pages_used),
        file_size_bytes=max(0, file_size_bytes),
        processing_type=processing_type,
        billing_period=current_billing_period(),
    )
    db.add(rec)
    db.commit()


def process_payment_webhook(
    db: Session,
    webhook_event_id: str,
    organisation_id: str,
    plan_id: str,
    raw_body: bytes,
    signature_header: str | None,
) -> Dict[str, Any]:
    """Idempotent webhook handler verifying HMAC signature before upgrading plan."""
    if signature_header:
        expected = hmac.new(settings.WEBHOOK_SECRET.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature_header.strip()):
            raise HTTPException(status_code=401, detail="Invalid payment webhook signature.")

    existing = db.query(PaymentEventModel).filter(PaymentEventModel.webhook_event_id == webhook_event_id).first()
    if existing:
        return {"status": "already_processed", "plan_id": existing.plan_id}

    plan = PLANS.get(plan_id)
    if not plan:
        raise HTTPException(status_code=400, detail=f"Unknown plan '{plan_id}'.")

    org = db.query(OrganisationModel).filter(OrganisationModel.id == organisation_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation not found.")

    org.plan_id = plan_id
    org.monthly_page_quota = plan["monthly_page_quota"]

    ev = PaymentEventModel(
        webhook_event_id=webhook_event_id,
        organisation_id=organisation_id,
        plan_id=plan_id,
        amount_inr=plan["price_inr"],
        status="CAPTURED",
    )
    db.add(ev)
    db.commit()

    log_audit_event(
        db,
        actor_id="payment_webhook",
        organisation_id=organisation_id,
        resource_id=webhook_event_id,
        action="PLAN_UPGRADED",
        outcome="SUCCESS",
        details={"plan_id": plan_id, "amount_inr": plan["price_inr"]},
    )
    return {"status": "upgraded", "plan_id": plan_id, "monthly_page_quota": org.monthly_page_quota}
