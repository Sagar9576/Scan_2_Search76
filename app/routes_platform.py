import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import UPLOAD_DIR, settings
from app.database.connection import get_db
from app.database.models import (
    AuditEventModel,
    DocumentModel,
    ExtractedFieldModel,
    MembershipModel,
    OrganisationModel,
    ProcessingJobModel,
    SessionModel,
    UserModel,
)
from app.security.auth import (
    AuthContext,
    assert_document_access,
    create_access_token,
    create_signed_url_token,
    generate_totp_secret,
    get_optional_auth,
    hash_password,
    log_audit_event,
    require_auth,
    verify_password,
    verify_totp_code,
)
from app.security.privacy import (
    apply_irreversible_redaction,
    delete_document_completely,
    detect_pii_in_document,
)
from app.security.upload_guard import validate_and_screen_upload
from app.services.billing import (
    PLANS,
    check_and_enforce_quota,
    get_org_usage_summary,
    process_payment_webhook,
    record_usage,
)
from app.services.chat_rag import answer_document_question
from app.services.comparator import compare_documents
from app.services.excel_exporter import build_excel_workbook
from app.services.reconciliation import build_reconciliation_excel, build_reconciliation_overview


def get_authorized_doc_ids(ctx: AuthContext, db: Session) -> set[str]:
    """Returns exact set of non-deleted document IDs the caller is authorised to read/search."""
    q = db.query(DocumentModel).filter(
        DocumentModel.deletion_pending == False,
        DocumentModel.deleted_at.is_(None),
    )
    docs = q.all()
    allowed = set()
    for d in docs:
        if d.is_demo:
            allowed.add(d.id)
        elif ctx.is_authenticated:
            if d.owner_user_id == ctx.user_id or (
                d.organisation_id == ctx.organisation_id and ctx.organisation_id != "org_public_demo"
            ):
                allowed.add(d.id)
        else:
            # Unauthenticated demo guest only sees demo docs & public-demo unowned local docs
            if not d.owner_user_id and (not d.organisation_id or d.organisation_id == "org_public_demo"):
                allowed.add(d.id)
    return allowed


class RegisterReq(BaseModel):
    email: str
    password: str
    full_name: str = ""
    organisation_name: str = ""
    consent_accepted: bool = True


class LoginReq(BaseModel):
    email: str
    password: str
    mfa_code: Optional[str] = None


class MfaVerifyReq(BaseModel):
    code: str


class FieldPatchReq(BaseModel):
    field_value: str
    review_status: str = "CORRECTED"


class WorkflowReq(BaseModel):
    workflow_status: str  # NEEDS_REVIEW | APPROVED | REJECTED
    note: str = ""


class ChatReq(BaseModel):
    query: str
    document_id: Optional[str] = None
    top_k: int = 6


class CompareReq(BaseModel):
    document_id_a: str
    document_id_b: str


class RedactReq(BaseModel):
    values: List[str]


class BatchExportReq(BaseModel):
    document_ids: List[str]


class SwitchPlanReq(BaseModel):
    plan_id: str


def build_platform_router(orchestrator, search_engine) -> APIRouter:
    router = APIRouter()

    # ----------------------------------------------------------
    # 1. Authentication, MFA & Sessions
    # ----------------------------------------------------------
    @router.post("/api/v1/auth/register")
    def register_user(req: RegisterReq, db: Session = Depends(get_db)):
        email_clean = req.email.strip().lower()
        if "@" not in email_clean or len(req.password) < 6:
            raise HTTPException(status_code=400, detail="Valid email and password (min 6 chars) required.")
        if not req.consent_accepted:
            raise HTTPException(status_code=400, detail="Privacy/processing consent must be accepted to create an account.")

        if db.query(UserModel).filter(UserModel.email == email_clean).first():
            raise HTTPException(status_code=409, detail="An account with this email already exists.")

        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        org_id = f"org_{uuid.uuid4().hex[:12]}"
        org_name = req.organisation_name.strip() or f"{req.full_name.strip() or email_clean.split('@')[0]}'s Workspace"

        user = UserModel(
            id=user_id,
            email=email_clean,
            full_name=req.full_name.strip() or email_clean.split("@")[0],
            password_hash=hash_password(req.password),
            consent_accepted=True,
            consent_timestamp=datetime.now(timezone.utc),
        )
        org = OrganisationModel(
            id=org_id,
            name=org_name,
            plan_id="free",
            monthly_page_quota=PLANS["free"]["monthly_page_quota"],
            default_retention_days=settings.DEFAULT_RETENTION_DAYS,
        )
        mem = MembershipModel(user_id=user_id, organisation_id=org_id, role="admin")

        sess_id = f"ses_{uuid.uuid4().hex}"
        sess = SessionModel(
            id=sess_id,
            user_id=user_id,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=settings.TOKEN_TTL_SECONDS),
        )

        db.add_all([user, org, mem, sess])
        db.commit()

        token = create_access_token(user_id, org_id, "admin", sess_id)
        log_audit_event(db, user_id, org_id, user_id, "USER_REGISTERED", "SUCCESS", {"role": "admin"})

        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {"id": user_id, "email": email_clean, "full_name": user.full_name, "organisation_id": org_id, "organisation_name": org_name, "role": "admin", "mfa_enabled": False},
        }

    @router.post("/api/v1/auth/login")
    def login_user(req: LoginReq, request: Request, db: Session = Depends(get_db)):
        email_clean = req.email.strip().lower()
        user = db.query(UserModel).filter(UserModel.email == email_clean).first()
        if not user or not verify_password(req.password, user.password_hash):
            log_audit_event(db, email_clean, "org_public_demo", email_clean, "LOGIN_FAILED", "DENIED")
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        if user.mfa_enabled:
            if not req.mfa_code or not verify_totp_code(user.mfa_secret or "", req.mfa_code):
                raise HTTPException(status_code=401, detail="Valid 6-digit MFA code required.")

        mem = db.query(MembershipModel).filter(MembershipModel.user_id == user.id).first()
        org_id = mem.organisation_id if mem else "org_public_demo"
        role = mem.role if mem else "submitter"
        org = db.query(OrganisationModel).filter(OrganisationModel.id == org_id).first()

        sess_id = f"ses_{uuid.uuid4().hex}"
        sess = SessionModel(
            id=sess_id,
            user_id=user.id,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=settings.TOKEN_TTL_SECONDS),
            user_agent=(request.headers.get("user-agent") or "browser")[:200],
        )
        db.add(sess)
        db.commit()

        token = create_access_token(user.id, org_id, role, sess_id)
        log_audit_event(db, user.id, org_id, sess_id, "LOGIN_SUCCESS", "SUCCESS")

        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "id": user.id,
                "email": user.email,
                "full_name": user.full_name,
                "organisation_id": org_id,
                "organisation_name": org.name if org else "Workspace",
                "role": role,
                "mfa_enabled": user.mfa_enabled,
            },
        }

    @router.post("/api/v1/auth/logout")
    def logout_user(ctx: AuthContext = Depends(require_auth), db: Session = Depends(get_db)):
        if ctx.session_id:
            sess = db.query(SessionModel).filter(SessionModel.id == ctx.session_id).first()
            if sess:
                sess.revoked = True
                db.commit()
        log_audit_event(db, ctx.user_id, ctx.organisation_id, ctx.session_id, "LOGOUT", "SUCCESS")
        return {"status": "logged_out"}

    @router.get("/api/v1/auth/me")
    def get_me(ctx: AuthContext = Depends(get_optional_auth), db: Session = Depends(get_db)):
        usage = get_org_usage_summary(ctx.organisation_id, db)
        if not ctx.is_authenticated:
            return {
                "authenticated": False,
                "user": None,
                "organisation_id": ctx.organisation_id,
                "role": "demo_guest",
                "usage": usage,
            }
        user = db.query(UserModel).filter(UserModel.id == ctx.user_id).first()
        org = db.query(OrganisationModel).filter(OrganisationModel.id == ctx.organisation_id).first()
        return {
            "authenticated": True,
            "user": {
                "id": user.id,
                "email": user.email,
                "full_name": user.full_name,
                "mfa_enabled": user.mfa_enabled,
                "consent_timestamp": user.consent_timestamp.isoformat() if user.consent_timestamp else None,
            },
            "organisation_id": ctx.organisation_id,
            "organisation_name": org.name if org else "Workspace",
            "role": ctx.role,
            "usage": usage,
        }

    @router.post("/api/v1/auth/mfa/setup")
    def setup_mfa(ctx: AuthContext = Depends(require_auth), db: Session = Depends(get_db)):
        user = db.query(UserModel).filter(UserModel.id == ctx.user_id).first()
        secret = generate_totp_secret()
        user.mfa_secret = secret
        db.commit()
        uri = f"otpauth://totp/Scan2Search:{user.email}?secret={secret}&issuer=Scan2Search"
        return {"secret": secret, "otpauth_uri": uri}

    @router.post("/api/v1/auth/mfa/enable")
    def enable_mfa(req: MfaVerifyReq, ctx: AuthContext = Depends(require_auth), db: Session = Depends(get_db)):
        user = db.query(UserModel).filter(UserModel.id == ctx.user_id).first()
        if not user.mfa_secret or not verify_totp_code(user.mfa_secret, req.code):
            raise HTTPException(status_code=400, detail="Invalid 6-digit TOTP code.")
        user.mfa_enabled = True
        db.commit()
        log_audit_event(db, ctx.user_id, ctx.organisation_id, user.id, "MFA_ENABLED", "SUCCESS")
        return {"mfa_enabled": True}

    # ----------------------------------------------------------
    # 2. Explainable Fields, Review & Workflow Automation
    # ----------------------------------------------------------
    @router.get("/api/v1/documents/{document_id}/fields")
    def list_document_fields(
        document_id: str,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db)
        fields = db.query(ExtractedFieldModel).filter(ExtractedFieldModel.document_id == document_id).all()
        return [
            {
                "field_id": f.id,
                "page_number": f.page_number,
                "field_name": f.field_name,
                "original_value": f.original_value,
                "field_value": f.field_value,
                "confidence": f.confidence,
                "needs_review": f.needs_review,
                "flag_reason": f.flag_reason,
                "review_status": f.review_status,
                "reviewed_by": f.reviewed_by,
                "bbox": f.bbox_json,
                "updated_at": f.updated_at.isoformat() if f.updated_at else None,
            }
            for f in fields
        ]

    @router.patch("/api/v1/documents/{document_id}/fields/{field_id}")
    def update_extracted_field(
        document_id: str,
        field_id: int,
        req: FieldPatchReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db, require_write=True)

        fld = db.query(ExtractedFieldModel).filter(
            ExtractedFieldModel.id == field_id,
            ExtractedFieldModel.document_id == document_id,
        ).first()
        if not fld:
            raise HTTPException(status_code=404, detail="Extracted field not found.")

        if req.review_status not in ("VERIFIED", "CORRECTED", "PENDING"):
            raise HTTPException(status_code=400, detail="Invalid review_status.")

        # Preserve original_value; update reviewed value only
        fld.field_value = req.field_value.strip()
        fld.review_status = req.review_status
        fld.needs_review = req.review_status == "PENDING"
        fld.reviewed_by = ctx.user_id or "reviewer"
        fld.updated_at = datetime.now(timezone.utc)
        db.commit()

        log_audit_event(
            db,
            ctx.user_id,
            doc.organisation_id,
            document_id,
            "FIELD_CORRECTED",
            "SUCCESS",
            {"field_id": field_id, "field_name": fld.field_name, "review_status": fld.review_status},
        )
        return {
            "field_id": fld.id,
            "field_name": fld.field_name,
            "original_value": fld.original_value,
            "field_value": fld.field_value,
            "review_status": fld.review_status,
            "needs_review": fld.needs_review,
        }

    @router.post("/api/v1/documents/{document_id}/workflow")
    def update_document_workflow(
        document_id: str,
        req: WorkflowReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db, require_write=True)

        target_state = req.workflow_status.upper()
        if target_state not in ("SUBMITTED", "NEEDS_REVIEW", "APPROVED", "REJECTED"):
            raise HTTPException(status_code=400, detail="Invalid workflow state.")

        if target_state in ("APPROVED", "REJECTED") and ctx.is_authenticated and ctx.role == "submitter":
            raise HTTPException(status_code=403, detail="Role 'submitter' cannot approve or reject documents; reviewer/approver/admin required.")

        prev_state = doc.workflow_status
        doc.workflow_status = target_state
        db.commit()

        log_audit_event(
            db,
            ctx.user_id,
            doc.organisation_id,
            document_id,
            "WORKFLOW_TRANSITION",
            "SUCCESS",
            {"from": prev_state, "to": target_state, "note": req.note[:120]},
        )
        return {"document_id": doc.id, "workflow_status": doc.workflow_status}

    # ----------------------------------------------------------
    # 3. Chat With Your Documents (Tenant-Isolated Grounded RAG)
    # ----------------------------------------------------------
    @router.post("/api/v1/chat")
    def chat_with_documents(
        req: ChatReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        allowed_ids = get_authorized_doc_ids(ctx, db)
        if req.document_id and req.document_id not in allowed_ids:
            log_audit_event(db, ctx.user_id, ctx.organisation_id, req.document_id, "CHAT_ACCESS_DENIED", "DENIED")
            raise HTTPException(status_code=403, detail="Access denied to the requested document.")

        resp = answer_document_question(
            query=req.query,
            search_engine=search_engine,
            authorized_doc_ids=allowed_ids,
            target_document_id=req.document_id,
            top_k=req.top_k,
            db=db,
        )
        log_audit_event(db, ctx.user_id, ctx.organisation_id, req.document_id, "DOCUMENT_CHAT_QUERY", "SUCCESS", {"evidence_found": resp["evidence_found"]})
        return resp

    # ----------------------------------------------------------
    # 4. Smart Document Comparison
    # ----------------------------------------------------------
    @router.post("/api/v1/compare")
    def compare_two_documents(
        req: CompareReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc_a = db.query(DocumentModel).filter(DocumentModel.id == req.document_id_a).first()
        doc_b = db.query(DocumentModel).filter(DocumentModel.id == req.document_id_b).first()
        assert_document_access(doc_a, ctx, db)
        assert_document_access(doc_b, ctx, db)

        diff = compare_documents(doc_a, doc_b)
        log_audit_event(db, ctx.user_id, ctx.organisation_id, f"{doc_a.id}:{doc_b.id}", "DOCUMENT_COMPARED", "SUCCESS")
        return diff

    # ----------------------------------------------------------
    # 5. Batch Upload & Excel (.xlsx) Export Automation
    # ----------------------------------------------------------
    @router.post("/api/v1/process/batch")
    async def process_batch_documents(
        files: List[UploadFile] = File(...),
        reliability_threshold: Optional[float] = Form(None),
        retention_mode: str = Form("standard"),
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="Batch limit is 10 files per request.")
        if reliability_threshold is not None:
            orchestrator.reliability_analyzer.threshold = reliability_threshold

        results = []
        rejected = []

        for f in files:
            raw = await f.read()
            check = validate_and_screen_upload(f.filename or "upload.bin", raw)
            if not check.valid:
                log_audit_event(db, ctx.user_id, ctx.organisation_id, None, "UPLOAD_QUARANTINED", "REJECTED", {"filename": f.filename, "reason": check.reason})
                rejected.append({"filename": f.filename, "reason": check.reason, "quarantined": bool(check.quarantined_path)})
                continue

            try:
                check_and_enforce_quota(ctx.organisation_id, check.page_count, db)
            except HTTPException as q_err:
                rejected.append({"filename": f.filename, "reason": q_err.detail})
                continue

            doc_id = str(uuid.uuid4())
            target_path = Path(UPLOAD_DIR) / f"{doc_id}_{Path(f.filename or 'doc.pdf').name}"
            target_path.write_bytes(raw)
            try:
                res = orchestrator.process_file(
                    str(target_path),
                    document_id=doc_id,
                    owner_user_id=ctx.user_id,
                    organisation_id=ctx.organisation_id,
                    is_demo=not ctx.is_authenticated,
                    retention_mode=retention_mode,
                )
                search_engine.index_document_result(res)
                record_usage(db, ctx.user_id, ctx.organisation_id, doc_id, res["page_count"], len(raw), "batch_ocr")
                results.append({"document_id": doc_id, "filename": f.filename, "page_count": res["page_count"], "reliability_score": res["reliability_score"], "overall_reliability": res["overall_reliability"]})
            except Exception as exc:
                rejected.append({"filename": f.filename, "reason": str(exc)})

        return {"processed_count": len(results), "rejected_count": len(rejected), "processed": results, "rejected": rejected}

    @router.post("/api/v1/export/batch-xlsx")
    def export_batch_xlsx(
        req: BatchExportReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        if not req.document_ids:
            raise HTTPException(status_code=400, detail="Select at least one document ID to export.")
        docs = []
        for did in req.document_ids:
            d = db.query(DocumentModel).filter(DocumentModel.id == did).first()
            assert_document_access(d, ctx, db)
            docs.append(d)

        xlsx_bytes = build_excel_workbook(docs)
        log_audit_event(db, ctx.user_id, ctx.organisation_id, ",".join(req.document_ids), "BATCH_XLSX_EXPORTED", "SUCCESS")
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="Scan2Search_Export.xlsx"'},
        )

    # ----------------------------------------------------------
    # 6. Privacy, PII Detection, Irreversible Redaction & Deletion
    # ----------------------------------------------------------
    @router.get("/api/v1/documents/{document_id}/pii")
    def scan_document_pii(
        document_id: str,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db)
        findings = detect_pii_in_document(doc)
        return {"document_id": document_id, "finding_count": len(findings), "findings": findings}

    @router.post("/api/v1/documents/{document_id}/redact")
    def redact_document(
        document_id: str,
        req: RedactReq,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db, require_write=True)
        res = apply_irreversible_redaction(doc, req.values, db, ctx.user_id or "user")
        # Rebuild vector store for redacted document cleanly
        search_engine.remove_document(document_id)
        return {"status": "redacted", **res}

    @router.delete("/api/v1/documents/{document_id}")
    def delete_document_endpoint(
        document_id: str,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db, require_write=True)
        res = delete_document_completely(doc, db, search_engine, ctx.user_id or "user")
        return {"status": "deleted", **res}

    @router.get("/api/v1/documents/{document_id}/signed-download")
    def issue_signed_download_url(
        document_id: str,
        preset: str = "magic",
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
        assert_document_access(doc, ctx, db)
        sig = create_signed_url_token(document_id, action="download", user_id=ctx.user_id)
        return {
            "signed_url": f"/api/v1/documents/{document_id}/clean-pdf?preset={preset}&sig={sig}",
            "expires_in_seconds": settings.SIGNED_URL_TTL_SECONDS,
        }

    @router.get("/api/v1/privacy/overview")
    def privacy_control_overview(
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        allowed_ids = get_authorized_doc_ids(ctx, db)
        docs = db.query(DocumentModel).filter(DocumentModel.id.in_(allowed_ids)).order_by(DocumentModel.created_at.desc()).all() if allowed_ids else []
        sessions = []
        if ctx.is_authenticated and ctx.user_id:
            s_rows = db.query(SessionModel).filter(SessionModel.user_id == ctx.user_id, SessionModel.revoked == False).all()
            sessions = [
                {"session_id": s.id, "user_agent": s.user_agent, "expires_at": s.expires_at.isoformat()}
                for s in s_rows
            ]

        return {
            "dpdp_notice": {
                "controller": "Scan2Search Workspace",
                "purpose": "Document OCR restoration, structured field extraction, reliability verification, and private semantic retrieval.",
                "ai_training_opt_in": False,
                "ai_training_policy": "Customer documents are NEVER used for model training by default.",
                "default_retention_days": settings.DEFAULT_RETENTION_DAYS,
                "temporary_mode_hours": settings.TEMP_MODE_HOURS,
                "grievance_contact": "privacy@scan2search-local.example (Update before public deployment)",
            },
            "stored_documents": [
                {
                    "id": d.id,
                    "filename": d.filename,
                    "retention_mode": d.retention_mode or "standard",
                    "retention_expires_at": d.retention_expires_at.isoformat() if d.retention_expires_at else None,
                    "redacted": bool(d.redacted),
                    "is_demo": bool(d.is_demo),
                }
                for d in docs
            ],
            "active_sessions": sessions,
        }

    @router.delete("/api/v1/auth/sessions/{session_id}")
    def revoke_session(session_id: str, ctx: AuthContext = Depends(require_auth), db: Session = Depends(get_db)):
        sess = db.query(SessionModel).filter(SessionModel.id == session_id, SessionModel.user_id == ctx.user_id).first()
        if not sess:
            raise HTTPException(status_code=404, detail="Session not found.")
        sess.revoked = True
        db.commit()
        log_audit_event(db, ctx.user_id, ctx.organisation_id, session_id, "SESSION_REVOKED", "SUCCESS")
        return {"revoked": True}

    # ----------------------------------------------------------
    # 7. Plans, Billing & Usage Metering
    # ----------------------------------------------------------
    @router.get("/api/v1/billing/summary")
    def billing_summary(ctx: AuthContext = Depends(get_optional_auth), db: Session = Depends(get_db)):
        usage = get_org_usage_summary(ctx.organisation_id, db)
        return {"usage": usage, "plans": list(PLANS.values())}

    @router.post("/api/v1/billing/switch-plan")
    def switch_plan_local(req: SwitchPlanReq, ctx: AuthContext = Depends(require_auth), db: Session = Depends(get_db)):
        if req.plan_id not in PLANS:
            raise HTTPException(status_code=400, detail="Unknown plan ID.")
        org = db.query(OrganisationModel).filter(OrganisationModel.id == ctx.organisation_id).first()
        if not org:
            raise HTTPException(status_code=404, detail="Organisation not found.")
        org.plan_id = req.plan_id
        org.monthly_page_quota = PLANS[req.plan_id]["monthly_page_quota"]
        db.commit()
        log_audit_event(db, ctx.user_id, ctx.organisation_id, req.plan_id, "PLAN_CHANGED_LOCAL", "SUCCESS", {"plan": req.plan_id})
        return get_org_usage_summary(ctx.organisation_id, db)

    @router.post("/api/v1/billing/webhook")
    async def billing_webhook(request: Request, db: Session = Depends(get_db)):
        raw = await request.body()
        sig = request.headers.get("X-Razorpay-Signature")
        payload = await request.json()
        return process_payment_webhook(
            db=db,
            webhook_event_id=payload.get("event_id", str(uuid.uuid4())),
            organisation_id=payload["organisation_id"],
            plan_id=payload["plan_id"],
            raw_body=raw,
            signature_header=sig,
        )

    # ----------------------------------------------------------
    # 8. Audit & Admin Console
    # ----------------------------------------------------------
    @router.get("/api/v1/audit-events")
    def list_audit_events(ctx: AuthContext = Depends(get_optional_auth), db: Session = Depends(get_db)):
        q = db.query(AuditEventModel).filter(AuditEventModel.organisation_id == ctx.organisation_id)
        rows = q.order_by(AuditEventModel.timestamp.desc()).limit(50).all()
        return [
            {
                "id": r.id,
                "actor_id": r.actor_id,
                "resource_id": r.resource_id,
                "action": r.action,
                "outcome": r.outcome,
                "details": r.details_json,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            }
            for r in rows
        ]

    @router.get("/api/v1/admin/overview")
    def admin_overview(ctx: AuthContext = Depends(get_optional_auth), db: Session = Depends(get_db)):
        allowed_ids = get_authorized_doc_ids(ctx, db)
        jobs = (
            db.query(ProcessingJobModel)
            .filter(ProcessingJobModel.organisation_id == ctx.organisation_id)
            .order_by(ProcessingJobModel.started_at.desc())
            .limit(20)
            .all()
        )
        return {
            "organisation_id": ctx.organisation_id,
            "role": ctx.role,
            "accessible_documents": len(allowed_ids),
            "usage": get_org_usage_summary(ctx.organisation_id, db),
            "recent_jobs": [
                {
                    "job_id": j.id,
                    "document_id": j.document_id,
                    "status": j.status,
                    "stage": j.stage,
                    "started_at": j.started_at.isoformat() if j.started_at else None,
                    "completed_at": j.completed_at.isoformat() if j.completed_at else None,
                }
                for j in jobs
            ],
        }

    # ----------------------------------------------------------
    # 9. Asynchronous Worker Job Queue Endpoints (Upgrade Guide Section 4)
    # ----------------------------------------------------------
    def _run_async_document_job(
        job_id: str,
        file_id: str,
        target_path_str: str,
        file_size: int,
        threshold: Optional[float],
        retention_mode: str,
        user_id: Optional[str],
        organisation_id: str,
        is_demo: bool,
    ) -> None:
        from app.database.connection import SessionLocal

        db_job = SessionLocal()
        try:
            job_rec = db_job.query(ProcessingJobModel).filter(ProcessingJobModel.id == job_id).first()
            if job_rec:
                job_rec.status = "RUNNING"
                job_rec.stage = "CLEAR_AND_EXTRACT"
                db_job.commit()

            if threshold is not None:
                orchestrator.reliability_analyzer.threshold = threshold

            result = orchestrator.process_file(
                target_path_str,
                document_id=file_id,
                owner_user_id=user_id,
                organisation_id=organisation_id,
                is_demo=is_demo,
                retention_mode=retention_mode,
            )
            search_engine.index_document_result(result)
            record_usage(db_job, user_id, organisation_id, file_id, result["page_count"], file_size, "async_job_upload")
            log_audit_event(db_job, user_id, organisation_id, file_id, "ASYNC_JOB_COMPLETED", "SUCCESS", {"job_id": job_id, "pages": result["page_count"]})

            job_rec = db_job.query(ProcessingJobModel).filter(ProcessingJobModel.id == job_id).first()
            if job_rec:
                job_rec.status = "COMPLETED"
                job_rec.stage = "INDEXED"
                job_rec.completed_at = datetime.now(timezone.utc)
                db_job.commit()
        except Exception as exc:
            job_rec = db_job.query(ProcessingJobModel).filter(ProcessingJobModel.id == job_id).first()
            if job_rec:
                job_rec.status = "FAILED"
                job_rec.error_code = str(exc)[:240]
                job_rec.completed_at = datetime.now(timezone.utc)
                db_job.commit()
        finally:
            db_job.close()

    @router.post("/api/v1/jobs/process", status_code=202)
    async def enqueue_document_job(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        reliability_threshold: Optional[float] = Form(None),
        retention_mode: str = Form("standard"),
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        raw_bytes = await file.read()
        check = validate_and_screen_upload(file.filename or "upload.bin", raw_bytes)
        if not check.valid:
            log_audit_event(db, ctx.user_id, ctx.organisation_id, None, "UPLOAD_REJECTED", "DENIED", {"reason": check.reason})
            raise HTTPException(status_code=400, detail=check.reason)

        check_and_enforce_quota(ctx.organisation_id, check.page_count, db)

        file_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        safe_name = Path(file.filename or "document.pdf").name
        target_path = Path(UPLOAD_DIR) / f"{file_id}_{safe_name}"
        target_path.write_bytes(raw_bytes)

        db.add(ProcessingJobModel(
            id=job_id,
            document_id=file_id,
            organisation_id=ctx.organisation_id,
            status="QUEUED",
            stage="QUEUED",
            started_at=datetime.now(timezone.utc),
        ))
        db.commit()

        background_tasks.add_task(
            _run_async_document_job,
            job_id,
            file_id,
            str(target_path),
            len(raw_bytes),
            reliability_threshold,
            retention_mode if retention_mode in ("standard", "temporary") else "standard",
            ctx.user_id,
            ctx.organisation_id,
            not ctx.is_authenticated,
        )
        return {
            "job_id": job_id,
            "document_id": file_id,
            "status": "QUEUED",
            "status_url": f"/api/v1/jobs/{job_id}",
        }

    @router.get("/api/v1/jobs/{job_id}")
    def get_job_status(
        job_id: str,
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        job = db.query(ProcessingJobModel).filter(ProcessingJobModel.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Processing job not found.")
        if job.organisation_id != ctx.organisation_id and ctx.is_authenticated:
            raise HTTPException(status_code=403, detail="Access denied for job.")
        return {
            "job_id": job.id,
            "document_id": job.document_id,
            "status": job.status,
            "stage": job.stage,
            "error_code": job.error_code,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "result_url": f"/api/v1/documents/{job.document_id}" if job.status == "COMPLETED" else None,
        }

    # ----------------------------------------------------------
    # 10. Cross-Document Reconciliation, Vendor Ledger & Provider Registry
    # ----------------------------------------------------------
    @router.get("/api/v1/reconcile/overview")
    def reconcile_overview(
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        allowed_ids = get_authorized_doc_ids(ctx, db)
        return build_reconciliation_overview(db, allowed_ids)

    @router.get("/api/v1/reconcile/export")
    def export_reconciliation_xlsx(
        ctx: AuthContext = Depends(get_optional_auth),
        db: Session = Depends(get_db),
    ):
        allowed_ids = get_authorized_doc_ids(ctx, db)
        overview = build_reconciliation_overview(db, allowed_ids)
        xlsx_bytes = build_reconciliation_excel(overview)
        log_audit_event(db, ctx.user_id, ctx.organisation_id, None, "RECONCILE_XLSX_EXPORTED", "SUCCESS", {"docs": len(allowed_ids)})
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="Scan2Search_Reconciliation_Report.xlsx"'},
        )

    @router.get("/api/v1/providers")
    def list_extraction_providers():
        return {"providers": orchestrator.provider_registry.list_status()}

    return router
