import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, Header, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.database.models import (
    AuditEventModel,
    DocumentModel,
    MembershipModel,
    OrganisationModel,
    SessionModel,
    UserModel,
)


@dataclass
class AuthContext:
    user_id: Optional[str]
    email: Optional[str]
    organisation_id: str
    role: str
    session_id: Optional[str]
    is_authenticated: bool


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64d(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def hash_password(password: str) -> str:
    """Memory-hard scrypt password hashing with random 16-byte per-user salt."""
    salt = os.urandom(16)
    n, r, p = 16384, 8, 1
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${_b64e(salt)}${_b64e(dk)}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = _b64d(parts[4])
        expected = _b64d(parts[5])
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def compute_totp_code(secret: str, for_time: Optional[int] = None) -> str:
    pad = "=" * (-len(secret) % 8)
    key = base64.b32decode(secret.upper() + pad)
    counter = int((for_time or time.time()) // 30)
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = (struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code_int:06d}"


def verify_totp_code(secret: str, code: str) -> bool:
    if not secret or not code:
        return False
    cleaned = code.strip().replace(" ", "")
    now = int(time.time())
    for delta in (-30, 0, 30):
        if hmac.compare_digest(compute_totp_code(secret, now + delta), cleaned):
            return True
    return False


def _sign_payload(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    p_b64 = _b64e(raw)
    sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), p_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{p_b64}.{_b64e(sig)}"


def _verify_signed_payload(token: str) -> Optional[Dict[str, Any]]:
    try:
        if "." not in token:
            return None
        p_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), p_b64.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(_b64d(sig_b64), expected_sig):
            return None
        data = json.loads(_b64d(p_b64).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        return data
    except Exception:
        return None


def create_access_token(user_id: str, organisation_id: str, role: str, session_id: str) -> str:
    payload = {
        "sub": user_id,
        "org": organisation_id,
        "role": role,
        "jti": session_id,
        "exp": int(time.time()) + settings.TOKEN_TTL_SECONDS,
    }
    return _sign_payload(payload)


def create_signed_url_token(document_id: str, action: str = "download", user_id: Optional[str] = None) -> str:
    payload = {
        "doc": document_id,
        "act": action,
        "uid": user_id or "guest",
        "exp": int(time.time()) + settings.SIGNED_URL_TTL_SECONDS,
    }
    return _sign_payload(payload)


def verify_signed_url_token(token: str, document_id: str, action: str = "download") -> Optional[Dict[str, Any]]:
    data = _verify_signed_payload(token)
    if not data:
        return None
    if data.get("doc") != document_id or data.get("act") != action:
        return None
    return data


def log_audit_event(
    db: Session,
    actor_id: Optional[str],
    organisation_id: Optional[str],
    resource_id: Optional[str],
    action: str,
    outcome: str = "SUCCESS",
    details: Optional[Dict[str, Any]] = None,
):
    """Logs security-relevant events without ever persisting document text, tokens, or passwords."""
    safe_details = {}
    if details:
        for k, v in details.items():
            kl = k.lower()
            if any(bad in kl for bad in ("password", "secret", "token", "text", "content", "aadhaar", "pan")):
                continue
            safe_details[k] = v
    ev = AuditEventModel(
        actor_id=actor_id or "anonymous",
        organisation_id=organisation_id or "org_public_demo",
        resource_id=resource_id,
        action=action,
        outcome=outcome,
        details_json=safe_details,
        timestamp=datetime.now(timezone.utc),
    )
    db.add(ev)
    db.commit()


def ensure_default_demo_org(db: Session) -> OrganisationModel:
    org = db.query(OrganisationModel).filter(OrganisationModel.id == "org_public_demo").first()
    if not org:
        org = OrganisationModel(
            id="org_public_demo",
            name="Public Demo Workspace",
            plan_id="free",
            monthly_page_quota=30,
            default_retention_days=30,
            review_threshold=settings.RELIABILITY_THRESHOLD,
        )
        db.add(org)
        db.commit()
    return org


def get_optional_auth(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> AuthContext:
    ensure_default_demo_org(db)
    raw_token = None
    if authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    elif token:
        raw_token = token.strip()

    if not raw_token:
        return AuthContext(
            user_id=None,
            email=None,
            organisation_id="org_public_demo",
            role="submitter",
            session_id=None,
            is_authenticated=False,
        )

    payload = _verify_signed_payload(raw_token)
    if not payload or "sub" not in payload or "jti" not in payload:
        raise HTTPException(status_code=401, detail="Invalid or expired authentication token.")

    sess = db.query(SessionModel).filter(SessionModel.id == payload["jti"]).first()
    if not sess or sess.revoked:
        raise HTTPException(status_code=401, detail="Session has been revoked or expired.")

    exp_dt = sess.expires_at
    if exp_dt.tzinfo is None:
        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
    if exp_dt < datetime.now(timezone.utc):
        raise HTTPException(status_code=401, detail="Session expired.")

    user = db.query(UserModel).filter(UserModel.id == payload["sub"], UserModel.status == "ACTIVE").first()
    if not user:
        raise HTTPException(status_code=401, detail="Account inactive or not found.")

    mem = db.query(MembershipModel).filter(
        MembershipModel.user_id == user.id,
        MembershipModel.organisation_id == payload.get("org"),
    ).first()
    role = mem.role if mem else payload.get("role", "submitter")

    return AuthContext(
        user_id=user.id,
        email=user.email,
        organisation_id=payload.get("org", "org_public_demo"),
        role=role,
        session_id=sess.id,
        is_authenticated=True,
    )


def require_auth(ctx: AuthContext = Depends(get_optional_auth)) -> AuthContext:
    if not ctx.is_authenticated or not ctx.user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return ctx


def assert_document_access(
    doc: Optional[DocumentModel],
    ctx: AuthContext,
    db: Session,
    require_write: bool = False,
    allow_signed: Optional[str] = None,
    signed_action: str = "download",
) -> DocumentModel:
    """Enforces strict server-side tenant isolation on every document operation."""
    if not doc or doc.deletion_pending or doc.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Document not found or deleted.")

    if allow_signed:
        signed_data = verify_signed_url_token(allow_signed, doc.id, action=signed_action)
        if signed_data:
            return doc

    # Public sample/demo documents are readable in workspace; unauthenticated guests can also manage unowned demo docs
    if doc.is_demo and (not require_write or (not ctx.is_authenticated and not doc.owner_user_id)):
        return doc

    # Legacy or public-demo unowned documents are accessible in unauthenticated demo session
    if not doc.owner_user_id and (not doc.organisation_id or doc.organisation_id == "org_public_demo") and not ctx.is_authenticated:
        return doc

    # Strict cross-tenant check
    is_owner = ctx.is_authenticated and (doc.owner_user_id == ctx.user_id)
    is_same_org = ctx.is_authenticated and (doc.organisation_id == ctx.organisation_id) and (ctx.organisation_id != "org_public_demo")

    if is_owner or is_same_org:
        return doc

    log_audit_event(
        db,
        actor_id=ctx.user_id,
        organisation_id=ctx.organisation_id,
        resource_id=doc.id,
        action="ACCESS_DENIED",
        outcome="DENIED",
        details={"reason": "cross_tenant_or_unauthenticated_access"},
    )
    raise HTTPException(status_code=403, detail="Access denied: document belongs to another user or organisation.")
