import re
from typing import Any, Dict, List, Optional


def _extract_amount(val: str) -> Optional[float]:
    if not val:
        return None
    cleaned = re.sub(r"[^\d.\-]", "", val.replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


class DocumentValidator:
    """
    Post-extraction Schema, Arithmetic & Digit-Integrity Validator
    (Section 4 Stage 6 & Section 2 'verify that digits are not altered' in Upgrade Guide).
    """

    PAN_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
    GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
    IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
    EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")

    def validate(
        self,
        ocr_lines: List[Any],
        tables: List[Any],
        key_values: List[Any],
        raw_digit_tokens: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        warnings: List[str] = []

        kv_map: Dict[str, str] = {}
        for kv in key_values or []:
            k = (getattr(kv, "key", "") or "").strip().lower()
            v = (getattr(kv, "value", "") or "").strip()
            if k and v:
                kv_map[k] = v

        # 1. Invoice / Financial Arithmetic Cross-Check (Subtotal + Tax ~= Total)
        sub_val = None
        tax_val = None
        tot_val = None
        for k, v in kv_map.items():
            amt = _extract_amount(v)
            if amt is None:
                continue
            if "subtotal" in k or "sub total" in k or "taxable" in k:
                sub_val = amt
            elif "tax" in k or "gst" in k or "vat" in k:
                if "rate" not in k and "%" not in v:
                    tax_val = amt
            elif k in ("total", "total due", "grand total", "amount due", "balance due", "net total", "invoice total"):
                tot_val = amt

        if sub_val is not None and tot_val is not None:
            expected_total = sub_val + (tax_val or 0.0)
            diff = abs(expected_total - tot_val)
            tol = max(1.0, tot_val * 0.025)
            passed = diff <= tol
            checks.append({
                "check": "financial_arithmetic",
                "passed": passed,
                "detail": f"Subtotal ({sub_val:.2f}) + Tax ({(tax_val or 0.0):.2f}) vs Total ({tot_val:.2f})",
            })
            if not passed:
                warnings.append(
                    f"Arithmetic check mismatch: subtotal+tax={expected_total:.2f} differs from total={tot_val:.2f}; verify amounts."
                )

        # 2. Structured Schema / Format Checks (Email, PAN, GSTIN, IFSC)
        schema_failures = 0
        for kv in key_values or []:
            k = (getattr(kv, "key", "") or "").strip().lower()
            v = (getattr(kv, "value", "") or "").strip()
            if not v:
                continue
            if "email" in k and not self.EMAIL_RE.match(v):
                schema_failures += 1
                warnings.append(f"Field '{getattr(kv, 'key', '')}' failed email format check.")
            elif k == "pan" and not self.PAN_RE.match(v.upper()):
                schema_failures += 1
                warnings.append(f"Field '{getattr(kv, 'key', '')}' failed PAN format check.")
            elif "gstin" in k and not self.GSTIN_RE.match(v.upper()):
                schema_failures += 1
                warnings.append(f"Field '{getattr(kv, 'key', '')}' failed GSTIN format check.")
            elif "ifsc" in k and not self.IFSC_RE.match(v.upper()):
                schema_failures += 1
                warnings.append(f"Field '{getattr(kv, 'key', '')}' failed IFSC format check.")

        checks.append({
            "check": "field_schema_formats",
            "passed": schema_failures == 0,
            "failures": schema_failures,
        })

        # 3. Critical Numeric Field Confidence & Digit Integrity Check
        low_conf_numeric = 0
        for kv in key_values or []:
            v = (getattr(kv, "value", "") or "").strip()
            conf = float(getattr(kv, "confidence", 1.0))
            if re.search(r"\d", v) and conf < 0.72:
                low_conf_numeric += 1
                if hasattr(kv, "needs_review"):
                    kv.needs_review = True
                if hasattr(kv, "flag_reason") and not kv.flag_reason:
                    kv.flag_reason = f"Numeric value '{getattr(kv, 'key', '')}' has low OCR certainty ({round(conf*100)}%); requires human verification."

        if low_conf_numeric > 0:
            warnings.append(f"{low_conf_numeric} numeric field(s) have confidence < 72% and require human verification.")

        # 4. Pre- vs Post-Clear Digit Alteration Check (optional comparison)
        digit_preserved = True
        if raw_digit_tokens:
            post_joined = " ".join((getattr(l, "text", "") or "") for l in (ocr_lines or []))
            post_digits = set(re.findall(r"\d{3,}", post_joined))
            raw_set = set(t for t in raw_digit_tokens if len(t) >= 3)
            if raw_set and post_digits:
                overlap = len(raw_set & post_digits) / max(1, len(raw_set))
                digit_preserved = overlap >= 0.5
                checks.append({
                    "check": "digit_conservation_post_clearing",
                    "passed": digit_preserved,
                    "overlap_ratio": round(overlap, 3),
                })
                if not digit_preserved:
                    warnings.append("Numeric token mismatch detected after clearing; routed for human review.")

        return {
            "validation_passed": len(warnings) == 0,
            "checks": checks,
            "warnings": warnings,
        }
