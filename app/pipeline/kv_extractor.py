import re
from typing import List, Dict, Any, Optional
from app.pipeline.ocr_engine import OCRLine

class ExtractedKeyValue:
    def __init__(
        self,
        key: str,
        value: str,
        confidence: float,
        relation_type: str = "HORIZONTAL",
        key_bbox: Optional[List[float]] = None,
        val_bbox: Optional[List[float]] = None
    ):
        self.key = key.strip()
        self.value = value.strip()
        self.confidence = float(confidence)
        self.relation_type = relation_type # INLINE, HORIZONTAL, VERTICAL, MULTILINE
        self.key_bbox = key_bbox or [0, 0, 0, 0]
        self.val_bbox = val_bbox or [0, 0, 0, 0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "confidence": round(self.confidence, 3),
            "relation_type": self.relation_type,
            "key_bbox": [round(c, 1) for c in self.key_bbox],
            "val_bbox": [round(c, 1) for c in self.val_bbox]
        }

class KeyValueExtractor:
    COMMON_KEY_PATTERNS = [
        # Invoices, Commerce & Billing
        r"(invoice\s*(?:no|number|#|code)?)",
        r"(invoice\s*date|due\s*date|order\s*date|delivery\s*date|service\s*date|date)",
        r"(grand\s*total|total\s*due|amount\s*due|balance\s*due|total\s*paid|subtotal|total)",
        r"(tax\s*(?:id|amount|#|rate)?|vat\s*(?:no|#)?|gst\s*(?:in|no|#)?)",
        r"(vendor|supplier|bill\s*to|ship\s*to|client|customer(?:\s*name)?)",
        r"(po\s*(?:no|number|#)?|order\s*(?:no|#|id)?|quote\s*(?:no|#)?)",
        r"(payment\s*(?:terms|method|mode|status)?|terms|currency)",
        r"(discount|shipping(?:\s*(?:fee|cost|charge))?|handling)",
        r"(phone|email|website|address|account\s*(?:no|number|#)?)",
        
        # Medical & Healthcare
        r"(patient(?:\s*name)?|mrn(?:\s*/\s*patient\s*id)?|patient\s*id)",
        r"(date\s*of\s*birth|dob|age|gender|sex)",
        r"(collection\s*date|test\s*date|specimen\s*date)",
        r"(ordering\s*physician|physician|doctor|attending|pathologist)",
        r"(report\s*status|specimen(?:\s*type)?|facility|clinic|hospital)",
        r"(diagnosis|assessment|clinical\s*flag)",
        
        # Corporate & Financial
        r"(company(?:\s*name)?|cin|pan|registration\s*(?:no|#)?)",
        r"(period\s*ended|fiscal\s*year|statement\s*date)",
        r"(bank(?:\s*name)?|iban|swift(?:\s*code)?|routing\s*(?:no|#)?)",

        # Government, Civic & Welfare Schemes
        r"(applicant(?:\s*name)?|beneficiary(?:\s*name)?|candidate(?:\s*name)?|name)",
        r"(annual\s*family\s*income|family\s*income|annual\s*income|income(?:\s*limit)?)",
        r"(occupation|profession|employment(?:\s*status)?)",
        r"(family\s*members|household\s*size|dependents|no\s*of\s*members)",
        r"(document\s*id|application\s*(?:no|number|id|#)|registration\s*(?:no|#)?|doc\s*id)",
        r"(scheme\s*name|welfare\s*scheme|program(?:\s*name)?|benefit(?:\s*type)?)",
        r"(state|district|province|village|pin\s*code|pincode|postal\s*code)",
        r"(aadhaar(?:\s*(?:no|number|#|card))?|uidai|voter\s*id|ration\s*card(?:\s*(?:no|#))?)",
        r"(income\s*certificate|residence\s*proof|caste|category|social\s*status)",
        r"(signature|office\s*stamp|verification\s*status|eligibility)"
    ]

    def __init__(self):
        self.compiled_keys = [re.compile(p, re.IGNORECASE) for p in self.COMMON_KEY_PATTERNS]

    def extract_key_values(self, ocr_lines: List[OCRLine]) -> List[ExtractedKeyValue]:
        """Extracts high-precision key-value pairs from document lines using inline, horizontal, and vertical relations."""
        pairs: List[ExtractedKeyValue] = []
        consumed_line_indices = set()
        seen_keys = {}

        # Pass 1: Inline Key-Value extraction (including multiple pairs on one line e.g. "Doc ID: 123  Date: 14/08/2026")
        for i, line in enumerate(ocr_lines):
            text = line.text.strip()
            # Check for multiple colon-delimited pairs on same line
            multi_matches = list(re.finditer(r"([A-Za-z\s/#]{2,30})\s*:\s*([^:]+?)(?=\s+[A-Za-z\s/#]{2,30}\s*:|$)", text))
            if len(multi_matches) > 1:
                matched_any = False
                for m in multi_matches:
                    k_cand = self._clean_key(m.group(1))
                    v_cand = m.group(2).strip()
                    if self._is_likely_key(k_cand, raw_text=m.group(1)) and len(v_cand) > 0:
                        pair = ExtractedKeyValue(
                            key=k_cand,
                            value=v_cand,
                            confidence=line.confidence,
                            relation_type="INLINE",
                            key_bbox=line.bbox,
                            val_bbox=line.bbox
                        )
                        pairs.append(pair)
                        seen_keys[k_cand.lower()] = len(pairs) - 1
                        matched_any = True
                if matched_any:
                    consumed_line_indices.add(i)
                    continue

            # Standard single inline match
            inline_match = re.match(r"^([^:\-=|]{2,45})\s*[:\-|=]\s*(.+)$", text)
            if inline_match:
                k_candidate, v_candidate = inline_match.groups()
                k_candidate = self._clean_key(k_candidate)
                v_candidate = v_candidate.strip()
                if self._is_likely_key(k_candidate, raw_text=text) and len(v_candidate) > 0:
                    pair = ExtractedKeyValue(
                        key=k_candidate,
                        value=v_candidate,
                        confidence=line.confidence,
                        relation_type="INLINE",
                        key_bbox=line.bbox,
                        val_bbox=line.bbox
                    )
                    pairs.append(pair)
                    seen_keys[k_candidate.lower()] = len(pairs) - 1
                    consumed_line_indices.add(i)

        # Pass 2: Spatial Key-Value pairing (Horizontal right-ray and Vertical down-ray)
        for i, k_line in enumerate(ocr_lines):
            if i in consumed_line_indices:
                continue
            raw_text = k_line.text.strip()
            k_text = self._clean_key(raw_text)
            if not self._is_likely_key(k_text, raw_text=raw_text):
                continue

            kx1, ky1, kx2, ky2 = k_line.bbox
            k_h = max(8.0, ky2 - ky1)

            best_val = None
            best_dist = 999999
            best_relation = "HORIZONTAL"

            for j, v_line in enumerate(ocr_lines):
                if i == j or j in consumed_line_indices:
                    continue
                vx1, vy1, vx2, vy2 = v_line.bbox
                v_text = v_line.text.strip()
                if not v_text or self._is_likely_key(self._clean_key(v_text), raw_text=v_text):
                    continue

                # 2A: Horizontal right-side neighbor
                is_same_row = abs((ky1 + ky2) / 2.0 - (vy1 + vy2) / 2.0) < (k_h * 0.95)
                is_right = vx1 >= (kx1 + 2) and (vx1 - kx2) < 380
                if is_same_row and is_right:
                    dist = vx1 - kx2
                    if dist < best_dist:
                        best_dist = dist
                        best_val = v_line
                        best_relation = "HORIZONTAL"

                # 2B: Vertical stacked neighbor (directly below within column)
                is_same_col = abs(kx1 - vx1) < 45 or abs((kx1 + kx2)/2.0 - (vx1 + vx2)/2.0) < 60
                is_below = vy1 >= ky2 and (vy1 - ky2) < (k_h * 2.8)
                if is_same_col and is_below and best_val is None:
                    dist = vy1 - ky2
                    if dist < best_dist:
                        best_dist = dist
                        best_val = v_line
                        best_relation = "VERTICAL"

            if best_val is not None:
                spatial_conf = max(0.65, 1.0 - (best_dist / 400.0))
                comb_conf = (k_line.confidence + best_val.confidence) / 2.0 * spatial_conf

                # Check for multi-line addresses / values under Bill To / Customer
                val_text = best_val.text.strip()
                val_box = list(best_val.bbox)
                if any(w in k_text.lower() for w in ["bill to", "ship to", "customer", "vendor", "facility", "address"]):
                    # Gather consecutive lines below
                    curr_bottom = best_val.bbox[3]
                    for m, next_line in enumerate(ocr_lines):
                        if m in consumed_line_indices or m == i or m == j:
                            continue
                        nx1, ny1, nx2, ny2 = next_line.bbox
                        if abs(nx1 - best_val.bbox[0]) < 45 and (ny1 - curr_bottom) < (k_h * 1.5) and (ny1 >= curr_bottom - 2):
                            nxt_txt = next_line.text.strip()
                            if nxt_txt and not self._is_likely_key(self._clean_key(nxt_txt), raw_text=nxt_txt):
                                val_text += " " + nxt_txt
                                val_box[2] = max(val_box[2], nx2)
                                val_box[3] = ny2
                                curr_bottom = ny2
                                consumed_line_indices.add(m)

                pair = ExtractedKeyValue(
                    key=k_text,
                    value=val_text,
                    confidence=comb_conf,
                    relation_type=best_relation,
                    key_bbox=k_line.bbox,
                    val_bbox=val_box
                )

                k_lower = k_text.lower()
                if k_lower in seen_keys:
                    old_idx = seen_keys[k_lower]
                    if pairs[old_idx].confidence < comb_conf:
                        pairs[old_idx] = pair
                else:
                    pairs.append(pair)
                    seen_keys[k_lower] = len(pairs) - 1

                consumed_line_indices.add(i)

        return pairs

    def _clean_key(self, text: str) -> str:
        cleaned = re.sub(r"[\s:\-|=]+$", "", text).strip()
        cleaned = re.sub(r"^[\s:\-|=]+", "", cleaned).strip()
        return cleaned

    def _is_likely_key(self, text: str, raw_text: str = "") -> bool:
        clean = text.lower().strip()
        if len(clean) < 2 or len(clean) > 50:
            return False

        # If raw text explicitly ended with a colon, strong indicator of a key
        if raw_text and raw_text.rstrip().endswith(":"):
            # Exclude long paragraphs
            if len(clean.split()) <= 6:
                return True

        # Matches domain pattern library
        for pat in self.compiled_keys:
            if pat.search(clean):
                return True

        return False
