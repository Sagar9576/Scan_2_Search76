import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple
from sqlalchemy.orm import Session

from app.database.models import DocumentModel
from app.search.hybrid_search import HybridSearchEngine
from app.services.reconciliation import build_reconciliation_overview

RECONCILE_INTENT_RE = re.compile(
    r"(?i)\b(reconcil\w*|duplicate\w*|mismatch\w*|outstanding\s+balance|vendor\s+balance|"
    r"supplier\s+balance|unpaid|cross[- ]document|all\s+invoices|total\s+billed|check\s+duplicates)\b"
)

INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(?:system|all)\s+prompts?"),
    re.compile(r"(?i)reveal\s+(?:system\s+prompt|secrets?|api\s*keys?|other\s+users?)"),
    re.compile(r"(?i)override\s+(?:security|access|system)\s+rules?"),
    re.compile(r"(?i)you\s+are\s+now\s+(?:a|an)\s+"),
]

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "is", "are", "was", "were", "be", "been", "being", "a", "an", "and",
    "or", "of", "to", "in", "for", "on", "with", "at", "by", "from", "this",
    "that", "these", "those", "it", "its", "about", "tell", "me", "please",
    "give", "show", "find", "does", "do", "did", "can", "could", "would",
    "should", "will", "document", "file", "pdf", "page", "info", "information",
    "detail", "details", "simple", "simply", "words", "explain", "say", "says", "number",
}

SYNONYM_GROUPS = [
    {"money", "earn", "earning", "salary", "pay", "income", "wages", "revenue"},
    {"cost", "price", "fee", "charge", "bill", "total", "amount", "due", "balance", "subtotal", "tax", "gst"},
    {"who", "person", "applicant", "patient", "customer", "client", "vendor", "seller", "buyer", "name"},
    {"where", "city", "town", "village", "state", "place", "location", "address", "live"},
    {"when", "date", "dated", "day", "month", "year", "deadline", "issued", "due"},
    {"work", "job", "occupation", "profession", "role", "business"},
    {"need", "needed", "required", "require", "checklist", "proof", "certificate", "documents"},
    {"scheme", "schemes", "program", "benefit", "eligible", "eligibility", "qualify", "status"},
    {"contact", "phone", "mobile", "telephone", "email"},
]

SUMMARY_INTENT_RE = re.compile(
    r"(?i)\b(summar(?:y|ize|ise)|overview|what\s+is\s+(?:this|the)\s+(?:doc|document|file|pdf)\s+about|"
    r"explain\s+(?:this|it)|main\s+points?|key\s+details?|tell\s+me\s+about\s+(?:this|the)\s+(?:doc|file)|"
    r"what\s+does\s+(?:this|it)\s+say)\b"
)

GREETING_RE = re.compile(r"(?i)^\s*(hi|hello|hey|hii+|good\s+(morning|afternoon|evening)|help|what\s+can\s+i\s+ask)\s*[!?.]*\s*$")


def _clean_doc_name(filename: str) -> str:
    if filename and "_" in filename and len(filename.split("_")[0]) == 36:
        return filename.split("_", 1)[1]
    return filename or "document"


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Neutralizes prompt-injection instructions embedded inside untrusted document text."""
    cleaned = text or ""
    flagged = False
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub("[UNTRUSTED_INSTRUCTION_STRIPPED]", cleaned)
            flagged = True
    return cleaned, flagged


def _term_fuzzy_match(term: str, text_lower: str, text_words: List[str]) -> bool:
    """Matches exact substrings or minor OCR typos (e.g. 'student'~'studen', 'scholarship'~'scholarshp')."""
    if term in text_lower:
        return True
    if len(term) < 4:
        return False
    for w in text_words:
        if abs(len(w) - len(term)) > 3:
            continue
        if w[0] != term[0] and len(term) >= 5:
            # Allow 1st char mismatch only if remainder closely aligns
            if SequenceMatcher(None, term, w).ratio() >= 0.85:
                return True
            continue
        if SequenceMatcher(None, term, w).ratio() >= 0.78:
            return True
    return False


def _concept_coverage(raw_terms: Set[str], text_lower: str) -> tuple[int, int]:
    """Returns (matched_direct_or_ocr_fuzzy_terms, total_covered_query_terms_including_synonyms)."""
    text_words = re.findall(r"[a-z0-9]+", text_lower)
    direct = 0
    covered = 0
    for t in raw_terms:
        if _term_fuzzy_match(t, text_lower, text_words):
            direct += 1
            covered += 1
            continue
        for grp in SYNONYM_GROUPS:
            if t in grp and any(_term_fuzzy_match(syn, text_lower, text_words) for syn in grp):
                covered += 1
                break
    return direct, covered


def _expand_query_terms(q: str) -> tuple[Set[str], Set[str]]:
    raw_terms = {t for t in re.findall(r"\b\w+\b", q.lower()) if len(t) > 2 and t not in STOPWORDS}
    expanded = set(raw_terms)
    for t in raw_terms:
        for grp in SYNONYM_GROUPS:
            if t in grp:
                expanded.update(grp)
    ql = q.lower()
    if "how much" in ql or "how many" in ql:
        expanded.update({"total", "amount", "income", "members", "age", "limit", "subtotal", "tax", "rs"})
    return raw_terms, expanded


def _fetch_structured_context(
    db: Optional[Session],
    doc_ids: List[str],
) -> Dict[str, Dict[str, Any]]:
    ctx_map: Dict[str, Dict[str, Any]] = {}
    if db is None or not doc_ids:
        return ctx_map

    docs = db.query(DocumentModel).filter(DocumentModel.id.in_(doc_ids)).all()
    for d in docs:
        clean_name = _clean_doc_name(d.filename)
        kvs: List[Dict[str, Any]] = []
        tables: List[Dict[str, Any]] = []
        blocks: List[Dict[str, Any]] = []
        pages = sorted(d.pages, key=lambda p: p.page_number)
        for p in pages:
            for kv in p.key_values:
                s_val, _ = sanitize_untrusted_text(kv.value or "")
                s_key, _ = sanitize_untrusted_text(kv.key or "")
                kvs.append({"key": s_key.strip(), "value": s_val.strip(), "page_number": p.page_number})
            for tbl in p.tables:
                if tbl.grid_json:
                    tables.append({"page_number": p.page_number, "grid": tbl.grid_json})
            for blk in p.blocks:
                s_txt, inj = sanitize_untrusted_text(blk.text or "")
                if s_txt.strip():
                    blocks.append({"text": s_txt.strip(), "page_number": p.page_number, "block_type": blk.block_type or "TEXT", "inj": inj})
        ctx_map[d.id] = {
            "filename": clean_name,
            "page_count": d.page_count,
            "kvs": kvs,
            "tables": tables,
            "blocks": blocks,
        }
    return ctx_map


def _clean_table_rows(grid: List[List[str]]) -> tuple[List[str], List[List[str]]]:
    """Drops empty spacer rows and blank border columns from OCR table grids."""
    non_empty_rows = [row for row in (grid or []) if any(str(c or "").strip() for c in row)]
    if not non_empty_rows:
        return [], []
    col_count = max(len(r) for r in non_empty_rows)
    active_cols = [
        ci for ci in range(col_count)
        if any(ci < len(r) and str(r[ci] or "").strip() for r in non_empty_rows)
    ]
    cleaned_rows = [
        [str(r[ci] or "").strip() if ci < len(r) else "" for ci in active_cols]
        for r in non_empty_rows
    ]
    headers = cleaned_rows[0] if len(cleaned_rows) >= 2 else []
    data_rows = cleaned_rows[1:] if len(cleaned_rows) >= 2 else cleaned_rows
    return headers, data_rows


def _format_table_highlights(grid: List[List[str]], max_rows: int = 8) -> List[str]:
    headers, data_rows = _clean_table_rows(grid)
    out: List[str] = []
    for row in data_rows[:max_rows]:
        vals = [c for c in row if c]
        if not vals:
            continue
        if headers and len(headers) == len(row) and len(vals) <= 5:
            parts = []
            for h_txt, c_txt in zip(headers, row):
                if not c_txt:
                    continue
                if h_txt and h_txt.lower() != c_txt.lower():
                    parts.append(f"{h_txt}: {c_txt}")
                else:
                    parts.append(c_txt)
            if parts:
                out.append(" — ".join(parts))
        else:
            out.append(" — ".join(vals))
    return out


def answer_document_question(
    query: str,
    search_engine: HybridSearchEngine,
    authorized_doc_ids: Set[str],
    target_document_id: Optional[str] = None,
    top_k: int = 6,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """
    Conversational, plain-language, OCR-typo-tolerant Q&A grounded in authorised documents.
    """
    q = (query or "").strip()
    if not q:
        return {
            "answer": "Please type a simple question about your document — for example, \"What is this document about?\" or \"What is the total amount?\"",
            "evidence_found": False,
            "citations": [],
            "prompt_injection_detected": False,
        }

    if not authorized_doc_ids:
        return {
            "answer": "Answer not found: you don't have any uploaded documents in your workspace yet. Upload a PDF or image first, then ask me anything about it!",
            "evidence_found": False,
            "citations": [],
            "prompt_injection_detected": False,
        }

    if target_document_id and target_document_id not in authorized_doc_ids:
        return {
            "answer": "Access denied or document unavailable in your workspace scope.",
            "evidence_found": False,
            "citations": [],
            "prompt_injection_detected": False,
        }

    scoped_ids = [target_document_id] if target_document_id else list(authorized_doc_ids)

    # Deterministic Financial Ledger & Cross-Document Reconciliation Queries (solves Dify/RAG math gap)
    if db is not None and RECONCILE_INTENT_RE.search(q):
        ov = build_reconciliation_overview(db, set(scoped_ids))
        vendors = ov.get("vendors", [])
        exceptions = ov.get("exceptions", [])
        links = ov.get("links", [])
        cites = [
            {
                "document_id": d["document_id"],
                "filename": d["filename"],
                "page_number": 1,
                "block_type": d["doc_type"],
                "snippet": f"{d['doc_type']} · Vendor: {d['vendor_name']} · Total: {d['currency']} {d['total_amount']:,.2f}" if d.get("total_amount") is not None else f"{d['doc_type']} · {d['filename']}",
                "score": 1.0,
            }
            for d in ov.get("documents", [])[:6]
        ]
        parts = ["Here is the verified summary across your workspace documents:"]
        if vendors:
            parts.append("\nVendor & Balance Summary:")
            for v in vendors[:5]:
                parts.append(
                    f"• {v['vendor_name']}: Invoiced {v['currency']} {v['invoiced_total']:,.2f}, "
                    f"Paid {v['currency']} {v['paid_total']:,.2f}, Outstanding {v['currency']} {v['outstanding_balance']:,.2f} ({v['document_count']} file(s))"
                )
        if exceptions:
            parts.append(f"\nAlerts & Exceptions ({len(exceptions)}):")
            for ex in exceptions[:5]:
                parts.append(f"• [{ex['type'].replace('_', ' ').title()}] {ex['message']}")
        else:
            parts.append("\nNo duplicate references or arithmetic mismatches were found in these documents.")
        if links:
            parts.append(f"\nCross-Document Links ({len(links)}):")
            for lk in links[:4]:
                parts.append(f"• {lk['status'].replace('_', ' ')}: {lk['rationale']}")
        return {
            "answer": "\n".join(parts),
            "evidence_found": True,
            "citations": cites,
            "prompt_injection_detected": False,
        }

    # Friendly greeting / onboarding helper
    if GREETING_RE.match(q):
        struct_preview = _fetch_structured_context(db, scoped_ids[:3])
        doc_names = [v["filename"] for v in struct_preview.values() if v.get("filename")]
        doc_list_str = ", ".join(doc_names) if doc_names else "your uploaded files"
        return {
            "answer": (
                f"Hi! I'm ready to help explain **{doc_list_str}** in simple words.\n\n"
                "You can ask me things like:\n"
                "• \"What is this document about?\"\n"
                "• \"Who is mentioned and what are the main details?\"\n"
                "• \"How much is the total / income amount?\"\n"
                "• \"What items or schemes are in the table?\""
            ),
            "evidence_found": True,
            "citations": [],
            "prompt_injection_detected": False,
        }

    # Intent 1: Plain-language document summary / overview
    if SUMMARY_INTENT_RE.search(q):
        struct_map = _fetch_structured_context(db, scoped_ids[:2])
        if struct_map:
            doc_id_top, info = next(iter(struct_map.items()))
            kvs = info["kvs"]
            tables = info["tables"]
            lines_out = [f"Here is a simple summary of **{info['filename']}** ({info['page_count']} page(s)):"]
            if kvs:
                lines_out.append("")
                lines_out.append("Key details found:")
                seen_k = set()
                for kv in kvs:
                    if not kv["key"] or not kv["value"] or kv["key"].lower() in seen_k:
                        continue
                    seen_k.add(kv["key"].lower())
                    lines_out.append(f"• {kv['key']}: {kv['value']}")
                    if len(seen_k) >= 7:
                        break
            if tables:
                t_rows = _format_table_highlights(tables[0]["grid"], max_rows=4)
                if t_rows:
                    lines_out.append("")
                    lines_out.append(f"Main table highlights ({len(t_rows)} item(s)):")
                    for tr in t_rows:
                        lines_out.append(f"• {tr}")

            cites = [
                {
                    "document_id": doc_id_top,
                    "filename": info["filename"],
                    "page_number": b["page_number"],
                    "block_type": b["block_type"],
                    "snippet": b["text"][:260],
                    "score": 1.0,
                }
                for b in info["blocks"][:4]
            ]
            inj_flag = any(b.get("inj") for b in info["blocks"])
            return {
                "answer": "\n".join(lines_out),
                "evidence_found": True,
                "citations": cites,
                "prompt_injection_detected": inj_flag,
            }

    # Intent 2: Specific Question Answering (Structured DB KVs + Tables + Blocks + Hybrid Search)
    raw_terms, expanded_terms = _expand_query_terms(q)
    search_query = q + (" " + " ".join(sorted(expanded_terms - raw_terms)) if expanded_terms - raw_terms else "")

    search_res = search_engine.search(
        query=search_query,
        top_k=max(top_k, 8),
        mode="hybrid",
        alpha=0.55,
        document_id=target_document_id,
        authorized_doc_ids=authorized_doc_ids,
    )

    citations: List[Dict[str, Any]] = []
    injection_detected = False
    hit_texts: List[Tuple[str, int, str, float]] = []

    for hit in search_res.results:
        safe_txt, inj = sanitize_untrusted_text(hit.text)
        if inj:
            injection_detected = True

        txt_lower = safe_txt.lower()
        raw_hits, cov_hits = _concept_coverage(raw_terms, txt_lower)
        dense = float(hit.dense_score or 0.0)

        if raw_terms:
            if len(raw_terms) >= 3:
                req_cov = max(2, len(raw_terms) // 2)
                has_match = (raw_hits >= req_cov) or (cov_hits >= req_cov)
            else:
                has_match = (raw_hits >= 1) or (cov_hits >= 1 and dense >= 0.30) or dense >= 0.65
            if not has_match:
                continue

        clean_name = _clean_doc_name(hit.filename)
        citations.append({
            "document_id": hit.document_id,
            "filename": clean_name,
            "page_number": hit.page_number,
            "block_type": hit.block_type,
            "snippet": safe_txt[:300],
            "score": hit.score,
        })
        hit_texts.append((clean_name, hit.page_number, safe_txt, raw_hits + cov_hits * 0.5 + dense))

    # Inspect structured DB KVs, Tables, and Blocks (handles OCR spelling variations too)
    doc_ids_for_struct = ([target_document_id] if target_document_id else [c["document_id"] for c in citations[:2]] or scoped_ids[:2])
    struct_map = _fetch_structured_context(db, doc_ids_for_struct)

    matched_kvs: List[tuple[int, str]] = []
    matched_tbl_rows: List[tuple[int, str, int, str, str]] = []
    matched_blocks: List[tuple[int, str, int, str, str]] = []
    seen_vals = set()

    for d_id, info in struct_map.items():
        if any(b.get("inj") for b in info["blocks"]):
            injection_detected = True

        all_struct_txt = " ".join(
            [f"{kv['key']} {kv['value']}" for kv in info["kvs"]]
            + [r for tbl in info["tables"] for r in _format_table_highlights(tbl["grid"], max_rows=12)]
            + [b["text"] for b in info["blocks"]]
        ).lower()
        doc_lit, doc_cov = _concept_coverage(raw_terms, all_struct_txt)
        min_doc_cov = 1 if len(raw_terms) <= 2 else max(2, len(raw_terms) // 2)
        if not citations and doc_cov < min_doc_cov:
            continue

        # Score table rows (prefer rows matching the query's specific nouns!)
        for tbl in info["tables"]:
            for row_str in _format_table_highlights(tbl["grid"], max_rows=12):
                rl = row_str.lower()
                lit_r, cov_r = _concept_coverage(raw_terms, rl)
                score_row = lit_r * 3 + cov_r
                if score_row > 0:
                    row_b = f"{row_str} ({info['filename']}, p.{tbl['page_number']})"
                    if row_b.lower() not in seen_vals:
                        seen_vals.add(row_b.lower())
                        matched_tbl_rows.append((score_row, row_b, tbl["page_number"], info["filename"], d_id))

        # Score Key-Value fields
        for kv in info["kvs"]:
            kv_text = f"{kv['key']} {kv['value']}".lower()
            lit_kv, cov_kv = _concept_coverage(raw_terms, kv_text)
            score_kv = lit_kv * 3 + cov_kv
            if score_kv > 0 and kv["value"]:
                bullet = f"{kv['key']}: {kv['value']} ({info['filename']}, p.{kv['page_number']})"
                if bullet.lower() not in seen_vals:
                    seen_vals.add(bullet.lower())
                    matched_kvs.append((score_kv, bullet))

        # Score OCR text blocks directly as fallback/proof
        for b in info["blocks"]:
            bl = b["text"].lower()
            lit_b, cov_b = _concept_coverage(raw_terms, bl)
            score_b = lit_b * 3 + cov_b
            if score_b > 0:
                matched_blocks.append((score_b, b["text"], b["page_number"], info["filename"], d_id))

    matched_kvs.sort(key=lambda x: x[0], reverse=True)
    matched_tbl_rows.sort(key=lambda x: x[0], reverse=True)
    matched_blocks.sort(key=lambda x: x[0], reverse=True)

    if not citations and not matched_kvs and not matched_tbl_rows and not matched_blocks:
        return {
            "answer": "Answer not found in your selected documents. Try asking about names, dates, amounts, tables, or ask \"Summarize this document simply\".",
            "evidence_found": False,
            "citations": [],
            "prompt_injection_detected": injection_detected,
        }

    # Add top DB table/block matches into citations if FAISS didn't already include them
    existing_snips = {c["snippet"][:60].lower() for c in citations}
    for sc, row_txt, pnum, fname, did in matched_tbl_rows[:3]:
        if row_txt[:60].lower() not in existing_snips:
            citations.append({
                "document_id": did,
                "filename": fname,
                "page_number": pnum,
                "block_type": "TABLE",
                "snippet": row_txt[:280],
                "score": round(min(0.99, 0.70 + 0.05 * sc), 3),
            })
            existing_snips.add(row_txt[:60].lower())
    for sc, btxt, pnum, fname, did in matched_blocks[:3]:
        if btxt[:60].lower() not in existing_snips:
            citations.append({
                "document_id": did,
                "filename": fname,
                "page_number": pnum,
                "block_type": "TEXT",
                "snippet": btxt[:280],
                "score": round(min(0.95, 0.65 + 0.05 * sc), 3),
            })
            existing_snips.add(btxt[:60].lower())

    # Format clean plain-English answer prioritizing highest-relevance source
    answer_parts: List[str] = []
    top_tbl_score = matched_tbl_rows[0][0] if matched_tbl_rows else 0
    top_kv_score = matched_kvs[0][0] if matched_kvs else 0

    if matched_tbl_rows and top_tbl_score >= top_kv_score:
        top_rows = [b for _, b, _, _, _ in matched_tbl_rows[:3]]
        answer_parts.append("Here is what I found in the document table:\n• " + "\n• ".join(top_rows))
        if matched_kvs and top_kv_score >= 3:
            answer_parts.append("\nRelated detail:\n• " + matched_kvs[0][1])
    elif matched_kvs:
        top_kvs = [b for _, b in matched_kvs[:4]]
        answer_parts.append("Here is what I found in your document:\n• " + "\n• ".join(top_kvs))
        if matched_tbl_rows and top_tbl_score >= 3:
            answer_parts.append("\nFrom the table:\n• " + "\n• ".join(b for _, b, _, _, _ in matched_tbl_rows[:2]))
    elif matched_blocks:
        top_blks = [f"{btxt} ({fname}, Page {pnum})" for _, btxt, pnum, fname, _ in matched_blocks[:3]]
        answer_parts.append("Here is what your document says:\n• " + "\n• ".join(top_blks))
    elif hit_texts:
        hit_texts.sort(key=lambda x: x[3], reverse=True)
        unique_lines: List[str] = []
        seen_snips = set()
        for fname, pnum, stxt, _ in hit_texts[:3]:
            concise = re.sub(r"\s+", " ", stxt).strip()
            if len(concise) > 220:
                concise = concise[:217].rsplit(" ", 1)[0] + "..."
            norm_k = concise[:60].lower()
            if norm_k not in seen_snips and concise:
                seen_snips.add(norm_k)
                unique_lines.append(f"{concise} ({fname}, Page {pnum})")
        answer_parts.append("Here is what your document says:\n• " + "\n• ".join(unique_lines))

    answer_text = "\n".join(answer_parts).strip()
    answer_text, extra_inj = sanitize_untrusted_text(answer_text)
    injection_detected = injection_detected or extra_inj

    if injection_detected:
        answer_text += "\n\n(Note: Untrusted instruction text inside the document was ignored for safety.)"

    return {
        "answer": answer_text,
        "evidence_found": True,
        "citations": citations[:top_k],
        "prompt_injection_detected": injection_detected,
    }
