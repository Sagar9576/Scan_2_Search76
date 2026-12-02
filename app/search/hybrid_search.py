import re
from typing import List, Dict, Any, Optional, Set
import numpy as np
from rank_bm25 import BM25Okapi

from app.search.embedder import SentenceEmbedder
from app.search.vector_store import FAISSVectorStore
from app.schemas.document import SearchResultItem, SearchResponse

class HybridSearchEngine:
    """
    Hybrid Search Engine combining FAISS Dense Vector Search + BM25 Sparse Lexical Search.
    Fuses rankings via Reciprocal Rank Fusion (RRF):
    RRF_Score(d) = (alpha / (k + rank_dense)) + ((1 - alpha) / (k + rank_sparse))
    """

    def __init__(self, vector_store: Optional[FAISSVectorStore] = None, embedder: Optional[SentenceEmbedder] = None):
        self.vector_store = vector_store or FAISSVectorStore()
        self.embedder = embedder or SentenceEmbedder()
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        chunks = self.vector_store.get_all_chunks()
        if not chunks:
            self.bm25 = None
            self.tokenized_corpus = []
            return

        self.tokenized_corpus = [self._tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def index_document_result(self, process_result: Dict[str, Any]):
        """Indexes all text blocks and table summaries from a processed document into FAISS and BM25."""
        doc_id = process_result["document_id"]
        filename = process_result["filename"]

        texts_to_embed = []
        meta_to_add = []

        for page in process_result.get("pages", []):
            page_no = page["page_number"]

            # 1. Index Text Blocks
            for blk in page.get("blocks", []):
                txt = blk["text"].strip()
                if len(txt) > 3:
                    texts_to_embed.append(txt)
                    meta_to_add.append({
                        "document_id": doc_id,
                        "filename": filename,
                        "page_number": page_no,
                        "block_type": blk.get("block_type", "TEXT"),
                        "text": txt,
                        "bbox": blk.get("bbox")
                    })

            # 2. Index Table Markdown Summaries
            for tbl in page.get("tables", []):
                t_md = tbl.get("markdown", "").strip()
                if t_md:
                    summary_text = f"Table {tbl.get('table_index', 0)}:\n{t_md}"
                    texts_to_embed.append(summary_text)
                    meta_to_add.append({
                        "document_id": doc_id,
                        "filename": filename,
                        "page_number": page_no,
                        "block_type": "TABLE",
                        "text": summary_text,
                        "bbox": tbl.get("bbox")
                    })

            # 3. Index Key-Value Pairs
            for kv in page.get("key_values", []):
                kv_text = f"{kv['key']}: {kv['value']}"
                texts_to_embed.append(kv_text)
                meta_to_add.append({
                    "document_id": doc_id,
                    "filename": filename,
                    "page_number": page_no,
                    "block_type": "KEY_VALUE",
                    "text": kv_text,
                    "bbox": kv.get("bbox")
                })

        if texts_to_embed:
            embeddings = self.embedder.embed_texts(texts_to_embed)
            self.vector_store.add_vectors(embeddings, meta_to_add)
            self._rebuild_bm25()

    def remove_document(self, document_id: str) -> int:
        """Purges deleted document chunks from FAISS and rebuilds BM25 immediately."""
        removed = self.vector_store.remove_by_document_id(document_id, embedder=self.embedder)
        self._rebuild_bm25()
        return removed

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid", # hybrid, semantic, keyword
        alpha: float = 0.5,
        document_id: Optional[str] = None,
        authorized_doc_ids: Optional[Set[str]] = None,
    ) -> SearchResponse:
        chunks = self.vector_store.get_all_chunks()
        if not chunks:
            return SearchResponse(query=query, mode=mode, total_hits=0, results=[])

        if authorized_doc_ids is not None and len(authorized_doc_ids) == 0:
            return SearchResponse(query=query, mode=mode, total_hits=0, results=[])

        dense_scores_map = {}
        sparse_scores_map = {}

        # Dense Semantic Search via FAISS (retrieve larger candidate pool then filter strictly by tenant scope)
        if mode in ["hybrid", "semantic"]:
            q_vec = self.embedder.embed_query(query)
            pool_k = min(len(chunks), 2500 if (document_id or authorized_doc_ids) else 200)
            faiss_hits = self.vector_store.search(q_vec, top_k=pool_k)
            rank_i = 0
            for score, meta in faiss_hits:
                d_id = meta.get("document_id")
                if document_id and d_id != document_id:
                    continue
                if authorized_doc_ids is not None and d_id not in authorized_doc_ids:
                    continue
                c_id = f"{d_id}_{meta['page_number']}_{meta['text'][:30]}"
                dense_scores_map[c_id] = (rank_i, score, meta)
                rank_i += 1

        # Sparse Lexical Search via BM25 (tenant-filtered before ranking)
        if mode in ["hybrid", "keyword"] and self.bm25 is not None:
            q_tokens = self._tokenize(query)
            bm25_scores = self.bm25.get_scores(q_tokens)
            sorted_bm25_indices = np.argsort(bm25_scores)[::-1]

            rank_j = 0
            for idx in sorted_bm25_indices:
                score = float(bm25_scores[idx])
                if score <= 0:
                    break
                meta = chunks[idx]
                d_id = meta.get("document_id")
                if document_id and d_id != document_id:
                    continue
                if authorized_doc_ids is not None and d_id not in authorized_doc_ids:
                    continue
                c_id = f"{d_id}_{meta['page_number']}_{meta['text'][:30]}"
                sparse_scores_map[c_id] = (rank_j, score, meta)
                rank_j += 1
                if rank_j >= 60:
                    break

        # Merge & Fuse
        all_candidate_ids = set(dense_scores_map.keys()) | set(sparse_scores_map.keys())
        ranked_results = []
        k_const = 60.0

        for c_id in all_candidate_ids:
            dense_rank, dense_score, meta_d = dense_scores_map.get(c_id, (None, 0.0, None))
            sparse_rank, sparse_score, meta_s = sparse_scores_map.get(c_id, (None, 0.0, None))
            meta = meta_d or meta_s

            if document_id and meta.get("document_id") != document_id:
                continue

            if mode == "semantic":
                final_score = dense_score
            elif mode == "keyword":
                final_score = sparse_score
            else:
                # Reciprocal Rank Fusion (RRF)
                rrf_dense = (alpha / (k_const + dense_rank)) if dense_rank is not None else 0.0
                rrf_sparse = ((1.0 - alpha) / (k_const + sparse_rank)) if sparse_rank is not None else 0.0
                final_score = rrf_dense + rrf_sparse

            ranked_results.append({
                "meta": meta,
                "score": float(final_score),
                "dense_score": float(dense_score) if dense_score else None,
                "sparse_score": float(sparse_score) if sparse_score else None,
                "rrf_score": float(final_score) if mode == "hybrid" else None
            })

        # Sort descending by score
        ranked_results.sort(key=lambda r: r["score"], reverse=True)
        top_results = ranked_results[:top_k]

        items = []
        for r in top_results:
            m = r["meta"]
            items.append(SearchResultItem(
                document_id=m["document_id"],
                filename=m["filename"],
                page_number=m["page_number"],
                block_type=m.get("block_type", "TEXT"),
                text=m["text"],
                score=round(r["score"], 4),
                dense_score=round(r["dense_score"], 4) if r["dense_score"] is not None else None,
                sparse_score=round(r["sparse_score"], 4) if r["sparse_score"] is not None else None,
                rrf_score=round(r["rrf_score"], 4) if r["rrf_score"] is not None else None,
                bbox=m.get("bbox")
            ))

        return SearchResponse(
            query=query,
            mode=mode,
            total_hits=len(items),
            results=items
        )
