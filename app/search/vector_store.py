import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import faiss

from app.config import settings

class FAISSVectorStore:
    def __init__(
        self,
        index_path: str = settings.FAISS_INDEX_PATH,
        metadata_path: str = settings.FAISS_METADATA_PATH,
        dim: int = settings.EMBEDDING_DIM
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.dim = dim
        self.metadata: List[Dict[str, Any]] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self._load_or_create()

    def _load_or_create(self):
        if self.index_path.exists() and self.metadata_path.exists():
            try:
                self.index = faiss.read_index(str(self.index_path))
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                return
            except Exception:
                pass

        # Create new Inner Product index (equivalent to cosine similarity on L2-normalized vectors)
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []

    def save(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, separators=(",", ":"))

    def add_vectors(self, vectors: np.ndarray, meta_list: List[Dict[str, Any]]):
        if len(vectors) == 0:
            return
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)

        self.index.add(vectors)
        self.metadata.extend(meta_list)
        self.save()

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index.ntotal == 0:
            return []

        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((float(score), self.metadata[idx]))
        return results

    def remove_by_document_id(self, document_id: str, embedder: Any = None) -> int:
        """Removes all chunks belonging to document_id and rebuilds the FAISS index cleanly."""
        if not self.metadata:
            return 0
        kept_meta = [m for m in self.metadata if m.get("document_id") != document_id]
        removed = len(self.metadata) - len(kept_meta)
        if removed == 0:
            return 0

        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []
        if kept_meta and embedder is not None:
            texts = [m["text"] for m in kept_meta]
            vecs = embedder.embed_texts(texts)
            if len(vecs) > 0:
                if vecs.dtype != np.float32:
                    vecs = vecs.astype(np.float32)
                self.index.add(vecs)
                self.metadata = kept_meta
        self.save()
        return removed

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        return self.metadata
