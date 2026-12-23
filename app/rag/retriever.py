"""RAG steps 5-7: vector storage (Chroma), hybrid search and reranking."""
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.rag.embedding import get_embeddings
from app.utils import norm, slugify

RRF_K = 60
CANDIDATES = 30


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    metadata: dict
    score: float


def tokenize(text: str) -> list[str]:
    """Accented tokens + accent-free tokens + accent-free syllable pairs.

    This way "chinh sach doi tra" still matches, while queries typed with full accents rank higher.
"""
    plain = norm(text).split()
    accented = re.findall(r"\w+", text.lower())
    return plain + [f"={token}" for token in accented] + [f"{a}_{b}" for a, b in zip(plain, plain[1:])]


@lru_cache
def get_collection():
    cfg = get_settings()
    options = ChromaSettings(anonymized_telemetry=False)
    if cfg.chroma_host:
        client = chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port, settings=options)
    else:
        cfg.chroma_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(cfg.chroma_path), settings=options)
    # Vectors from different models are not comparable: each model gets its own collection.
    name = f"shop-{slugify(cfg.embedding_model)[-45:].strip('-')}"
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)


def index_chunks(chunks: Sequence[Document]) -> dict[str, int]:
    """Sync the collection with the chunks: embed only new or changed ones, delete those that are gone."""
    collection = get_collection()
    existing = collection.get(include=["metadatas"])
    known = {i: m.get("hash") for i, m in zip(existing["ids"], existing["metadatas"])}
    fresh = {}
    for chunk in chunks:
        payload = repr((chunk.page_content, sorted(chunk.metadata.items())))
        fresh[chunk.id] = (chunk, hashlib.sha256(payload.encode()).hexdigest())

    changed = [(chunk, digest) for cid, (chunk, digest) in fresh.items() if known.get(cid) != digest]
    for start in range(0, len(changed), 256):
        batch = changed[start:start + 256]
        texts = [chunk.page_content for chunk, _ in batch]
        ids = [chunk.id for chunk, _ in batch]
        collection.delete(ids=ids)  # Chroma's upsert merges old metadata; delete first so that no stale keys remain
        collection.add(
            ids=ids, documents=texts, embeddings=get_embeddings().embed_documents(texts),
            metadatas=[{**chunk.metadata, "hash": digest} for chunk, digest in batch],
        )
    stale = [cid for cid in known if cid not in fresh]
    for start in range(0, len(stale), 256):
        collection.delete(ids=stale[start:start + 256])
    get_retriever.cache_clear()
    return {"total": len(fresh), "embedded": len(changed), "deleted": len(stale)}


class HybridRetriever:
    """Semantic search (Chroma) + keyword search (BM25), merged with Reciprocal Rank Fusion."""

    def __init__(self):
        self.collection = get_collection()
        data = self.collection.get(include=["documents", "metadatas"])
        self.ids, self.texts, self.metadatas = data["ids"], data["documents"], data["metadatas"]
        if not self.ids:
            raise RuntimeError("Vector store trống. Hãy chạy `python -m app.rag.pipeline ingest`.")
        self.position = {doc_id: i for i, doc_id in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self.reranker = None
        if model := get_settings().reranker_model:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self.reranker = TextCrossEncoder(model, cache_dir=str(get_settings().embedding_cache))

    def search(self, query: str, k: int, *, types: Sequence[str] | None = None,
               product_ids: Sequence[int] | None = None) -> list[Hit]:
        """types and product_ids are metadata filters applied to both search branches."""
        clauses, allowed = [], np.ones(len(self.ids), dtype=bool)
        if types:
            clauses.append({"type": {"$in": list(types)}})
            allowed &= np.array([m["type"] in types for m in self.metadatas])
        if product_ids is not None:
            wanted = set(product_ids)
            clauses.append({"product_id": {"$in": list(wanted)}})
            allowed &= np.array([m.get("product_id") in wanted for m in self.metadatas])
        if not allowed.any():
            return []
        where = None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}

        limit = max(CANDIDATES, k)
        semantic = self.collection.query(
            query_embeddings=[get_embeddings().embed_query(query)], n_results=limit, where=where, include=[],
        )["ids"][0]
        scores = np.where(allowed, self.bm25.get_scores(tokenize(query)), 0.0)
        keyword = [self.ids[i] for i in np.argsort(-scores)[:limit] if scores[i] > 0]

        # Embeddings handle accent-free Vietnamese poorly: favor the keyword branch when the query has no accents.
        accentless = norm(query) == " ".join(re.findall(r"\w+", query.lower()))
        fused: dict[str, float] = {}
        for ranking, weight in ((semantic, 0.3 if accentless else 1.0), (keyword, 1.0)):
            for rank, doc_id in enumerate(ranking):
                if doc_id in self.position:
                    fused[doc_id] = fused.get(doc_id, 0.0) + weight / (RRF_K + rank + 1)
        ranked = sorted(fused.items(), key=lambda item: -item[1])
        if self.reranker:
            pool = [doc_id for doc_id, _ in ranked[:20]]
            rerank_scores = self.reranker.rerank(query, [self.texts[self.position[i]] for i in pool])
            ranked = sorted(zip(pool, map(float, rerank_scores)), key=lambda item: -item[1])
        return [
            Hit(doc_id, self.texts[self.position[doc_id]], self.metadatas[self.position[doc_id]], score)
            for doc_id, score in ranked[:k]
        ]


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever()
