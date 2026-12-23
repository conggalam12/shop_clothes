"""RAG step 4: embedding model, selected by EMBEDDING_PROVIDER.

- fastembed:   Hugging Face model running on ONNX, lightweight, suited to CPUs (default).
- huggingface: sentence-transformers / PyTorch, suited to GPU servers (needs requirements-gpu.txt).
- ollama:      embedding model served by Ollama, e.g. bge-m3.
"""
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import get_settings


class FastEmbedEmbeddings(Embeddings):
    def __init__(self, model: str, cache_dir: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=64)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    cfg = get_settings()
    if cfg.embedding_provider == "fastembed":
        return FastEmbedEmbeddings(cfg.embedding_model, str(cfg.embedding_cache))
    if cfg.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        from app.llm.config import get_llm_settings

        return OllamaEmbeddings(model=cfg.embedding_model, base_url=get_llm_settings().ollama_base_url)

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=cfg.embedding_model, cache_folder=str(cfg.embedding_cache),
        encode_kwargs={"normalize_embeddings": True},
    )
