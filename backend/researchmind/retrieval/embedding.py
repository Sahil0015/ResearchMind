"""
Embedding model management with singleton caching.

Uses Cohere's Embed API (embed-english-v3.0) instead of a local model.
This eliminates the need for PyTorch and sentence-transformers (~1.5 GB),
making the backend deployable on Render free tier (512 MB RAM).

The Cohere API key is shared with the reranker — no new API key needed.
"""

import os
import threading
from typing import Optional

from langchain_cohere import CohereEmbeddings

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import EmbeddingError

logger = setup_logger("researchmind.retrieval.embedding")

# Module-level cache (singleton pattern)
_cached_model: Optional[CohereEmbeddings] = None
_cached_model_name: Optional[str] = None
_embed_lock = threading.Lock()  # SAFETY PATCH: thread-safe singleton access


def get_embedding_model(
    model_name: str = "embed-english-v3.0",
    **kwargs,
) -> CohereEmbeddings:
    """
    Get or create a cached Cohere embedding model.

    Uses singleton pattern: the client is created once on first call and
    reused for all subsequent calls with the same model_name.

    Args:
        model_name: Cohere embedding model identifier.
        **kwargs: Ignored (kept for backward compatibility with old config fields).

    Returns:
        CohereEmbeddings instance.

    Raises:
        EmbeddingError: If client initialization fails.
    """
    global _cached_model, _cached_model_name

    if _cached_model is not None and _cached_model_name == model_name:
        logger.debug(f"Using cached embedding model: {model_name}")
        return _cached_model

    # SAFETY PATCH: lock protects check-then-act race on global singleton
    with _embed_lock:
        # Double-check after acquiring lock
        if _cached_model is not None and _cached_model_name == model_name:
            return _cached_model

        api_key = os.environ.get("COHERE_API_KEY", "")
        if not api_key:
            raise EmbeddingError(
                "COHERE_API_KEY not set. Required for Cohere embeddings."
            )

        logger.info(f"Initializing Cohere embedding model: {model_name}")

        try:
            model = CohereEmbeddings(
                model=model_name,
                cohere_api_key=api_key,
            )
            _cached_model = model
            _cached_model_name = model_name
            logger.info("Cohere embedding model initialized successfully")
            return model
        except Exception as e:
            raise EmbeddingError(f"Failed to initialize Cohere embeddings '{model_name}': {e}") from e


def clear_embedding_cache() -> None:
    """Clear the cached embedding model. Useful for testing or model switching."""
    global _cached_model, _cached_model_name
    _cached_model = None
    _cached_model_name = None
    logger.debug("Embedding model cache cleared")
