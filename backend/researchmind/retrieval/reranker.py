"""
Cohere-based reranking for improved retrieval precision.

Architecture Decision:
    The ensemble retriever (FAISS + BM25) casts a wide net. The reranker
    re-scores results using a cross-encoder model, which is significantly
    more accurate than bi-encoder similarity scores because it processes
    the query and document together (not independently).

    This two-stage retrieve-then-rerank pattern is the production standard
    for RAG systems — it balances recall (stage 1) with precision (stage 2).
"""

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_cohere import CohereRerank

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import RerankingError

logger = setup_logger("researchmind.retrieval.reranker")


def build_reranker(
    base_retriever,
    model: str = "rerank-english-v3.0",
) -> ContextualCompressionRetriever:
    """
    Wrap a base retriever with Cohere cross-encoder reranking.

    Args:
        base_retriever: The ensemble retriever to enhance.
        model: Cohere reranker model name.

    Returns:
        ContextualCompressionRetriever with reranking applied.

    Raises:
        RerankingError: If reranker initialization fails.
    """
    try:
        logger.info(f"Initializing Cohere reranker: {model}")
        compressor = CohereRerank(model=model)
        reranker = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever,
        )
        logger.info("Reranker ready")
        return reranker
    except Exception as e:
        raise RerankingError(f"Failed to initialize reranker: {e}") from e
