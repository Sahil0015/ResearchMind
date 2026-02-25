"""
Hybrid vector store combining Pinecone (dense) and BM25 (sparse) retrieval.

Architecture Decision:
    Dense retrieval (Pinecone) uses Cohere embeddings for semantic similarity.
    Sparse retrieval (BM25) handles exact keyword matching — critical for academic
    papers with domain-specific terms, model names, and metric abbreviations.

    Pinecone provides persistent cloud storage with namespace-based session
    isolation: each upload session gets its own namespace, so multiple users
    can work concurrently without any cross-session contamination.

    Pinecone free tier: 2 indexes, 2 GB storage — sufficient for demos.
"""

import os
from typing import List, Tuple

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import RetrievalError

logger = setup_logger("researchmind.retrieval.vector_store")

# Cohere embed-english-v3.0 produces 1024-dimensional vectors
EMBEDDING_DIM = 1024


def _ensure_pinecone_index(pc: Pinecone, index_name: str) -> None:
    """Create a Pinecone serverless index if it does not already exist."""
    existing_names = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_names:
        logger.info(f"Creating Pinecone index '{index_name}' (dim={EMBEDDING_DIM}, metric=cosine)")
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info(f"Pinecone index '{index_name}' created")
    else:
        logger.debug(f"Pinecone index '{index_name}' already exists")


def build_vector_store(
    documents: List[Document],
    embedding_model: Embeddings,
    index_name: str = "researchmind",
    namespace: str = "default",
    vector_top_k: int = 10,
    bm25_top_k: int = 5,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> Tuple[PineconeVectorStore, EnsembleRetriever]:
    """
    Build a hybrid retriever combining Pinecone dense and BM25 sparse search.

    Args:
        documents: Chunked Document objects to index.
        embedding_model: Embedding model for dense vectors (Cohere API).
        index_name: Pinecone index name (created automatically if absent).
        namespace: Pinecone namespace for session isolation (use session_id).
        vector_top_k: Number of results from Pinecone retrieval.
        bm25_top_k: Number of results from BM25 retrieval.
        vector_weight: Weight of Pinecone results in the ensemble (0-1).
        bm25_weight: Weight of BM25 results in the ensemble (0-1).

    Returns:
        Tuple of (PineconeVectorStore, EnsembleRetriever).

    Raises:
        RetrievalError: If index construction fails.
    """
    if not documents:
        raise RetrievalError("Cannot build vector store: no documents provided")

    api_key = os.environ.get("PINECONE_API_KEY", "")
    if not api_key:
        raise RetrievalError("PINECONE_API_KEY not set. Required for vector storage.")

    try:
        pc = Pinecone(api_key=api_key)
        _ensure_pinecone_index(pc, index_name)

        # Dense retrieval via Pinecone (persistent, cloud, namespace-isolated)
        logger.info(
            f"Indexing {len(documents)} documents → Pinecone "
            f"(index={index_name}, namespace={namespace})"
        )
        vector_store = PineconeVectorStore.from_documents(
            documents,
            embedding_model,
            index_name=index_name,
            namespace=namespace,
        )
        pinecone_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": vector_top_k},
        )

        # Sparse retrieval via BM25 (local, in-memory — handles exact keyword matches)
        logger.info("Building BM25 index")
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = bm25_top_k

        # Weighted ensemble: Pinecone semantic + BM25 keyword
        ensemble_retriever = EnsembleRetriever(
            retrievers=[pinecone_retriever, bm25_retriever],
            weights=[vector_weight, bm25_weight],
        )

        logger.info(
            f"Hybrid retriever ready "
            f"(Pinecone k={vector_top_k} w={vector_weight}, BM25 k={bm25_top_k} w={bm25_weight})"
        )
        return vector_store, ensemble_retriever

    except RetrievalError:
        raise
    except Exception as e:
        raise RetrievalError(f"Failed to build vector store: {e}") from e

