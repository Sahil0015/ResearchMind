"""
Centralized configuration management using Pydantic BaseSettings.

All configuration is loaded from environment variables with sensible defaults.
No hardcoded paths or secrets — follows the 12-factor app methodology.
"""

import os
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator


class Settings(BaseSettings):
    """Application settings loaded from environment variables with fallback defaults."""

    # ── API Keys ──────────────────────────────────────────────────────────────
    groq_api_key: str = Field(default="", description="Groq API key for LLM inference")
    cohere_api_key: str = Field(default="", description="Cohere API key for embeddings and reranking")
    pinecone_api_key: str = Field(default="", description="Pinecone API key for vector storage")
    langchain_api_key: str = Field(default="", description="LangSmith API key for tracing")

    # ── LangSmith Tracing ─────────────────────────────────────────────────────
    langchain_tracing_v2: str = Field(default="false", description="Enable LangSmith tracing")
    langchain_project: str = Field(default="researchmind", description="LangSmith project name")

    # ── LLM Configuration ─────────────────────────────────────────────────────
    llm_model: str = Field(default="llama-3.3-70b-versatile", description="Groq model identifier")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, gt=0)

    # ── Embedding Configuration ───────────────────────────────────────────────
    embedding_model_name: str = Field(
        default="embed-english-v3.0",
        description="Cohere embedding model name",
    )

    # ── Chunking Configuration ────────────────────────────────────────────────
    chunk_size: int = Field(default=1000, gt=0, description="Max characters per chunk")
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between chunks")
    chunk_separators: List[str] = Field(default=["\n\n", "\n", ". ", " ", ""])

    # ── Vector Store Configuration ────────────────────────────────────────────
    pinecone_index_name: str = Field(default="researchmind", description="Pinecone index name")

    # ── Retrieval Configuration ───────────────────────────────────────────────
    vector_top_k: int = Field(default=10, gt=0, description="Top-k for Pinecone dense retrieval")
    bm25_top_k: int = Field(default=5, gt=0, description="Top-k for BM25 sparse retrieval")
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0, description="Pinecone weight in ensemble")
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0, description="BM25 weight in ensemble")
    reranker_model: str = Field(default="rerank-english-v3.0", description="Cohere reranker model")

    # ── Path Configuration ────────────────────────────────────────────────────
    upload_dir: str = Field(default="papers", description="Directory for uploaded PDFs")
    image_dir: str = Field(default="extracted_images", description="Directory for extracted images")

    # ── API Server ────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    @field_validator("langchain_tracing_v2", mode="before")
    @classmethod
    def coerce_tracing_to_str(cls, v):
        if isinstance(v, bool):
            return str(v).lower()
        return str(v).lower()

    def apply_env_vars(self) -> None:
        """
        Push settings into environment variables.

        Required because LangChain, Cohere, and LangSmith read from env vars directly.
        Called once at pipeline initialization.
        """
        os.environ["GROQ_API_KEY"] = self.groq_api_key
        os.environ["COHERE_API_KEY"] = self.cohere_api_key
        os.environ["PINECONE_API_KEY"] = self.pinecone_api_key

        if self.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
            os.environ["LANGCHAIN_TRACING_V2"] = self.langchain_tracing_v2
            os.environ["LANGCHAIN_PROJECT"] = self.langchain_project

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


def get_settings(**overrides) -> Settings:
    """Factory function to create Settings with optional overrides."""
    return Settings(**overrides)
