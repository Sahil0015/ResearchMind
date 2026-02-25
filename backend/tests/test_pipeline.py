"""
Unit tests for ResearchMind pipeline components.

Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from researchmind.core.config import Settings, get_settings
from researchmind.core.exceptions import (
    IngestionError,
    GenerationError,
    ResearchMindError,
)
from researchmind.core.schemas import (
    DocumentChunk,
    ChunkType,
    RetrievedDocument,
    GenerationResult,
    IngestResult,
    EvalMetrics,
)
from researchmind.generation.prompts import (
    PromptTemplate,
    register_prompt,
    get_prompt,
    PROMPT_REGISTRY,
)
from researchmind.evaluation.evaluator import RAGEvaluator


# ── Config Tests ──────────────────────────────────────────────────────────────


class TestSettings:
    """Tests for configuration management."""

    def test_default_settings(self):
        """Settings should have sensible defaults."""
        settings = Settings(groq_api_key="test", cohere_api_key="test")
        assert settings.llm_model == "llama-3.3-70b-versatile"
        assert settings.chunk_size == 1000
        assert settings.chunk_overlap == 200
        assert settings.vector_weight == 0.6
        assert settings.embedding_model_name == "embed-english-v3.0"

    def test_settings_override(self):
        """Settings should accept overrides."""
        settings = get_settings(
            groq_api_key="test",
            cohere_api_key="test",
            chunk_size=512,
            llm_temperature=0.5,
        )
        assert settings.chunk_size == 512
        assert settings.llm_temperature == 0.5

    def test_temperature_validation(self):
        """Temperature should be bounded [0, 2]."""
        with pytest.raises(Exception):
            Settings(groq_api_key="test", cohere_api_key="test", llm_temperature=3.0)


# ── Schema Tests ──────────────────────────────────────────────────────────────


class TestSchemas:
    """Tests for data schemas."""

    def test_document_chunk_creation(self):
        chunk = DocumentChunk(content="test content", page=1, chunk_type=ChunkType.TEXT)
        assert chunk.content == "test content"
        assert chunk.chunk_type == ChunkType.TEXT

    def test_retrieved_document(self):
        doc = RetrievedDocument(content="results show", page=5, chunk_type="table")
        assert doc.page == 5
        assert doc.chunk_type == "table"

    def test_generation_result(self):
        result = GenerationResult(
            query="What is the contribution?",
            response="The paper proposes...",
            model="llama-3.3-70b-versatile",
        )
        assert result.query == "What is the contribution?"
        assert result.model == "llama-3.3-70b-versatile"

    def test_ingest_result(self):
        result = IngestResult(
            document_id="abc123",
            filename="paper.pdf",
            total_chunks=50,
            text_chunks=40,
            table_chunks=5,
            image_chunks=5,
            pages_processed=10,
        )
        assert result.total_chunks == 50


# ── Prompt Registry Tests ─────────────────────────────────────────────────────


class TestPromptRegistry:
    """Tests for prompt versioning and registry."""

    def test_default_prompts_registered(self):
        """Default prompts should be registered on import."""
        assert "paper_qa:v1" in PROMPT_REGISTRY
        assert "paper_analysis:v1" in PROMPT_REGISTRY
        assert "faithfulness_eval:v1" in PROMPT_REGISTRY

    def test_get_prompt(self):
        prompt = get_prompt("paper_qa", "v1")
        assert prompt.name == "paper_qa"
        assert "{query}" in prompt.user_template
        assert "{context}" in prompt.user_template

    def test_get_nonexistent_prompt(self):
        with pytest.raises(KeyError):
            get_prompt("nonexistent", "v99")

    def test_prompt_formatting(self):
        prompt = get_prompt("paper_qa", "v1")
        formatted = prompt.format_user(query="What is X?", context="X is Y.")
        assert "What is X?" in formatted
        assert "X is Y." in formatted

    def test_custom_prompt_registration(self):
        custom = PromptTemplate(
            name="custom_test",
            version="v1",
            system_prompt="You are a test.",
            user_template="Q: {query}\nC: {context}",
        )
        register_prompt(custom)
        retrieved = get_prompt("custom_test", "v1")
        assert retrieved.name == "custom_test"


# ── Ingestion Tests ───────────────────────────────────────────────────────────


class TestIngestion:
    """Tests for PDF validation."""

    def test_validate_nonexistent_file(self):
        from researchmind.ingestion.pdf_loader import validate_pdf

        with pytest.raises(IngestionError, match="File not found"):
            validate_pdf("/nonexistent/path.pdf")

    def test_validate_non_pdf(self, tmp_path):
        from researchmind.ingestion.pdf_loader import validate_pdf

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("not a pdf")
        with pytest.raises(IngestionError, match="Not a PDF"):
            validate_pdf(str(txt_file))


# ── Evaluation Tests ──────────────────────────────────────────────────────────


class TestEvaluator:
    """Tests for RAG evaluation framework."""

    def test_retrieval_metrics_perfect(self):
        evaluator = RAGEvaluator()
        metrics = evaluator.evaluate_retrieval(
            queries=["q1", "q2"],
            retrieved_docs=[["relevant doc 1", "other"], ["relevant doc 2", "other"]],
            relevant_docs=[["relevant doc 1"], ["relevant doc 2"]],
        )
        assert metrics["hit_rate"] == 1.0
        assert metrics["mrr"] == 1.0

    def test_retrieval_metrics_none_found(self):
        evaluator = RAGEvaluator()
        metrics = evaluator.evaluate_retrieval(
            queries=["q1"],
            retrieved_docs=[["unrelated 1", "unrelated 2"]],
            relevant_docs=[["actual relevant"]],
        )
        assert metrics["hit_rate"] == 0.0
        assert metrics["mrr"] == 0.0

    def test_retrieval_metrics_mrr_rank2(self):
        evaluator = RAGEvaluator()
        metrics = evaluator.evaluate_retrieval(
            queries=["q1"],
            retrieved_docs=[["wrong", "correct answer"]],
            relevant_docs=[["correct answer"]],
        )
        assert metrics["hit_rate"] == 1.0
        assert metrics["mrr"] == 0.5  # Found at rank 2 → 1/2

    def test_faithfulness_without_llm(self):
        evaluator = RAGEvaluator(llm=None)
        from researchmind.core.exceptions import EvaluationError

        with pytest.raises(EvaluationError, match="LLM required"):
            evaluator.evaluate_faithfulness("q", "ctx", "ans")
