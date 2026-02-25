"""
Custom exception hierarchy for PaperMind.

Each exception type maps to a distinct pipeline stage, enabling:
  - Targeted error handling and retry policies
  - Clear error reporting in APIs and UIs
  - Structured logging with error classification
"""


class PaperMindError(Exception):
    """Base exception for all PaperMind errors."""
    pass


class IngestionError(PaperMindError):
    """Raised when PDF loading, parsing, or chunking fails."""
    pass


class EmbeddingError(PaperMindError):
    """Raised when embedding model loading or encoding fails."""
    pass


class RetrievalError(PaperMindError):
    """Raised when vector store construction or search fails."""
    pass


class RerankingError(PaperMindError):
    """Raised when the Cohere reranker fails."""
    pass


class GenerationError(PaperMindError):
    """Raised when Groq LLM inference fails."""
    pass


class AgentError(PaperMindError):
    """Raised when CrewAI agent orchestration fails."""
    pass


class ConfigurationError(PaperMindError):
    """Raised when required configuration is missing or invalid."""
    pass


class EvaluationError(PaperMindError):
    """Raised when the evaluation pipeline fails."""
    pass


# NEW FEATURE: Structured JSON Outputs
class ParsingError(PaperMindError):
    """Raised when JSON parsing or validation fails."""
    pass
