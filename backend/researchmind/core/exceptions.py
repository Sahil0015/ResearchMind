"""
Custom exception hierarchy for ResearchMind.

Each exception type maps to a distinct pipeline stage, enabling:
  - Targeted error handling and retry policies
  - Clear error reporting in APIs and UIs
  - Structured logging with error classification
"""


class ResearchMindError(Exception):
    """Base exception for all ResearchMind errors."""
    pass


class IngestionError(ResearchMindError):
    """Raised when PDF loading, parsing, or chunking fails."""
    pass


class EmbeddingError(ResearchMindError):
    """Raised when embedding model loading or encoding fails."""
    pass


class RetrievalError(ResearchMindError):
    """Raised when vector store construction or search fails."""
    pass


class RerankingError(ResearchMindError):
    """Raised when the Cohere reranker fails."""
    pass


class GenerationError(ResearchMindError):
    """Raised when Groq LLM inference fails."""
    pass


class AgentError(ResearchMindError):
    """Raised when CrewAI agent orchestration fails."""
    pass


class ConfigurationError(ResearchMindError):
    """Raised when required configuration is missing or invalid."""
    pass


class EvaluationError(ResearchMindError):
    """Raised when the evaluation pipeline fails."""
    pass


# NEW FEATURE: Structured JSON Outputs
class ParsingError(ResearchMindError):
    """Raised when JSON parsing or validation fails."""
    pass
