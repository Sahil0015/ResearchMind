"""
LangSmith tracing configuration for observability and token tracking.

LangSmith provides automatic tracing for all LangChain operations:
  - Token usage per LLM call (input/output tokens, cost)
  - Latency per pipeline stage (retrieval, generation, reranking)
  - Input/output pairs for debugging
  - Full trace visualization in the LangSmith dashboard

Setup: Provide your LANGCHAIN_API_KEY and all LangChain operations
are automatically instrumented — no code changes needed.

Dashboard: https://smith.langchain.com
"""

import os
from typing import Optional

from researchmind.core.logging import setup_logger

logger = setup_logger("researchmind.tracing.langsmith")


def setup_tracing(
    api_key: Optional[str] = None,
    project: str = "researchmind",
    enabled: bool = True,
) -> bool:
    """
    Configure LangSmith tracing via environment variables.

    Once configured, all LangChain operations (embeddings, LLM calls,
    retrievals, reranking) are automatically traced.

    Args:
        api_key: LangSmith API key (falls back to LANGCHAIN_API_KEY env var).
        project: LangSmith project name for organizing traces.
        enabled: Whether to enable tracing.

    Returns:
        True if tracing was successfully configured, False otherwise.
    """
    if not enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        logger.info("LangSmith tracing disabled")
        return False

    key = api_key or os.environ.get("LANGCHAIN_API_KEY", "")

    if not key:
        logger.info(
            "LangSmith API key not provided. Tracing disabled. "
            "Set LANGCHAIN_API_KEY to enable token tracking and observability."
        )
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = key
    os.environ["LANGCHAIN_PROJECT"] = project
    os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"

    logger.info(f"LangSmith tracing enabled — project: {project}")
    return True


def get_tracing_status() -> dict:
    """
    Return current tracing configuration status.

    Useful for displaying tracing state in the UI.
    """
    return {
        "enabled": os.environ.get("LANGCHAIN_TRACING_V2", "false") == "true",
        "project": os.environ.get("LANGCHAIN_PROJECT", ""),
        "endpoint": os.environ.get("LANGCHAIN_ENDPOINT", ""),
        "api_key_set": bool(os.environ.get("LANGCHAIN_API_KEY", "")),
    }
