"""
Groq LLM client with singleton caching and structured error handling.

Uses langchain-groq for seamless integration with LangChain pipelines
and automatic LangSmith tracing when enabled.
"""

import os
import threading
from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import GenerationError

logger = setup_logger("researchmind.generation.llm_client")

# Module-level cache for the LLM client
_cached_llm: Optional[ChatGroq] = None
_cached_config: Optional[tuple] = None
_llm_lock = threading.Lock()  # SAFETY PATCH: thread-safe singleton access


def get_llm(
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.1,
    max_tokens: int = 4096,
    api_key: Optional[str] = None,
) -> ChatGroq:
    """
    Get or create a cached Groq LLM client.

    Uses singleton pattern to avoid re-initializing the client on every call.

    Args:
        model: Groq model identifier.
        temperature: Sampling temperature (lower = more deterministic).
        max_tokens: Maximum output tokens.
        api_key: Groq API key (falls back to GROQ_API_KEY env var).

    Returns:
        ChatGroq instance ready for inference.

    Raises:
        GenerationError: If API key is missing or client init fails.
    """
    global _cached_llm, _cached_config

    config = (model, temperature, max_tokens)
    if _cached_llm is not None and _cached_config == config:
        return _cached_llm

    # SAFETY PATCH: lock protects check-then-act race on global singleton
    with _llm_lock:
        # Double-check after acquiring lock
        if _cached_llm is not None and _cached_config == config:
            return _cached_llm

        key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise GenerationError(
                "GROQ_API_KEY not set. Provide it via environment variable or settings."
            )

        try:
            logger.info(f"Initializing Groq LLM: {model} (temp={temperature}, max_tokens={max_tokens})")
            llm = ChatGroq(
                model=model,
                api_key=key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            _cached_llm = llm
            _cached_config = config
            return llm
        except Exception as e:
            raise GenerationError(f"Failed to initialize Groq LLM: {e}") from e


def generate_response(
    query: str,
    context: str,
    llm: Optional[ChatGroq] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """
    Generate a response using the Groq LLM with retrieval context.

    Separates retrieval from generation — the context is provided as input,
    not fetched inside this function. This separation enables:
      - Caching retrieval results independently
      - Testing generation with mock context
      - Measuring retrieval and generation quality separately

    Args:
        query: User question.
        context: Retrieved document context (pre-formatted).
        llm: ChatGroq instance (creates one if None).
        system_prompt: Optional system prompt override.

    Returns:
        Generated response text.

    Raises:
        GenerationError: If LLM inference fails.
    """
    if llm is None:
        llm = get_llm()

    if system_prompt is None:
        system_prompt = (
            "You are a senior research scientist analyzing academic papers. "
            "Answer questions based ONLY on the provided context from the paper. "
            "If the context does not contain enough information, state that explicitly. "
            "Cite page numbers or sections when possible. Be precise and technical."
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"),
    ]

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        raise GenerationError(f"LLM generation failed: {e}") from e


def clear_llm_cache() -> None:
    """Clear the cached LLM client. Useful for testing or config changes."""
    global _cached_llm, _cached_config
    _cached_llm = None
    _cached_config = None
    logger.debug("LLM client cache cleared")
