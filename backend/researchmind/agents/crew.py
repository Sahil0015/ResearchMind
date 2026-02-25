"""
Section-based multi-agent analysis for research papers.

Architecture:
    Instead of 4 heavy CrewAI agents each making multiple tool calls,
    uses 3 lightweight focused LLM calls with pre-retrieved context:

      Agent 1 — Summarizer:       Summary + Key Findings
      Agent 2 — Technical Analyst: Methodology + Technical Details
      Agent 3 — Impact Assessor:   Broader Impact & Future Directions + Strengths + Limitations

    This design:
      - Reduces total LLM calls from 10+ (agents+tools) to exactly 3
      - Eliminates tool-call overhead (context pre-retrieved once)
      - Adds delays between calls to avoid Groq rate limits
      - Uses focused prompts → fewer tokens per call
      - Retry with exponential backoff on 429 (rate limit) errors
"""

import re
import time
from typing import List, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import AgentError, GenerationError
from researchmind.core.schemas import SectionAnalysisResult
from researchmind.generation.llm_client import get_llm
from researchmind.tracing.metrics import get_metrics_tracker

logger = setup_logger("researchmind.agents.crew")

# ── Rate Limit Configuration ─────────────────────────────────────────────────
RATE_LIMIT_DELAY = 5       # seconds between consecutive LLM calls
MAX_RETRIES = 3            # retries on rate limit errors
RETRY_BASE_DELAY = 10      # base delay for exponential backoff (seconds)
CONTEXT_CHUNK_LIMIT = 20   # max chunks to include in context


def _call_llm_with_retry(llm, messages, retries: int = MAX_RETRIES) -> str:
    """
    Call the LLM with exponential backoff retry on rate-limit errors.

    Args:
        llm: ChatGroq instance.
        messages: List of SystemMessage / HumanMessage.
        retries: Maximum number of retry attempts.

    Returns:
        LLM response text.

    Raises:
        GenerationError: If all retries are exhausted.
    """
    for attempt in range(retries):
        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            error_str = str(e).lower()
            is_rate_limit = any(
                phrase in error_str
                for phrase in ["rate_limit", "429", "rate limit", "too many requests", "quota"]
            )
            if is_rate_limit and attempt < retries - 1:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    f"Rate limited (attempt {attempt + 1}/{retries}), "
                    f"retrying in {delay}s..."
                )
                time.sleep(delay)
            else:
                raise GenerationError(
                    f"LLM call failed after {attempt + 1} attempt(s): {e}"
                ) from e

    raise GenerationError(f"LLM call failed after {retries} retries due to rate limiting")


def _retrieve_comprehensive_context(retriever, queries: List[str], max_chunks: int = CONTEXT_CHUNK_LIMIT) -> str:
    """
    Pre-retrieve context for all sections in a single pass.

    Runs multiple retrieval queries, deduplicates results, and returns
    a single context string shared across all section agents.

    Args:
        retriever: The hybrid retriever (FAISS + BM25 + reranker).
        queries: List of retrieval queries covering all analysis aspects.
        max_chunks: Maximum total chunks to include.

    Returns:
        Formatted context string with chunk_ids and page numbers.
    """
    seen_content_hashes = set()
    unique_chunks = []

    for query in queries:
        try:
            docs = retriever.invoke(query)
            for doc in docs:
                # Deduplicate by content hash
                content_hash = hash(doc.page_content.strip()[:200])
                if content_hash not in seen_content_hashes:
                    seen_content_hashes.add(content_hash)
                    chunk_id = doc.metadata.get("chunk_id", f"chunk_{len(unique_chunks)}")
                    page = doc.metadata.get("page", "?")
                    section = doc.metadata.get("section_title", "")
                    header = f"[{chunk_id} | Page {page}"
                    if section:
                        header += f" | {section}"
                    header += "]"
                    unique_chunks.append(f"{header}\n{doc.page_content}")
        except Exception as e:
            logger.warning(f"Retrieval failed for query '{query[:50]}...': {e}")

    # Limit total context size
    context = "\n\n".join(unique_chunks[:max_chunks])
    logger.info(f"Pre-retrieved {len(unique_chunks)} unique chunks for analysis context")
    return context


def _run_section_agent(
    llm,
    agent_name: str,
    section_name: str,
    prompt: str,
    context: str,
) -> str:
    """
    Run a single section agent — one focused LLM call.

    Args:
        llm: ChatGroq instance.
        agent_name: Name of the agent (for logging).
        section_name: Human-readable section name.
        prompt: The section-specific analysis prompt.
        context: Pre-retrieved paper context.

    Returns:
        LLM response text for the requested sections.
    """
    system_prompt = (
        f"You are the '{agent_name}', a specialized research paper analysis agent. "
        f"Your task is to produce the '{section_name}' section(s) of a structured paper analysis. "
        "Analyze the paper content provided below and produce clear, detailed analysis. "
        "Use bullet points (•) for list items. Be specific, cite details from the paper, "
        "and reference page numbers where possible."
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Paper Content:\n\n{context}\n\n---\n\nTask:\n{prompt}"),
    ]

    start = time.time()
    result = _call_llm_with_retry(llm, messages)
    latency_ms = (time.time() - start) * 1000

    # Record metrics
    metrics = get_metrics_tracker()
    metrics.record_operation(
        operation_type="agent",
        operation_name=agent_name,
        latency_ms=latency_ms,
        tokens_output=len(result) // 4,
        metadata={"section": section_name},
    )

    logger.info(f"{agent_name} completed in {latency_ms:.0f}ms")
    return result


# ── Section Prompts ───────────────────────────────────────────────────────────

SUMMARY_PROMPT = (
    "Generate TWO sections for this research paper:\n\n"
    "1. **Summary**: Write a comprehensive 2-3 paragraph summary covering "
    "the research question, the approach taken, the main results, and overall conclusions. "
    "Include specific details like model names, dataset names, and key metrics.\n\n"
    "2. **Key Findings**: List the paper's most important findings and contributions "
    "as bullet points. Each bullet should be specific and evidence-based.\n\n"
    "Format your response EXACTLY as:\n"
    "--- Summary ---\n"
    "[Your summary paragraphs here]\n\n"
    "--- Key Findings ---\n"
    "• [Finding 1]\n"
    "• [Finding 2]\n"
    "• [Finding 3]\n"
    "..."
)

METHODOLOGY_PROMPT = (
    "Generate TWO sections for this research paper:\n\n"
    "1. **Methodology**: Describe the paper's research methodology in detail, including:\n"
    "   - The overall approach and framework\n"
    "   - Datasets used and their characteristics\n"
    "   - Evaluation metrics and baselines\n"
    "   - Experimental setup and training procedures\n\n"
    "2. **Technical Details**: Explain the key technical aspects including:\n"
    "   - Core algorithms and mathematical formulations\n"
    "   - Model architecture details\n"
    "   - Any novel technical contributions\n"
    "   - Implementation specifics\n\n"
    "Format your response EXACTLY as:\n"
    "--- Methodology ---\n"
    "[Your methodology description here]\n\n"
    "--- Technical Details ---\n"
    "[Your technical details here]"
)

IMPACT_PROMPT = (
    "Generate THREE sections for this research paper:\n\n"
    "1. **Broader Impact & Future Directions**: Discuss:\n"
    "   - The broader implications of this research for the field\n"
    "   - Potential real-world applications\n"
    "   - Suggested future research directions\n"
    "   - How this work could be extended or improved\n\n"
    "2. **Strengths**: List the paper's key strengths as bullet points.\n\n"
    "3. **Limitations**: List the paper's limitations and weaknesses as bullet points.\n\n"
    "Format your response EXACTLY as:\n"
    "--- Broader Impact & Future Directions ---\n"
    "[Your impact analysis here]\n\n"
    "--- Strengths ---\n"
    "• [Strength 1]\n"
    "• [Strength 2]\n"
    "...\n\n"
    "--- Limitations ---\n"
    "• [Limitation 1]\n"
    "• [Limitation 2]\n"
    "..."
)


# ── Section Parsing ───────────────────────────────────────────────────────────

def _extract_section(text: str, section_name: str) -> str:
    """Extract content between a section header and the next section header."""
    # Try multiple header formats
    patterns = [
        rf"---\s*{re.escape(section_name)}\s*---",
        rf"\*\*{re.escape(section_name)}\*\*",
        rf"##\s*{re.escape(section_name)}",
        re.escape(section_name) + r"\s*[:\n]",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            start = match.end()
            # Find the next section header
            next_section = re.search(r"\n---\s+.+?\s*---", text[start:])
            if next_section:
                return text[start:start + next_section.start()].strip()
            return text[start:].strip()

    return text.strip()


def _extract_bullets(text: str) -> List[str]:
    """Extract bullet points from text, returning a list of strings."""
    bullets = []
    for line in text.split("\n"):
        line = line.strip()
        if line and (line[0] in "•-*" or (len(line) > 2 and line[1] == "." and line[0].isdigit())):
            bullet = line.lstrip("•-* ").strip()
            # Also handle "1. item" format
            bullet = re.sub(r"^\d+\.\s*", "", bullet)
            if bullet:
                bullets.append(bullet)
    return bullets if bullets else ([text.strip()] if text.strip() else [])


def _parse_section_outputs(
    agent1_output: str,
    agent2_output: str,
    agent3_output: str,
    paper_name: str,
    total_latency_ms: float,
) -> SectionAnalysisResult:
    """Parse raw agent outputs into a structured SectionAnalysisResult."""
    summary = _extract_section(agent1_output, "Summary")
    key_findings_text = _extract_section(agent1_output, "Key Findings")
    key_findings = _extract_bullets(key_findings_text)

    methodology = _extract_section(agent2_output, "Methodology")
    technical_details = _extract_section(agent2_output, "Technical Details")

    broader_impact = _extract_section(agent3_output, "Broader Impact & Future Directions")
    if not broader_impact or broader_impact == agent3_output.strip():
        broader_impact = _extract_section(agent3_output, "Broader Impact")

    strengths_text = _extract_section(agent3_output, "Strengths")
    limitations_text = _extract_section(agent3_output, "Limitations")
    strengths = _extract_bullets(strengths_text)
    limitations = _extract_bullets(limitations_text)

    return SectionAnalysisResult(
        paper_name=paper_name,
        summary=summary,
        key_findings=key_findings,
        methodology=methodology,
        technical_details=technical_details,
        broader_impact_and_future_directions=broader_impact,
        strengths=strengths,
        limitations=limitations,
        total_latency_ms=total_latency_ms,
        agent_outputs={
            "summarizer": agent1_output,
            "technical_analyst": agent2_output,
            "impact_assessor": agent3_output,
        },
    )


# ── Main Entry Points ────────────────────────────────────────────────────────

def run_section_analysis(
    retriever,
    model: str = "llama-3.3-70b-versatile",
    paper_name: str = "",
) -> SectionAnalysisResult:
    """
    Run section-based paper analysis using 3 focused LLM calls.

    Architecture:
        1. Pre-retrieve comprehensive context (one retrieval pass)
        2. Agent 1 — Summarizer:        Summary + Key Findings
        3. Agent 2 — Technical Analyst:  Methodology + Technical Details
        4. Agent 3 — Impact Assessor:    Broader Impact + Strengths + Limitations

    Each agent gets the same pre-retrieved context and makes a single LLM call.
    Delays between calls prevent Groq rate-limit errors (429).

    Args:
        retriever: The hybrid reranking retriever.
        model: Groq model identifier.
        paper_name: Name of the paper being analyzed.

    Returns:
        SectionAnalysisResult with all six analysis sections.

    Raises:
        AgentError: If the analysis pipeline fails.
    """
    start_time = time.time()

    try:
        # Step 1: Pre-retrieve comprehensive context
        logger.info(f"Starting section analysis for: {paper_name or 'unnamed paper'}")
        retrieval_queries = [
            "main contributions, research question, abstract, and summary of the paper",
            "methodology, approach, experiments, technical details, algorithms, and model architecture",
            "results, findings, performance metrics, evaluation, and comparison with baselines",
            "limitations, strengths, weaknesses, future work, broader impact, and conclusion",
        ]
        context = _retrieve_comprehensive_context(retriever, retrieval_queries)

        # Step 2: Initialize LLM with reduced max_tokens for focused output
        llm = get_llm(model=model, temperature=0.1, max_tokens=2048)

        # Step 3: Run Agent 1 — Summarizer
        logger.info("Agent 1/3: Summarizer (Summary + Key Findings)...")
        agent1_output = _run_section_agent(
            llm, "Summarizer Agent", "Summary + Key Findings",
            SUMMARY_PROMPT, context,
        )

        # Rate limit delay
        logger.info(f"Rate limit delay: {RATE_LIMIT_DELAY}s...")
        time.sleep(RATE_LIMIT_DELAY)

        # Step 4: Run Agent 2 — Technical Analyst
        logger.info("Agent 2/3: Technical Analyst (Methodology + Technical Details)...")
        agent2_output = _run_section_agent(
            llm, "Technical Analyst Agent", "Methodology + Technical Details",
            METHODOLOGY_PROMPT, context,
        )

        # Rate limit delay
        logger.info(f"Rate limit delay: {RATE_LIMIT_DELAY}s...")
        time.sleep(RATE_LIMIT_DELAY)

        # Step 5: Run Agent 3 — Impact Assessor
        logger.info("Agent 3/3: Impact Assessor (Broader Impact + Strengths + Limitations)...")
        agent3_output = _run_section_agent(
            llm, "Impact Assessor Agent", "Broader Impact + Strengths + Limitations",
            IMPACT_PROMPT, context,
        )

        total_latency = (time.time() - start_time) * 1000

        # Step 6: Parse outputs into structured result
        result = _parse_section_outputs(
            agent1_output, agent2_output, agent3_output,
            paper_name, total_latency,
        )

        logger.info(f"Section analysis complete: {total_latency:.0f}ms (3 agents)")
        return result

    except Exception as e:
        raise AgentError(f"Section analysis failed: {e}") from e
