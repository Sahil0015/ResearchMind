"""
Versioned prompt registry for systematic prompt management.

Prompts are first-class engineering artifacts — they need versioning,
documentation, and structured management just like code. This registry
enables:
  - Prompt versioning (A/B testing, rollback)
  - Tracking which prompt version produced which output
  - Consistent prompt formatting across the pipeline
"""

from typing import Dict
from dataclasses import dataclass

from researchmind.core.logging import setup_logger

logger = setup_logger("researchmind.generation.prompts")


@dataclass
class PromptTemplate:
    """A versioned prompt template with metadata."""

    name: str
    version: str
    system_prompt: str
    user_template: str  # Must contain {context} and {query} placeholders
    description: str = ""

    def format_user(self, query: str, context: str) -> str:
        """Format the user template with query and context."""
        return self.user_template.format(query=query, context=context)

    @property
    def key(self) -> str:
        """Unique identifier for this prompt version."""
        return f"{self.name}:{self.version}"


# ── Global Prompt Registry ────────────────────────────────────────────────────

PROMPT_REGISTRY: Dict[str, PromptTemplate] = {}


def register_prompt(template: PromptTemplate) -> None:
    """Register a prompt template in the global registry."""
    PROMPT_REGISTRY[template.key] = template
    logger.debug(f"Registered prompt: {template.key}")


def get_prompt(name: str, version: str = "v1") -> PromptTemplate:
    """
    Retrieve a prompt template by name and version.

    Args:
        name: Prompt name (e.g. 'paper_qa').
        version: Prompt version (e.g. 'v1').

    Returns:
        PromptTemplate instance.

    Raises:
        KeyError: If the prompt is not registered.
    """
    key = f"{name}:{version}"
    if key not in PROMPT_REGISTRY:
        available = list(PROMPT_REGISTRY.keys())
        raise KeyError(f"Prompt not found: {key}. Available: {available}")
    return PROMPT_REGISTRY[key]


# ── Default Prompts ───────────────────────────────────────────────────────────
# NEW FEATURE: Citation + Evidence Grounding
# Updated prompts require citing chunk_ids for every claim

register_prompt(
    PromptTemplate(
        name="paper_qa",
        version="v1",
        description="General Q&A about a research paper with citation grounding",
        system_prompt=(
            "You are a senior research scientist with expertise in analyzing academic papers. "
            "Answer questions based ONLY on the provided context from the paper. "
            "If the context does not contain sufficient information, state that explicitly. "
            "IMPORTANT: Cite your sources using the chunk_ids provided in the context. "
            "Format citations as [chunk_id] at the end of each claim."
        ),
        user_template=(
            "Context from the paper:\n{context}\n\n"
            "Question: {query}\n\n"
            "Provide a detailed, evidence-based answer with chunk_id citations:"
        ),
    )
)

# NEW FEATURE: Citation + Evidence Grounding - v2 with stricter citation requirements
register_prompt(
    PromptTemplate(
        name="paper_qa",
        version="v2",
        description="Q&A with strict citation requirements (v2)",
        system_prompt=(
            "You are a senior research scientist analyzing academic papers. "
            "Answer questions based ONLY on the provided context. "
            "CRITICAL REQUIREMENTS:\n"
            "1. Every factual claim MUST include a [chunk_id] citation\n"
            "2. Use exact chunk_ids from the context (e.g., [chunk_0], [chunk_5])\n"
            "3. If information is not in the context, explicitly state 'Not found in provided context'\n"
            "4. Be precise and technical"
        ),
        user_template=(
            "Context from the paper (each section includes its chunk_id):\n{context}\n\n"
            "Question: {query}\n\n"
            "Answer with citations [chunk_id] for every claim:"
        ),
    )
)

register_prompt(
    PromptTemplate(
        name="paper_analysis",
        version="v1",
        description="Structured analysis prompt used by CrewAI agents",
        system_prompt=(
            "You are a senior research scientist conducting a thorough analysis "
            "of an academic paper. Provide detailed technical analysis grounded "
            "in the paper content. Include specific details, mathematical "
            "formulations, and experimental findings when present."
        ),
        user_template=(
            "Paper context:\n{context}\n\n"
            "Analysis task: {query}\n\n"
            "Provide a comprehensive, structured analysis:"
        ),
    )
)

register_prompt(
    PromptTemplate(
        name="faithfulness_eval",
        version="v1",
        description="LLM-as-judge prompt for faithfulness evaluation",
        system_prompt=(
            "You are an evaluation judge. Your task is to assess whether an answer "
            "is faithful to the provided context — meaning every claim in the answer "
            "must be supported by the context."
        ),
        user_template=(
            "Context:\n{context}\n\n"
            "Answer to evaluate:\n{query}\n\n"
            "Rate the faithfulness from 0.0 to 1.0, where 1.0 means every claim "
            "is fully supported by the context. Respond ONLY with a JSON object:\n"
            '{{"score": <float>, "reasoning": "<brief explanation>"}}'
        ),
    )
)
