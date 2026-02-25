"""
Generation module for ResearchMind.

Includes LLM client, prompt registry, and JSON parsing/validation.
"""

from researchmind.generation.llm_client import get_llm, generate_response
from researchmind.generation.prompts import get_prompt, register_prompt, PromptTemplate
from researchmind.generation.json_parser import (
    parse_json_output,
    parse_json_output_sync,
    parse_with_repair,
    merge_structured_outputs,
)

__all__ = [
    "get_llm",
    "generate_response",
    "get_prompt",
    "register_prompt",
    "PromptTemplate",
    "parse_json_output",
    "parse_json_output_sync",
    "parse_with_repair",
    "merge_structured_outputs",
]