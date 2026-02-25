"""
NEW FEATURE: Structured JSON Outputs (Schema-Validated)

JSON parsing and validation layer for agent outputs.
Includes retry logic with repair prompts for robustness.

Architecture:
    1. Attempt to parse raw agent output as JSON
    2. Validate against Pydantic schema
    3. If parsing fails, send repair prompt to LLM
    4. Return structured output or fallback with error logging
"""

from __future__ import annotations

import json
import re
from typing import TypeVar, Type, Optional, Tuple, TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import GenerationError

if TYPE_CHECKING:
    from researchmind.core.schemas import (
        AnalysisOutput,
        AgentContributionsOutput,
        AgentMethodologyOutput,
        AgentCritiqueOutput,
    )

logger = setup_logger("researchmind.generation.json_parser")

T = TypeVar("T", bound=BaseModel)

# Maximum repair attempts before falling back
MAX_REPAIR_ATTEMPTS = 2


def extract_json_from_text(text: str) -> Optional[str]:
    """
    Extract JSON object from text that may contain markdown code blocks or prose.
    
    Handles common LLM output formats:
    - ```json ... ```
    - ```{ ... }```
    - Direct JSON objects
    - JSON embedded in natural language
    """
    # Try extracting from markdown code blocks first
    code_block_patterns = [
        r'```json\s*([\s\S]*?)\s*```',
        r'```\s*([\s\S]*?)\s*```',
    ]
    
    for pattern in code_block_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate.startswith('{') or candidate.startswith('['):
                return candidate
    
    # Try finding a JSON object directly
    # Find the first { and match to its closing }
    start_idx = text.find('{')
    if start_idx == -1:
        return None
    
    # Track brace depth to find matching close brace
    depth = 0
    in_string = False
    escape_next = False
    
    for i, char in enumerate(text[start_idx:], start=start_idx):
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start_idx:i + 1]
    
    return None


def parse_json_output(
    raw_output: str,
    schema: Type[T],
) -> Tuple[Optional[T], Optional[str]]:
    """
    Parse raw agent output into a validated Pydantic model.
    
    Args:
        raw_output: Raw text output from agent (may contain JSON).
        schema: Pydantic model class to validate against.
    
    Returns:
        Tuple of (parsed_model, error_message).
        If successful, error_message is None.
        If failed, parsed_model is None and error_message contains details.
    """
    # Step 1: Extract JSON from text
    json_str = extract_json_from_text(raw_output)
    if not json_str:
        return None, f"No JSON object found in output. Raw output: {raw_output[:500]}..."
    
    # Step 2: Parse JSON
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        return None, f"JSON decode error: {e}. Extracted: {json_str[:300]}..."
    
    # Step 3: Validate with Pydantic
    try:
        model = schema.model_validate(data)
        return model, None
    except ValidationError as e:
        return None, f"Schema validation error: {e}"


def get_repair_prompt(
    raw_output: str,
    schema: Type[T],
    error_message: str,
) -> str:
    """
    Generate a repair prompt to fix malformed JSON output.
    
    Args:
        raw_output: The original malformed output.
        schema: Expected Pydantic schema.
        error_message: Description of what went wrong.
    
    Returns:
        Prompt text for the LLM to produce corrected JSON.
    """
    schema_json = schema.model_json_schema()
    
    return f"""Your previous output could not be parsed as valid JSON.

ERROR: {error_message}

Your original output:
{raw_output[:1000]}{"..." if len(raw_output) > 1000 else ""}

Please provide ONLY a valid JSON object matching this schema:
{json.dumps(schema_json, indent=2)}

IMPORTANT:
- Output ONLY the JSON object, no markdown code blocks, no explanations.
- Ensure all required fields are present.
- Use proper JSON syntax (double quotes for strings, no trailing commas).
"""


async def parse_with_repair(
    raw_output: str,
    schema: Type[T],
    llm_repair_func,
) -> Tuple[Optional[T], list]:
    """
    Parse JSON output with automatic repair attempts via LLM.
    
    Args:
        raw_output: Raw text output from agent.
        schema: Pydantic model class to validate against.
        llm_repair_func: Async function(prompt: str) -> str to call LLM for repair.
    
    Returns:
        Tuple of (parsed_model, list_of_errors).
        parsed_model is the successfully parsed output or None.
        list_of_errors contains all errors encountered during parsing/repair.
    """
    errors = []
    current_output = raw_output
    
    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        result, error = parse_json_output(current_output, schema)
        
        if result is not None:
            if attempt > 0:
                logger.info(f"JSON repair succeeded on attempt {attempt}")
            return result, errors
        
        errors.append(f"Attempt {attempt + 1}: {error}")
        logger.warning(f"JSON parsing failed (attempt {attempt + 1}): {error}")
        
        # Don't try repair after the last attempt
        if attempt >= MAX_REPAIR_ATTEMPTS:
            break
        
        # Generate repair prompt and try again
        try:
            repair_prompt = get_repair_prompt(current_output, schema, error)
            current_output = await llm_repair_func(repair_prompt)
            logger.info(f"Repair attempt {attempt + 1} generated new output")
        except Exception as e:
            errors.append(f"Repair call failed: {e}")
            logger.error(f"LLM repair call failed: {e}")
            break
    
    return None, errors


def parse_json_output_sync(
    raw_output: str,
    schema: Type[T],
    llm_repair_func=None,
    max_repairs: int = MAX_REPAIR_ATTEMPTS,
) -> Tuple[Optional[T], list]:
    """
    Synchronous version of parse_with_repair.
    
    Args:
        raw_output: Raw text output from agent.
        schema: Pydantic model class to validate against.
        llm_repair_func: Optional sync function(prompt: str) -> str for repair.
        max_repairs: Maximum repair attempts.
    
    Returns:
        Tuple of (parsed_model, list_of_errors).
    """
    errors = []
    current_output = raw_output
    
    for attempt in range(max_repairs + 1):
        result, error = parse_json_output(current_output, schema)
        
        if result is not None:
            if attempt > 0:
                logger.info(f"JSON repair succeeded on attempt {attempt}")
            return result, errors
        
        errors.append(f"Attempt {attempt + 1}: {error}")
        logger.warning(f"JSON parsing failed (attempt {attempt + 1}): {error}")
        
        if attempt >= max_repairs or llm_repair_func is None:
            break
        
        try:
            repair_prompt = get_repair_prompt(current_output, schema, error)
            current_output = llm_repair_func(repair_prompt)
            logger.info(f"Repair attempt {attempt + 1} generated new output")
        except Exception as e:
            errors.append(f"Repair call failed: {e}")
            logger.error(f"LLM repair call failed: {e}")
            break
    
    return None, errors


def merge_structured_outputs(
    contributions: Optional["AgentContributionsOutput"],
    methodology: Optional["AgentMethodologyOutput"],
    critique: Optional["AgentCritiqueOutput"],
) -> "AnalysisOutput":
    """
    Merge individual agent outputs into a unified AnalysisOutput.
    
    Args:
        contributions: Output from Research Analyst.
        methodology: Output from Methodology Expert.
        critique: Output from Critical Reviewer.
    
    Returns:
        Unified AnalysisOutput combining all agent findings.
    """
    from researchmind.core.schemas import AnalysisOutput, CitedClaim
    
    result = AnalysisOutput()
    all_citations = set()
    
    # Merge contributions
    if contributions:
        for claim in contributions.contributions:
            result.contributions.append(claim.claim)
            all_citations.update(claim.supporting_chunks)
        for claim in contributions.main_findings:
            result.results.append(claim.claim)
            all_citations.update(claim.supporting_chunks)
    
    # Merge methodology
    if methodology:
        for claim in methodology.methods:
            result.methods.append(claim.claim)
            all_citations.update(claim.supporting_chunks)
        result.datasets.extend(methodology.datasets)
    
    # Merge critique
    if critique:
        for claim in critique.stated_limitations:
            result.limitations.append(claim.claim)
            all_citations.update(claim.supporting_chunks)
        for claim in critique.unstated_limitations:
            result.limitations.append(f"[Unstated] {claim.claim}")
            all_citations.update(claim.supporting_chunks)
        result.future_work.extend(critique.future_directions)
    
    result.citations = list(all_citations)
    return result
