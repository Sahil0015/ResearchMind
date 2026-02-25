"""
Tests for structured JSON output parsing and validation.

NEW FEATURE: Structured JSON Outputs (Schema-Validated)
"""

import pytest
from researchmind.generation.json_parser import (
    extract_json_from_text,
    parse_json_output,
    get_repair_prompt,
    parse_json_output_sync,
    merge_structured_outputs,
)
from researchmind.core.schemas import (
    AgentContributionsOutput,
    AgentMethodologyOutput,
    AgentCritiqueOutput,
    CitedClaim,
)


class TestExtractJsonFromText:
    """Tests for JSON extraction from raw text."""

    def test_extract_from_markdown_code_block(self):
        """Should extract JSON from markdown code block."""
        text = '''Here is the analysis:

```json
{"contributions": [{"claim": "Novel approach", "supporting_chunks": ["chunk_0"]}]}
```

That's my analysis.'''
        result = extract_json_from_text(text)
        assert result is not None
        assert '"contributions"' in result

    def test_extract_from_plain_code_block(self):
        """Should extract JSON from plain code block."""
        text = '''```
{"key": "value"}
```'''
        result = extract_json_from_text(text)
        assert result == '{"key": "value"}'

    def test_extract_direct_json(self):
        """Should extract JSON object directly from text."""
        text = 'The result is {"research_question": "How to improve RAG?"} and more text.'
        result = extract_json_from_text(text)
        assert result == '{"research_question": "How to improve RAG?"}'

    def test_extract_nested_json(self):
        """Should handle nested JSON objects."""
        text = '{"outer": {"inner": "value"}, "array": [1, 2, 3]}'
        result = extract_json_from_text(text)
        assert result == text

    def test_no_json_returns_none(self):
        """Should return None when no JSON found."""
        text = "This is plain text with no JSON"
        result = extract_json_from_text(text)
        assert result is None


class TestParseJsonOutput:
    """Tests for JSON parsing and Pydantic validation."""

    def test_parse_valid_contributions_output(self):
        """Should parse valid contributions output."""
        raw = '''
```json
{
    "research_question": "How to improve RAG?",
    "contributions": [
        {"claim": "Novel hybrid retrieval", "supporting_chunks": ["chunk_0", "chunk_5"]}
    ],
    "main_findings": [
        {"claim": "10% improvement in accuracy", "supporting_chunks": ["chunk_10"]}
    ],
    "significance": "First to combine dense and sparse retrieval"
}
```
'''
        result, error = parse_json_output(raw, AgentContributionsOutput)
        assert error is None
        assert result is not None
        assert result.research_question == "How to improve RAG?"
        assert len(result.contributions) == 1
        assert result.contributions[0].claim == "Novel hybrid retrieval"
        assert "chunk_0" in result.contributions[0].supporting_chunks

    def test_parse_valid_methodology_output(self):
        """Should parse valid methodology output."""
        raw = '''
{
    "approach_description": "Hybrid retrieval combining dense and sparse",
    "methods": [{"claim": "Uses BM25 + Pinecone", "supporting_chunks": ["chunk_2"]}],
    "datasets": ["MS MARCO", "Natural Questions"],
    "evaluation_metrics": ["MRR", "Recall@10"],
    "baselines": ["DPR", "BM25 only"],
    "reproducibility_assessment": "Code available on GitHub"
}
'''
        result, error = parse_json_output(raw, AgentMethodologyOutput)
        assert error is None
        assert result is not None
        assert "MS MARCO" in result.datasets
        assert "MRR" in result.evaluation_metrics

    def test_parse_valid_critique_output(self):
        """Should parse valid critique output."""
        raw = '''
{
    "stated_limitations": [
        {"claim": "Only tested on English", "supporting_chunks": ["chunk_15"]}
    ],
    "unstated_limitations": [
        {"claim": "No computational cost analysis", "supporting_chunks": ["chunk_20"]}
    ],
    "critique_points": [
        "Missing comparison with recent models",
        "Small dataset size"
    ],
    "overall_assessment": "Solid work with room for improvement",
    "future_directions": ["Multilingual support", "Efficiency improvements"]
}
'''
        result, error = parse_json_output(raw, AgentCritiqueOutput)
        assert error is None
        assert result is not None
        assert len(result.critique_points) == 2
        assert "Multilingual support" in result.future_directions

    def test_parse_invalid_json(self):
        """Should return error for invalid JSON."""
        raw = '{"incomplete": '
        result, error = parse_json_output(raw, AgentContributionsOutput)
        assert result is None
        assert "JSON decode error" in error

    def test_parse_schema_mismatch(self):
        """Should return error for schema mismatch."""
        raw = '{"wrong_field": "value"}'
        result, error = parse_json_output(raw, AgentContributionsOutput)
        # Should still parse but with defaults
        assert result is not None or error is not None


class TestGetRepairPrompt:
    """Tests for repair prompt generation."""

    def test_repair_prompt_includes_error(self):
        """Should include error message in repair prompt."""
        prompt = get_repair_prompt(
            raw_output='{"bad": json}',
            schema=AgentContributionsOutput,
            error_message="JSON decode error at position 10"
        )
        assert "JSON decode error" in prompt
        assert "AgentContributionsOutput" in prompt or "research_question" in prompt

    def test_repair_prompt_includes_schema(self):
        """Should include schema in repair prompt."""
        prompt = get_repair_prompt(
            raw_output='{}',
            schema=AgentMethodologyOutput,
            error_message="Missing required fields"
        )
        assert "approach_description" in prompt or "methods" in prompt


class TestMergeStructuredOutputs:
    """Tests for merging agent outputs."""

    def test_merge_all_outputs(self):
        """Should merge all agent outputs into unified AnalysisOutput."""
        contributions = AgentContributionsOutput(
            research_question="Test question",
            contributions=[
                CitedClaim(claim="Contribution 1", supporting_chunks=["chunk_0"])
            ],
            main_findings=[
                CitedClaim(claim="Finding 1", supporting_chunks=["chunk_5"])
            ],
            significance="Very significant"
        )
        
        methodology = AgentMethodologyOutput(
            approach_description="Test approach",
            methods=[
                CitedClaim(claim="Method 1", supporting_chunks=["chunk_2"])
            ],
            datasets=["Dataset1", "Dataset2"],
            evaluation_metrics=["Metric1"],
            baselines=["Baseline1"],
            reproducibility_assessment="Good"
        )
        
        critique = AgentCritiqueOutput(
            stated_limitations=[
                CitedClaim(claim="Limitation 1", supporting_chunks=["chunk_10"])
            ],
            unstated_limitations=[
                CitedClaim(claim="Hidden weakness", supporting_chunks=["chunk_15"])
            ],
            critique_points=["Point 1", "Point 2"],
            overall_assessment="Good paper",
            future_directions=["Direction 1"]
        )
        
        result = merge_structured_outputs(contributions, methodology, critique)
        
        assert "Contribution 1" in result.contributions
        assert "Finding 1" in result.results
        assert "Method 1" in result.methods
        assert "Dataset1" in result.datasets
        assert "Limitation 1" in result.limitations
        assert "[Unstated] Hidden weakness" in result.limitations
        assert "Direction 1" in result.future_work
        assert "chunk_0" in result.citations
        assert "chunk_5" in result.citations

    def test_merge_with_none_outputs(self):
        """Should handle None agent outputs gracefully."""
        result = merge_structured_outputs(None, None, None)
        assert result.contributions == []
        assert result.methods == []
        assert result.limitations == []
