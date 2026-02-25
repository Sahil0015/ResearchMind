"""
Pydantic schemas for typed data flow between pipeline stages.

Every stage of the pipeline communicates via these structured models,
replacing raw strings and dicts with validated, typed objects.
This is what makes the pipeline introspectable and debuggable.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class ChunkType(str, Enum):
    """Type of content extracted from a PDF."""
    TEXT = "text"
    TABLE = "table"
    IMAGE_OCR = "image_ocr"


# NEW FEATURE: Citation + Evidence Grounding
class CitationReference(BaseModel):
    """Reference to a specific chunk in the source document."""
    chunk_id: str
    page_number: int = 0
    section_title: str = ""
    relevance_score: float = 0.0


# NEW FEATURE: Structured JSON Outputs
class CitedClaim(BaseModel):
    """A claim with supporting evidence from the document."""
    claim: str
    supporting_chunks: List[str] = Field(default_factory=list)  # List of chunk_ids


class DocumentChunk(BaseModel):
    """A single chunk extracted from a research paper."""
    content: str
    page: int = 0
    chunk_index: int = 0
    chunk_type: ChunkType = ChunkType.TEXT
    source: str = ""
    # NEW FEATURE: Citation + Evidence Grounding
    chunk_id: str = ""  # Unique identifier for citation grounding
    section_title: str = ""
    metadata: dict = Field(default_factory=dict)


class RetrievedDocument(BaseModel):
    """A document retrieved from the vector store after search + reranking."""
    content: str
    score: float = 0.0
    page: int = 0
    chunk_type: str = "text"
    # NEW FEATURE: Citation + Evidence Grounding
    chunk_id: str = ""
    section_title: str = ""
    metadata: dict = Field(default_factory=dict)


# NEW FEATURE: Structured JSON Outputs (Schema-Validated)
class AnalysisOutput(BaseModel):
    """
    Structured output from multi-agent paper analysis.
    
    Each field is a list of specific findings, enabling:
    - Programmatic access to individual insights
    - UI rendering as structured cards
    - Evaluation per category
    """
    contributions: List[str] = Field(default_factory=list, description="Key contributions and novel aspects")
    methods: List[str] = Field(default_factory=list, description="Methodologies and approaches used")
    datasets: List[str] = Field(default_factory=list, description="Datasets and benchmarks used")
    results: List[str] = Field(default_factory=list, description="Main findings with specific metrics")
    limitations: List[str] = Field(default_factory=list, description="Stated and unstated limitations")
    future_work: List[str] = Field(default_factory=list, description="Suggested future research directions")
    citations: List[str] = Field(default_factory=list, description="Supporting chunk_ids for each claim")


class AgentContributionsOutput(BaseModel):
    """Structured output from Research Analyst agent."""
    research_question: str = ""
    contributions: List[CitedClaim] = Field(default_factory=list)
    main_findings: List[CitedClaim] = Field(default_factory=list)
    significance: str = ""


class AgentMethodologyOutput(BaseModel):
    """Structured output from Methodology Expert agent."""
    approach_description: str = ""
    methods: List[CitedClaim] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    evaluation_metrics: List[str] = Field(default_factory=list)
    baselines: List[str] = Field(default_factory=list)
    reproducibility_assessment: str = ""


class AgentCritiqueOutput(BaseModel):
    """Structured output from Critical Reviewer agent."""
    stated_limitations: List[CitedClaim] = Field(default_factory=list)
    unstated_limitations: List[CitedClaim] = Field(default_factory=list)
    critique_points: List[str] = Field(default_factory=list)  # NEW FEATURE: Reflective Multi-Agent Loop
    overall_assessment: str = ""
    future_directions: List[str] = Field(default_factory=list)


# NEW FEATURE: Reflective Multi-Agent Loop
class SynthesizerOutput(BaseModel):
    """
    Final synthesized output from the Synthesizer agent.
    
    Combines insights from all previous agents after reflection on critique.
    Produces a coherent, unified analysis that addresses critique points.
    """
    executive_summary: str = ""
    key_contributions: List[CitedClaim] = Field(default_factory=list)
    methodology_assessment: str = ""
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    addressed_critiques: List[str] = Field(default_factory=list)  # How critiques were addressed
    final_verdict: str = ""
    confidence_score: float = 0.0  # 0.0 to 1.0
    recommendations: List[str] = Field(default_factory=list)


class GenerationResult(BaseModel):
    """Result from a single LLM generation call."""
    query: str
    response: str
    context_documents: List[RetrievedDocument] = Field(default_factory=list)
    prompt_version: str = "v1"
    model: str = ""
    tokens_used: Optional[int] = None


class AnalysisResult(BaseModel):
    """Structured result from multi-agent paper analysis."""
    paper_name: str = ""
    contributions: str = ""
    methodology: str = ""
    critical_review: str = ""
    raw_crew_output: str = ""
    # NEW FEATURE: Structured JSON Outputs
    structured_output: Optional[AnalysisOutput] = None
    contributions_structured: Optional[AgentContributionsOutput] = None
    methodology_structured: Optional[AgentMethodologyOutput] = None
    critique_structured: Optional[AgentCritiqueOutput] = None
    parsing_errors: List[str] = Field(default_factory=list)
    # NEW FEATURE: Reflective Multi-Agent Loop
    synthesizer_output: Optional[SynthesizerOutput] = None
    synthesis: str = ""  # Raw synthesizer output
    # NEW FEATURE: Async + Parallel Execution metrics
    execution_mode: str = "sequential"  # "sequential" or "parallel"
    analyst_latency_ms: float = 0.0
    methodology_latency_ms: float = 0.0
    critique_latency_ms: float = 0.0
    synthesis_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class IngestResult(BaseModel):
    """Result from document ingestion / indexing."""
    document_id: str
    filename: str
    total_chunks: int
    text_chunks: int = 0
    table_chunks: int = 0
    image_chunks: int = 0
    pages_processed: int = 0


class EvalMetrics(BaseModel):
    """Aggregated evaluation metrics for the RAG pipeline."""
    retrieval_hit_rate: float = 0.0
    retrieval_mrr: float = 0.0
    faithfulness_score: float = 0.0
    relevance_score: float = 0.0
    num_samples: int = 0
    # NEW FEATURE: Quantitative Benchmark Table
    answer_similarity: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    latency_avg_ms: float = 0.0
    latency_p95_ms: float = 0.0


# NEW FEATURE: Quantitative Benchmark Table
class BenchmarkResult(BaseModel):
    """Single benchmark test result."""
    query: str
    expected_answer: str = ""
    generated_answer: str = ""
    hit: bool = False
    mrr_score: float = 0.0
    faithfulness_score: float = 0.0
    answer_similarity: float = 0.0
    latency_ms: float = 0.0
    tokens_used: int = 0
    retrieved_chunks: int = 0


class BenchmarkReport(BaseModel):
    """
    Complete benchmark report with individual results and aggregates.
    
    Can be exported as JSON + Markdown table for documentation.
    """
    report_name: str = ""
    timestamp: str = ""
    model: str = ""
    num_samples: int = 0
    
    # Aggregate metrics
    metrics: Optional[EvalMetrics] = None
    
    # Individual results
    results: List[BenchmarkResult] = Field(default_factory=list)
    
    # Performance summary
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    
    # Cost estimate
    estimated_cost_usd: float = 0.0
    
    def to_markdown_table(self) -> str:
        """Generate a markdown table from benchmark results."""
        lines = [
            f"# Benchmark Report: {self.report_name}",
            f"",
            f"**Model:** {self.model}",
            f"**Timestamp:** {self.timestamp}",
            f"**Samples:** {self.num_samples}",
            f"",
            "## Aggregate Metrics",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ]
        
        if self.metrics:
            lines.extend([
                f"| Hit Rate | {self.metrics.retrieval_hit_rate:.3f} |",
                f"| MRR | {self.metrics.retrieval_mrr:.3f} |",
                f"| Faithfulness | {self.metrics.faithfulness_score:.3f} |",
                f"| Answer Similarity | {self.metrics.answer_similarity:.3f} |",
                f"| Avg Latency (ms) | {self.metrics.latency_avg_ms:.1f} |",
                f"| P95 Latency (ms) | {self.metrics.latency_p95_ms:.1f} |",
            ])
        
        lines.extend([
            f"| Total Tokens | {self.total_tokens} |",
            f"| Est. Cost (USD) | ${self.estimated_cost_usd:.4f} |",
            "",
            "## Individual Results",
            "",
            "| Query | Hit | MRR | Faithfulness | Latency (ms) |",
            "|-------|-----|-----|--------------|--------------|",
        ])
        
        for r in self.results[:20]:  # Limit to 20 rows
            query_short = r.query[:50] + "..." if len(r.query) > 50 else r.query
            lines.append(
                f"| {query_short} | {'✓' if r.hit else '✗'} | "
                f"{r.mrr_score:.2f} | {r.faithfulness_score:.2f} | {r.latency_ms:.0f} |"
            )
        
        if len(self.results) > 20:
            lines.append(f"| ... | | | | |")
            lines.append(f"| *(+{len(self.results) - 20} more)* | | | | |")
        
        return "\n".join(lines)


class QueryRequest(BaseModel):
    """API request schema for querying the paper."""
    query: str
    prompt_name: str = "paper_qa"
    prompt_version: str = "v1"


class UploadResponse(BaseModel):
    """API response schema after uploading and indexing a paper."""
    document_id: str
    filename: str
    total_chunks: int
    text_chunks: int
    table_chunks: int
    image_chunks: int
    pages_processed: int
    status: str = "indexed"


# ── NEW FEATURE: Cross-Paper Comparison Mode ──────────────────────────────────

class ComparisonOutput(BaseModel):
    """
    Structured output from cross-paper comparison analysis.
    
    Enables side-by-side comparison of multiple research papers,
    highlighting similarities, differences, and unique contributions.
    """
    similarities: List[str] = Field(
        default_factory=list,
        description="Methodological or conceptual similarities between papers"
    )
    differences: List[str] = Field(
        default_factory=list,
        description="Key differences in approach, scope, or findings"
    )
    novelty_summary: str = Field(
        default="",
        description="What each paper uniquely contributes to the field"
    )
    paper_summaries: Dict[str, str] = Field(
        default_factory=dict,
        description="Brief summary of each paper (paper_id -> summary)"
    )
    methodology_comparison: str = Field(
        default="",
        description="Comparison of methodologies across papers"
    )
    results_comparison: str = Field(
        default="",
        description="Comparison of results and findings"
    )
    recommendation: str = Field(
        default="",
        description="Which paper(s) to prefer for specific use cases"
    )


class ComparisonResult(BaseModel):
    """Full result from cross-paper comparison."""
    paper_ids: List[str] = Field(default_factory=list)
    paper_names: List[str] = Field(default_factory=list)
    query: str = ""
    comparison_output: Optional[ComparisonOutput] = None
    raw_output: str = ""
    parsing_errors: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class PaperInfo(BaseModel):
    """Information about an indexed paper."""
    paper_id: str
    paper_name: str
    filename: str
    namespace: str
    total_chunks: int
    indexed_at: str = ""  # ISO timestamp


# ── NEW FEATURE: Semantic Cache ───────────────────────────────────────────────

class CacheEntry(BaseModel):
    """A cached query-response pair with embedding."""
    query: str
    query_embedding: List[float] = Field(default_factory=list)
    response: Dict[str, Any] = Field(default_factory=dict)
    timestamp: float = 0.0
    hit_count: int = 0
    paper_id: str = ""  # Paper context for cache validity


# ── Section-Based Analysis ────────────────────────────────────────────────────

class SectionAnalysisResult(BaseModel):
    """
    Structured analysis with specific section headings.

    Replaces the old multi-agent AnalysisResult with focused sections:
      - Summary
      - Key Findings
      - Methodology
      - Technical Details
      - Broader Impact & Future Directions
      - Strengths
      - Limitations

    Each section is generated by a dedicated lightweight agent that uses
    pre-retrieved context and a focused prompt, reducing API calls and
    avoiding Groq rate limits.
    """
    paper_name: str = ""
    summary: str = ""
    key_findings: List[str] = Field(default_factory=list)
    methodology: str = ""
    technical_details: str = ""
    broader_impact_and_future_directions: str = ""
    strengths: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    agent_outputs: Dict[str, str] = Field(
        default_factory=dict,
        description="Raw output from each section agent for debugging",
    )

