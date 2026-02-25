"""
Main RAG pipeline orchestrator — the single entry point for all operations.

This is the central class that unifies ingestion, retrieval, generation,
and multi-agent analysis behind one clean interface. Resources (embedding
model, LLM client, vector store) are lazily initialized and cached.

Design Principles:
  - Single Responsibility: Each method does one thing
  - Lazy Initialization: Expensive resources loaded on first use
  - Dependency Injection: Settings injected via constructor
  - Separation of Concerns: Retrieval and generation are independent stages

NEW FEATURES:
  - Cross-Paper Comparison Mode: Index multiple papers and compare them
  - Semantic Cache: Avoid recomputing similar queries using embeddings
"""

import os
import uuid
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

from langchain_core.documents import Document

from researchmind.core.config import Settings, get_settings
from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import ResearchMindError
from researchmind.core.schemas import (
    IngestResult,
    GenerationResult,
    AnalysisResult,
    RetrievedDocument,
    ComparisonOutput,
    ComparisonResult,
    PaperInfo,
)
from researchmind.ingestion.chunking import process_pdf
from researchmind.retrieval.embedding import get_embedding_model
from researchmind.retrieval.vector_store import build_vector_store
from researchmind.retrieval.reranker import build_reranker
from researchmind.retrieval.semantic_cache import SemanticCache, get_semantic_cache
from researchmind.generation.llm_client import get_llm, generate_response
from researchmind.generation.prompts import get_prompt
from researchmind.tracing.metrics import get_metrics_tracker

logger = setup_logger("researchmind.pipeline")


class RAGPipeline:
    """
    Production-grade RAG pipeline with lazy initialization and resource caching.

    Lifecycle:
        1. Initialize with settings
        2. Call ingest() to load and index a PDF
        3. Call query() for interactive Q&A
        4. Call analyze() for multi-agent paper analysis (CrewAI)
    
    NEW FEATURES:
        - Multi-paper indexing with separate namespaces
        - Cross-paper comparison via compare()
        - Semantic caching for repeated queries
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.settings.apply_env_vars()

        # Pipeline state (all lazily initialized)
        self._documents: List[Document] = []
        self._vector_store = None
        self._retriever = None
        self._reranker = None
        self._embedding_model = None
        self._llm = None
        self._paper_name: str = ""
        self._document_id: str = ""
        self._is_indexed: bool = False
        
        # NEW FEATURE: Cross-Paper Comparison Mode
        # Store multiple papers with their metadata
        self._papers: Dict[str, PaperInfo] = {}
        self._paper_retrievers: Dict[str, Any] = {}  # paper_id -> reranker
        self._paper_documents: Dict[str, List[Document]] = {}  # paper_id -> docs
        
        # NEW FEATURE: Semantic Cache
        self._semantic_cache: Optional[SemanticCache] = None
        self._cache_enabled: bool = True

    # ── Lazy Properties ───────────────────────────────────────────────────────

    @property
    def embedding_model(self):
        """Lazy-loaded Cohere embedding model (singleton, API-based)."""
        if self._embedding_model is None:
            self._embedding_model = get_embedding_model(
                model_name=self.settings.embedding_model_name,
            )
        return self._embedding_model

    @property
    def llm(self):
        """Lazy-loaded Groq LLM client (singleton)."""
        if self._llm is None:
            self._llm = get_llm(
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        return self._llm

    @property
    def is_ready(self) -> bool:
        """Check if the pipeline has an indexed document ready for queries."""
        return self._is_indexed and self._reranker is not None
    
    @property
    def semantic_cache(self) -> SemanticCache:
        """Lazy-loaded semantic cache (singleton)."""
        if self._semantic_cache is None:
            self._semantic_cache = get_semantic_cache(
                embedding_model=self.embedding_model,
                threshold=0.92,
                max_entries=1000,
                ttl_seconds=3600,
            )
        return self._semantic_cache
    
    @property
    def indexed_papers(self) -> Dict[str, PaperInfo]:
        """Get all indexed papers."""
        return self._papers.copy()

    # ── Core Operations ───────────────────────────────────────────────────────

    def ingest(self, pdf_path: str, namespace: str = "default") -> IngestResult:
        """
        Load, chunk, embed, and index a PDF document.

        This builds the full retrieval infrastructure:
          PDF → chunks → Pinecone index + BM25 index → ensemble → reranker

        Args:
            pdf_path: Path to the PDF file.
            namespace: Pinecone namespace for session isolation (use session_id).

        Returns:
            IngestResult with indexing statistics.
        """
        logger.info(f"Starting ingestion: {pdf_path} (namespace={namespace})")
        self._paper_name = Path(pdf_path).stem
        self._document_id = str(uuid.uuid4())[:8]

        # Process PDF into chunks (text + tables + OCR)
        self._documents = process_pdf(
            pdf_path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            chunk_separators=self.settings.chunk_separators,
            image_dir=self.settings.image_dir,
        )

        # Count chunk types for reporting
        text_count = sum(1 for d in self._documents if d.metadata.get("chunk_type") == "text")
        table_count = sum(1 for d in self._documents if d.metadata.get("chunk_type") == "table")
        image_count = sum(1 for d in self._documents if d.metadata.get("chunk_type") == "image_ocr")
        pages = len(set(d.metadata.get("page", 0) for d in self._documents))

        # Build hybrid vector store (Pinecone + BM25)
        self._vector_store, self._retriever = build_vector_store(
            documents=self._documents,
            embedding_model=self.embedding_model,
            index_name=self.settings.pinecone_index_name,
            namespace=namespace,
            vector_top_k=self.settings.vector_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            vector_weight=self.settings.vector_weight,
            bm25_weight=self.settings.bm25_weight,
        )

        # Build reranker on top of the ensemble retriever
        self._reranker = build_reranker(
            base_retriever=self._retriever,
            model=self.settings.reranker_model,
        )

        self._is_indexed = True
        
        # NEW FEATURE: Cross-Paper Comparison Mode
        # Store paper info for multi-paper support
        paper_info = PaperInfo(
            paper_id=self._document_id,
            paper_name=self._paper_name,
            filename=Path(pdf_path).name,
            namespace=namespace,
            total_chunks=len(self._documents),
            indexed_at=datetime.utcnow().isoformat(),
        )
        self._papers[self._document_id] = paper_info
        self._paper_retrievers[self._document_id] = self._reranker
        self._paper_documents[self._document_id] = self._documents.copy()

        result = IngestResult(
            document_id=self._document_id,
            filename=Path(pdf_path).name,
            total_chunks=len(self._documents),
            text_chunks=text_count,
            table_chunks=table_count,
            image_chunks=image_count,
            pages_processed=pages,
        )

        logger.info(f"Ingestion complete: {result.total_chunks} chunks indexed (paper_id={self._document_id})")
        return result

    def retrieve(self, query: str) -> List[RetrievedDocument]:
        """
        Retrieve relevant documents using hybrid retrieval + reranking.

        Pipeline: query → FAISS + BM25 ensemble → Cohere reranker → results
        
        NEW FEATURE: Citation + Evidence Grounding
        - Returns chunk_id and section_title for each document
        - Enables citation tracking in agent outputs

        Args:
            query: Search query.

        Returns:
            List of RetrievedDocument objects with content and metadata.
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")

        # Track retrieval metrics
        metrics = get_metrics_tracker()
        start_time = time.time()
        
        docs = self._reranker.invoke(query)
        
        retrieval_latency_ms = (time.time() - start_time) * 1000
        metrics.record_operation(
            operation_type="retrieval",
            operation_name="hybrid_retrieve",
            latency_ms=retrieval_latency_ms,
            metadata={"query": query[:100], "num_results": len(docs)},
        )

        return [
            RetrievedDocument(
                content=doc.page_content,
                page=doc.metadata.get("page", 0),
                chunk_type=doc.metadata.get("chunk_type", "text"),
                # NEW FEATURE: Citation + Evidence Grounding
                chunk_id=doc.metadata.get("chunk_id", f"chunk_{i}"),
                section_title=doc.metadata.get("section_title", ""),
                metadata=doc.metadata,
            )
            for i, doc in enumerate(docs)
        ]

    def query(
        self,
        query: str,
        prompt_name: str = "paper_qa",
        prompt_version: str = "v1",
    ) -> GenerationResult:
        """
        End-to-end query: retrieve context → build prompt → generate response.

        This is the main interactive Q&A method. Each stage is independent:
          1. Retrieve relevant chunks (with reranking)
          2. Build prompt from template registry
          3. Generate response via Groq

        Args:
            query: User question about the paper.
            prompt_name: Prompt template name from the registry.
            prompt_version: Prompt template version.

        Returns:
            GenerationResult with response, source documents, and metadata.
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")

        metrics = get_metrics_tracker()

        # Stage 1: Retrieve (metrics tracked inside retrieve())
        retrieved = self.retrieve(query)
        # NEW FEATURE: Citation + Evidence Grounding
        # Include chunk_id in context formatting for citation tracking
        context = "\n\n".join(
            [
                f"[chunk_id: {d.chunk_id} | Page {d.page}, Type: {d.chunk_type}]\n{d.content}"
                for d in retrieved
            ]
        )

        # Stage 2: Get prompt template
        prompt_template = get_prompt(prompt_name, prompt_version)

        # Stage 3: Generate (with metrics)
        llm_start = time.time()
        response = generate_response(
            query=query,
            context=context,
            llm=self.llm,
            system_prompt=prompt_template.system_prompt,
        )
        llm_latency_ms = (time.time() - llm_start) * 1000
        
        # Estimate tokens (rough: ~4 chars per token)
        input_tokens = (len(query) + len(context) + len(prompt_template.system_prompt)) // 4
        output_tokens = len(response) // 4
        
        metrics.record_operation(
            operation_type="llm",
            operation_name="generate_response",
            latency_ms=llm_latency_ms,
            tokens_input=input_tokens,
            tokens_output=output_tokens,
            metadata={"model": self.settings.llm_model, "prompt": prompt_name},
        )

        return GenerationResult(
            query=query,
            response=response,
            context_documents=retrieved,
            prompt_version=f"{prompt_name}:{prompt_version}",
            model=self.settings.llm_model,
        )

    def analyze(self, parallel: bool = False) -> AnalysisResult:
        """
        Run multi-agent analysis using CrewAI (synchronous mode).

        Four agents (Research Analyst, Methodology Expert, Critical Reviewer,
        Synthesizer) collaborate to produce a comprehensive paper analysis.
        Uses a reflective loop: Phase 1 (parallel) → Phase 2 (critique) → Phase 3 (synthesis).

        Args:
            parallel: If True, uses parallel execution (but this method blocks).
                      For true async, use analyze_async() instead.

        Returns:
            AnalysisResult with structured analysis from each agent.
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")

        from researchmind.agents.crew import run_analysis

        return run_analysis(
            retriever=self._reranker,
            model=self.settings.llm_model,
            paper_name=self._paper_name,
        )

    async def analyze_async(
        self,
        parallel: bool = True,
        timeout: int = 120,
    ) -> AnalysisResult:
        """
        NEW FEATURE: Async + Parallel Agent Execution
        
        Run multi-agent analysis asynchronously with optional parallel execution.
        
        Architecture (when parallel=True):
            Phase 1: Analyst + Methodology agents run IN PARALLEL
            Phase 2: Critic reviews Phase 1 outputs
            Phase 3: Synthesizer produces final unified output
        
        Args:
            parallel: If True, run Analyst+Methodology in parallel (default).
            timeout: Timeout per agent in seconds.
        
        Returns:
            AnalysisResult with all agent outputs and latency metrics.
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")

        from researchmind.agents.crew import run_analysis_async

        return await run_analysis_async(
            retriever=self._reranker,
            model=self.settings.llm_model,
            paper_name=self._paper_name,
            parallel=parallel,
            timeout=timeout,
        )

    def analyze_sections(self):
        """
        Run section-based analysis using lightweight focused agents.

        Replaces the heavy CrewAI multi-agent approach with 3 focused LLM calls,
        each responsible for specific sections:
            Agent 1 — Summarizer:        Summary + Key Findings
            Agent 2 — Technical Analyst:  Methodology + Technical Details
            Agent 3 — Impact Assessor:    Broader Impact + Strengths + Limitations

        This approach:
            - Only 3 LLM calls (vs 10+ with CrewAI agents + tool calls)
            - Pre-retrieves context once, shared across agents
            - Adds delays between calls to avoid Groq rate limits
            - Focused prompts → fewer tokens per call

        Returns:
            SectionAnalysisResult with all six analysis sections.
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")

        from researchmind.agents.crew import run_section_analysis

        return run_section_analysis(
            retriever=self._reranker,
            model=self.settings.llm_model,
            paper_name=self._paper_name,
        )

    def reset(self) -> None:
        """Reset pipeline state for a new paper (keeps cached models and multi-paper store)."""
        self._documents = []
        self._vector_store = None
        self._retriever = None
        self._reranker = None
        self._paper_name = ""
        self._document_id = ""
        self._is_indexed = False
        logger.info("Pipeline reset. Upload a new paper to continue.")
    
    def reset_all(self) -> None:
        """Full reset including all papers and cache."""
        self.reset()
        self._papers.clear()
        self._paper_retrievers.clear()
        self._paper_documents.clear()
        if self._semantic_cache:
            self._semantic_cache.clear()
        logger.info("Full pipeline reset. All papers and cache cleared.")
    
    # ── NEW FEATURE: Semantic Cache Integration ───────────────────────────────
    
    def query_with_cache(
        self,
        query: str,
        prompt_name: str = "paper_qa",
        prompt_version: str = "v1",
        use_cache: bool = True,
    ) -> Tuple[GenerationResult, bool]:
        """
        Query with semantic caching support.
        
        Args:
            query: User question.
            prompt_name: Prompt template name.
            prompt_version: Prompt version.
            use_cache: Whether to check/use cache.
        
        Returns:
            Tuple of (GenerationResult, cache_hit: bool).
        """
        if not self.is_ready:
            raise ResearchMindError("Pipeline not ready. Call ingest() first.")
        
        paper_id = self._document_id
        
        # Check cache if enabled
        if use_cache and self._cache_enabled:
            query_embedding = self.embedding_model.embed_query(query)
            hit, cached_response = self.semantic_cache.get(
                query=query,
                paper_id=paper_id,
                query_embedding=query_embedding,
            )
            if hit and cached_response:
                logger.info(f"Cache hit for query: {query[:50]}...")
                # Reconstruct GenerationResult from cached data
                result = GenerationResult(
                    query=query,
                    response=cached_response.get("response", ""),
                    context_documents=[
                        RetrievedDocument(**doc) 
                        for doc in cached_response.get("context_documents", [])
                    ],
                    prompt_version=cached_response.get("prompt_version", ""),
                    model=cached_response.get("model", ""),
                )
                return result, True
        
        # Cache miss: generate response
        result = self.query(query, prompt_name, prompt_version)
        
        # Store in cache
        if use_cache and self._cache_enabled:
            cache_data = {
                "response": result.response,
                "context_documents": [doc.model_dump() for doc in result.context_documents],
                "prompt_version": result.prompt_version,
                "model": result.model,
            }
            self.semantic_cache.put(
                query=query,
                response=cache_data,
                paper_id=paper_id,
                query_embedding=query_embedding if 'query_embedding' in dir() else None,
            )
        
        return result, False
    
    def cache_stats(self) -> Dict[str, Any]:
        """Get semantic cache statistics."""
        return self.semantic_cache.stats()
    
    def enable_cache(self, enabled: bool = True) -> None:
        """Enable or disable semantic caching."""
        self._cache_enabled = enabled
        logger.info(f"Semantic cache {'enabled' if enabled else 'disabled'}")
    
    # ── NEW FEATURE: Cross-Paper Comparison Mode ──────────────────────────────
    
    def get_paper_info(self, paper_id: str) -> Optional[PaperInfo]:
        """Get info about an indexed paper."""
        return self._papers.get(paper_id)
    
    def list_papers(self) -> List[PaperInfo]:
        """List all indexed papers."""
        return list(self._papers.values())
    
    def retrieve_from_paper(
        self,
        query: str,
        paper_id: str,
    ) -> List[RetrievedDocument]:
        """
        Retrieve documents from a specific paper.
        
        Args:
            query: Search query.
            paper_id: ID of the paper to search.
        
        Returns:
            List of retrieved documents.
        """
        if paper_id not in self._paper_retrievers:
            raise ResearchMindError(f"Paper '{paper_id}' not found. Available: {list(self._papers.keys())}")
        
        reranker = self._paper_retrievers[paper_id]
        docs = reranker.invoke(query)
        
        return [
            RetrievedDocument(
                content=doc.page_content,
                page=doc.metadata.get("page", 0),
                chunk_type=doc.metadata.get("chunk_type", "text"),
                chunk_id=doc.metadata.get("chunk_id", f"chunk_{i}"),
                section_title=doc.metadata.get("section_title", ""),
                metadata=doc.metadata,
            )
            for i, doc in enumerate(docs)
        ]
    
    def compare_papers(
        self,
        paper_ids: List[str],
        query: str = "",
    ) -> ComparisonResult:
        """
        Compare multiple indexed papers.
        
        NEW FEATURE: Cross-Paper Comparison Mode
        
        Retrieves relevant context from each paper and generates
        a structured comparison highlighting similarities, differences,
        and unique contributions.
        
        Args:
            paper_ids: List of paper IDs to compare.
            query: Optional focus query for comparison.
        
        Returns:
            ComparisonResult with structured comparison output.
        """
        start_time = time.time()
        
        # Validate paper IDs
        missing = [pid for pid in paper_ids if pid not in self._papers]
        if missing:
            raise ResearchMindError(f"Papers not found: {missing}. Available: {list(self._papers.keys())}")
        
        if len(paper_ids) < 2:
            raise ResearchMindError("Need at least 2 papers to compare.")
        
        # Gather context from each paper
        paper_contexts = {}
        paper_names = []
        
        default_query = query or "main contributions, methodology, key findings, and limitations"
        
        for paper_id in paper_ids:
            paper_info = self._papers[paper_id]
            paper_names.append(paper_info.paper_name)
            
            # Retrieve from this paper
            docs = self.retrieve_from_paper(default_query, paper_id)
            context = "\n\n".join([
                f"[{paper_info.paper_name} | {d.chunk_id}]\n{d.content}"
                for d in docs[:5]  # Top 5 chunks per paper
            ])
            paper_contexts[paper_id] = {
                "name": paper_info.paper_name,
                "context": context,
            }
        
        # Build comparison prompt
        comparison_prompt = self._build_comparison_prompt(paper_contexts, query)
        
        # Generate comparison using LLM
        response = generate_response(
            query=comparison_prompt,
            context="",  # Context embedded in prompt
            llm=self.llm,
            system_prompt=self._get_comparison_system_prompt(),
        )
        
        # Parse response into ComparisonOutput
        comparison_output, parsing_errors = self._parse_comparison_output(response)
        
        latency_ms = (time.time() - start_time) * 1000
        
        result = ComparisonResult(
            paper_ids=paper_ids,
            paper_names=paper_names,
            query=query,
            comparison_output=comparison_output,
            raw_output=response,
            parsing_errors=parsing_errors,
            latency_ms=latency_ms,
        )
        
        logger.info(f"Comparison complete: {len(paper_ids)} papers, {latency_ms:.0f}ms")
        return result
    
    def _build_comparison_prompt(
        self,
        paper_contexts: Dict[str, Dict[str, str]],
        query: str,
    ) -> str:
        """Build the comparison prompt with paper contexts."""
        prompt_parts = ["Compare the following research papers:\n"]
        
        for i, (paper_id, info) in enumerate(paper_contexts.items(), 1):
            prompt_parts.append(f"\n--- PAPER {i}: {info['name']} ---\n")
            prompt_parts.append(info['context'])
        
        prompt_parts.append("\n\n--- COMPARISON TASK ---\n")
        if query:
            prompt_parts.append(f"Focus on: {query}\n\n")
        
        prompt_parts.append(
            "Provide a structured comparison in JSON format:\n"
            "{\n"
            '  "similarities": ["similarity 1", "similarity 2", ...],\n'
            '  "differences": ["difference 1", "difference 2", ...],\n'
            '  "novelty_summary": "What each paper uniquely contributes...",\n'
            '  "methodology_comparison": "How methods differ...",\n'
            '  "results_comparison": "How results/findings differ...",\n'
            '  "recommendation": "Which paper(s) to use for specific scenarios..."\n'
            "}"
        )
        
        return "".join(prompt_parts)
    
    def _get_comparison_system_prompt(self) -> str:
        """Get the system prompt for comparison generation."""
        return (
            "You are an expert research scientist comparing academic papers. "
            "Provide objective, balanced comparisons highlighting key similarities "
            "and differences. Be specific about methodological approaches, findings, "
            "and unique contributions. Output must be valid JSON."
        )
    
    def _parse_comparison_output(
        self,
        response: str,
    ) -> Tuple[Optional[ComparisonOutput], List[str]]:
        """Parse the comparison response into structured output."""
        from researchmind.generation.json_parser import extract_json_from_text
        
        errors = []
        try:
            json_str = extract_json_from_text(response)
            if json_str:
                import json
                data = json.loads(json_str)
                return ComparisonOutput(**data), errors
            else:
                errors.append("No JSON found in response")
                # Create partial output from raw text
                return ComparisonOutput(
                    novelty_summary=response[:500] if len(response) > 500 else response,
                ), errors
        except Exception as e:
            errors.append(f"Parse error: {e}")
            return ComparisonOutput(
                novelty_summary=response[:500] if len(response) > 500 else response,
            ), errors
