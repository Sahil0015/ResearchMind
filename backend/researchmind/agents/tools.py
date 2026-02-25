"""
CrewAI tools for paper analysis.

Defines the PaperQueryTool — a custom CrewAI tool that wraps the hybrid
retrieval pipeline (FAISS + BM25 + Cohere reranker). CrewAI agents use
this tool to query the indexed paper during analysis.

NEW FEATURE: Citation + Evidence Grounding
- Each retrieved chunk includes a unique chunk_id for citation
- Agents must include chunk_ids when making claims
"""

from typing import Any, Type

from pydantic import BaseModel, Field
from crewai.tools import BaseTool

from researchmind.core.logging import setup_logger

logger = setup_logger("researchmind.agents.tools")


class PaperQueryInput(BaseModel):
    """Input schema for the PaperQueryTool."""

    query: str = Field(
        description="A specific question to search for in the research paper"
    )


class PaperQueryTool(BaseTool):
    """
    CrewAI tool for querying an indexed research paper.

    Wraps the hybrid retriever (FAISS + BM25 + Cohere reranker) and returns
    relevant document chunks with metadata (page number, content type, chunk_id).
    Agents use this tool to ground their analysis in the actual paper content.
    
    NEW FEATURE: Citation + Evidence Grounding
    - Returns chunk_id for each document to enable citation tracking
    - Agents must cite these chunk_ids in their structured JSON output
    """

    name: str = "Query Research Paper"
    description: str = (
        "Search the indexed research paper for relevant information. "
        "Use this tool to find specific details about methodology, results, "
        "contributions, limitations, or any other aspect of the paper. "
        "Input should be a focused, specific question. "
        "IMPORTANT: Each returned document has a chunk_id (e.g., 'chunk_0'). "
        "You MUST include these chunk_ids in your JSON output to cite your sources."
    )
    args_schema: Type[BaseModel] = PaperQueryInput
    retriever: Any = None  # Injected at runtime with the reranking retriever

    def _run(self, query: str) -> str:
        """Execute the retrieval query and format results with chunk_ids."""
        if self.retriever is None:
            return "Error: Retriever not initialized. Please upload and index a paper first."

        try:
            docs = self.retriever.invoke(query)
            if not docs:
                return "No relevant information found for this query."

            context_parts = []
            for i, doc in enumerate(docs):
                page = doc.metadata.get("page", "?")
                chunk_type = doc.metadata.get("chunk_type", "text")
                # NEW FEATURE: Citation + Evidence Grounding
                chunk_id = doc.metadata.get("chunk_id", f"chunk_{i}")
                section = doc.metadata.get("section_title", "")
                
                header = f"[chunk_id: {chunk_id} | Page: {page} | Type: {chunk_type}"
                if section:
                    header += f" | Section: {section}"
                header += "]"
                
                context_parts.append(
                    f"{header}\n"
                    f"{doc.page_content}"
                )

            result = "\n\n".join(context_parts)
            logger.info(f"Retrieved {len(docs)} documents for query: {query[:80]}...")
            return result

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return f"Retrieval error: {e}"
