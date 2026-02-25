"""
RAG evaluation framework with retrieval and generation metrics.

Provides two categories of evaluation:
  1. Retrieval Metrics — Hit Rate, MRR (Mean Reciprocal Rank)
  2. Generation Metrics — Faithfulness via LLM-as-judge (uses Groq)

NEW FEATURE: Quantitative Benchmark Table
  - Extended metrics: answer_similarity, context_precision, latency
  - Export to JSON + Markdown table
  - Production-ready benchmark reporting

Usage:
    evaluator = RAGEvaluator(llm=groq_llm)
    report = evaluator.run_benchmark(eval_dataset, retriever=reranker)
    print(report.to_markdown_table())
"""

import json
import time
import statistics
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple

from researchmind.core.logging import setup_logger
from researchmind.core.exceptions import EvaluationError
from researchmind.core.schemas import EvalMetrics, BenchmarkResult, BenchmarkReport

logger = setup_logger("researchmind.evaluation.evaluator")


class RAGEvaluator:
    """
    Evaluation harness for measuring RAG pipeline quality.

    Supports:
        - Retrieval metrics: Hit Rate (does the answer appear?), MRR (how high?)
        - Faithfulness: LLM-as-judge scoring (is the answer grounded in context?)
    """

    def __init__(self, llm=None):
        """
        Args:
            llm: ChatGroq or compatible LLM for LLM-as-judge evaluation.
                 If None, only retrieval metrics are available.
        """
        self.llm = llm

    def evaluate_retrieval(
        self,
        queries: List[str],
        retrieved_docs: List[List[str]],
        relevant_docs: List[List[str]],
    ) -> Dict[str, float]:
        """
        Evaluate retrieval quality using Hit Rate and Mean Reciprocal Rank.

        Args:
            queries: List of query strings.
            retrieved_docs: For each query, list of retrieved document contents.
            relevant_docs: For each query, list of ground-truth relevant contents.

        Returns:
            Dict with 'hit_rate' and 'mrr' scores.
        """
        if len(queries) != len(retrieved_docs) or len(queries) != len(relevant_docs):
            raise EvaluationError(
                "Mismatched lengths: queries, retrieved_docs, and relevant_docs must match"
            )

        hits = 0
        reciprocal_ranks = []

        for retrieved, relevant in zip(retrieved_docs, relevant_docs):
            hit = False
            rr = 0.0
            for rank, doc in enumerate(retrieved, 1):
                # Check if any ground-truth document overlaps with this retrieved doc
                if any(rel in doc or doc in rel for rel in relevant):
                    if not hit:
                        hit = True
                        rr = 1.0 / rank
                    break

            hits += int(hit)
            reciprocal_ranks.append(rr)

        n = len(queries)
        result = {
            "hit_rate": hits / n if n > 0 else 0.0,
            "mrr": sum(reciprocal_ranks) / n if n > 0 else 0.0,
        }
        logger.info(f"Retrieval eval: hit_rate={result['hit_rate']:.3f}, mrr={result['mrr']:.3f}")
        return result

    def evaluate_faithfulness(
        self,
        query: str,
        context: str,
        answer: str,
    ) -> Dict[str, float]:
        """
        Evaluate whether a generated answer is faithful to the provided context.

        Uses LLM-as-judge: a separate LLM call evaluates whether the answer
        only contains claims supported by the context.

        Args:
            query: Original question.
            context: Retrieved context.
            answer: Generated answer to evaluate.

        Returns:
            Dict with 'faithfulness_score' (0-1) and 'reasoning'.
        """
        if self.llm is None:
            raise EvaluationError("LLM required for faithfulness evaluation. Pass llm= to constructor.")

        eval_prompt = (
            "You are an evaluation judge. Assess whether the following answer is "
            "faithful to the context — every claim must be supported by the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer: {answer}\n\n"
            "Rate faithfulness from 0.0 to 1.0 (1.0 = fully faithful).\n"
            'Respond ONLY with JSON: {"score": <float>, "reasoning": "<brief>"}'
        )

        try:
            from langchain_core.messages import HumanMessage

            response = self.llm.invoke([HumanMessage(content=eval_prompt)])
            result = json.loads(response.content)
            return {
                "faithfulness_score": float(result.get("score", 0.0)),
                "reasoning": result.get("reasoning", ""),
            }
        except json.JSONDecodeError:
            logger.warning("Faithfulness eval returned non-JSON response")
            return {"faithfulness_score": 0.0, "reasoning": "Failed to parse LLM response"}
        except Exception as e:
            logger.warning(f"Faithfulness evaluation failed: {e}")
            return {"faithfulness_score": 0.0, "reasoning": f"Evaluation error: {e}"}

    def run_eval_suite(
        self,
        eval_dataset: List[Dict],
        retriever=None,
    ) -> EvalMetrics:
        """
        Run a full evaluation suite on a dataset of golden QA pairs.

        Expected dataset format:
            [
                {
                    "query": "What is the main contribution?",
                    "expected_answer": "The paper proposes...",
                    "relevant_context": "We introduce a novel..."
                },
                ...
            ]

        Args:
            eval_dataset: List of evaluation samples.
            retriever: The retriever pipeline to evaluate.

        Returns:
            EvalMetrics with aggregated scores.
        """
        logger.info(f"Running evaluation suite on {len(eval_dataset)} samples")

        queries = []
        retrieved = []
        relevant = []
        faithfulness_scores = []

        for sample in eval_dataset:
            query = sample["query"]
            queries.append(query)

            # Retrieve documents
            if retriever:
                docs = retriever.invoke(query)
                retrieved.append([d.page_content for d in docs])
            else:
                retrieved.append([])

            relevant.append([sample.get("relevant_context", "")])

            # Faithfulness evaluation
            if self.llm and "expected_answer" in sample and retriever:
                context = "\n".join([d.page_content for d in docs])
                faith = self.evaluate_faithfulness(query, context, sample["expected_answer"])
                faithfulness_scores.append(faith["faithfulness_score"])

        # Aggregate metrics
        retrieval_metrics = self.evaluate_retrieval(queries, retrieved, relevant)

        avg_faith = (
            sum(faithfulness_scores) / len(faithfulness_scores)
            if faithfulness_scores
            else 0.0
        )

        metrics = EvalMetrics(
            retrieval_hit_rate=retrieval_metrics["hit_rate"],
            retrieval_mrr=retrieval_metrics["mrr"],
            faithfulness_score=avg_faith,
            num_samples=len(eval_dataset),
        )

        logger.info(f"Evaluation complete: {metrics}")
        return metrics
    
    # ── NEW FEATURE: Quantitative Benchmark Table ─────────────────────────────

    def evaluate_answer_similarity(
        self,
        generated: str,
        expected: str,
    ) -> float:
        """
        Compute semantic similarity between generated and expected answers.
        
        Uses simple word overlap (Jaccard similarity) when no embedding model.
        Can be extended with embedding-based similarity.
        """
        if not generated or not expected:
            return 0.0
        
        # Tokenize (simple word-based)
        gen_words = set(generated.lower().split())
        exp_words = set(expected.lower().split())
        
        if not gen_words or not exp_words:
            return 0.0
        
        # Jaccard similarity
        intersection = len(gen_words & exp_words)
        union = len(gen_words | exp_words)
        
        return intersection / union if union > 0 else 0.0

    def run_benchmark(
        self,
        eval_dataset: List[Dict],
        retriever=None,
        generator=None,
        report_name: str = "benchmark",
        model: str = "unknown",
        save_path: Optional[str] = None,
    ) -> BenchmarkReport:
        """
        Run a comprehensive benchmark and generate a detailed report.
        
        NEW FEATURE: Quantitative Benchmark Table
        
        Args:
            eval_dataset: List of evaluation samples with query, expected_answer, relevant_context
            retriever: Retriever pipeline to evaluate
            generator: Optional generation function (query, context) -> answer
            report_name: Name for the report
            model: Model identifier
            save_path: Optional path to save JSON + Markdown reports
        
        Returns:
            BenchmarkReport with detailed metrics and individual results
        """
        logger.info(f"Running benchmark '{report_name}' on {len(eval_dataset)} samples")
        
        results: List[BenchmarkResult] = []
        latencies: List[float] = []
        total_tokens = 0
        
        for sample in eval_dataset:
            query = sample["query"]
            expected_answer = sample.get("expected_answer", "")
            relevant_context = sample.get("relevant_context", "")
            
            start_time = time.time()
            
            # Retrieve documents
            retrieved_docs = []
            if retriever:
                docs = retriever.invoke(query)
                retrieved_docs = [d.page_content for d in docs]
            
            # Generate answer if generator provided
            generated_answer = ""
            tokens_used = 0
            if generator and retrieved_docs:
                context = "\n".join(retrieved_docs[:5])
                generated_answer = generator(query, context)
                # Estimate tokens (rough: 4 chars per token)
                tokens_used = (len(query) + len(context) + len(generated_answer)) // 4
                total_tokens += tokens_used
            
            latency_ms = (time.time() - start_time) * 1000
            latencies.append(latency_ms)
            
            # Calculate metrics for this sample
            hit = any(
                rel in doc or doc in rel
                for doc in retrieved_docs
                for rel in [relevant_context] if rel
            )
            
            # MRR for this sample
            mrr_score = 0.0
            for rank, doc in enumerate(retrieved_docs, 1):
                if relevant_context and (relevant_context in doc or doc in relevant_context):
                    mrr_score = 1.0 / rank
                    break
            
            # Faithfulness
            faithfulness = 0.0
            if self.llm and generated_answer and retrieved_docs:
                context = "\n".join(retrieved_docs[:3])
                faith_result = self.evaluate_faithfulness(query, context, generated_answer)
                faithfulness = faith_result["faithfulness_score"]
            
            # Answer similarity
            answer_sim = self.evaluate_answer_similarity(generated_answer, expected_answer)
            
            result = BenchmarkResult(
                query=query,
                expected_answer=expected_answer,
                generated_answer=generated_answer,
                hit=hit,
                mrr_score=mrr_score,
                faithfulness_score=faithfulness,
                answer_similarity=answer_sim,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                retrieved_chunks=len(retrieved_docs),
            )
            results.append(result)
        
        # Aggregate metrics
        n = len(results)
        hit_rate = sum(1 for r in results if r.hit) / n if n > 0 else 0.0
        mrr = sum(r.mrr_score for r in results) / n if n > 0 else 0.0
        avg_faithfulness = sum(r.faithfulness_score for r in results) / n if n > 0 else 0.0
        avg_similarity = sum(r.answer_similarity for r in results) / n if n > 0 else 0.0
        
        avg_latency = statistics.mean(latencies) if latencies else 0.0
        p95_latency = (
            sorted(latencies)[int(len(latencies) * 0.95)]
            if len(latencies) >= 20
            else max(latencies) if latencies else 0.0
        )
        
        metrics = EvalMetrics(
            retrieval_hit_rate=hit_rate,
            retrieval_mrr=mrr,
            faithfulness_score=avg_faithfulness,
            answer_similarity=avg_similarity,
            num_samples=n,
            latency_avg_ms=avg_latency,
            latency_p95_ms=p95_latency,
        )
        
        # Estimate cost (rough: $0.50 per 1M tokens)
        estimated_cost = (total_tokens / 1_000_000) * 0.50
        
        report = BenchmarkReport(
            report_name=report_name,
            timestamp=datetime.utcnow().isoformat(),
            model=model,
            num_samples=n,
            metrics=metrics,
            results=results,
            total_tokens=total_tokens,
            total_latency_ms=sum(latencies),
            avg_latency_ms=avg_latency,
            estimated_cost_usd=estimated_cost,
        )
        
        # Save reports if path provided
        if save_path:
            self._save_benchmark_report(report, save_path)
        
        logger.info(
            f"Benchmark complete: hit_rate={hit_rate:.3f}, mrr={mrr:.3f}, "
            f"faithfulness={avg_faithfulness:.3f}, latency_avg={avg_latency:.0f}ms"
        )
        
        return report
    
    def _save_benchmark_report(
        self,
        report: BenchmarkReport,
        base_path: str,
    ) -> Tuple[str, str]:
        """
        Save benchmark report as JSON and Markdown files.
        
        Args:
            report: The benchmark report
            base_path: Base path for files (without extension)
        
        Returns:
            Tuple of (json_path, markdown_path)
        """
        base = Path(base_path)
        base.parent.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        json_path = str(base.with_suffix(".json"))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report.model_dump(), f, indent=2)
        logger.info(f"Saved benchmark JSON: {json_path}")
        
        # Save Markdown
        md_path = str(base.with_suffix(".md"))
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(report.to_markdown_table())
        logger.info(f"Saved benchmark Markdown: {md_path}")
        
        return json_path, md_path
