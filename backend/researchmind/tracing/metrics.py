"""
NEW FEATURE: Cost + Latency Tracking

Production metrics tracking for observability and resume credibility.
Tracks per-agent and per-operation metrics including:
  - tokens_used (input + output)
  - latency_ms
  - retrieval_time_ms
  - api_calls

Provides aggregate statistics for /metrics endpoint.
"""

import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from researchmind.core.logging import setup_logger

logger = setup_logger("researchmind.tracing.metrics")


@dataclass
class OperationMetric:
    """Single operation metric record."""
    operation_type: str  # "retrieval", "generation", "agent", "embedding"
    operation_name: str  # e.g., "analyst", "methodologist", "query"
    latency_ms: float = 0.0
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_total: int = 0
    retrieval_time_ms: float = 0.0
    timestamp: str = ""
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.utcnow().isoformat()
        if self.tokens_total == 0:
            self.tokens_total = self.tokens_input + self.tokens_output


@dataclass  
class AgentMetrics:
    """Aggregated metrics for a single agent."""
    agent_name: str
    total_calls: int = 0
    total_tokens_input: int = 0
    total_tokens_output: int = 0
    total_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    min_latency_ms: float = float('inf')
    max_latency_ms: float = 0.0
    success_count: int = 0
    error_count: int = 0
    
    def update(self, metric: OperationMetric):
        """Update aggregates with a new metric."""
        self.total_calls += 1
        self.total_tokens_input += metric.tokens_input
        self.total_tokens_output += metric.tokens_output
        self.total_latency_ms += metric.latency_ms
        self.min_latency_ms = min(self.min_latency_ms, metric.latency_ms)
        self.max_latency_ms = max(self.max_latency_ms, metric.latency_ms)
        
        if metric.success:
            self.success_count += 1
        else:
            self.error_count += 1
        
        if self.total_calls > 0:
            self.avg_latency_ms = self.total_latency_ms / self.total_calls


class MetricsTracker:
    """
    Thread-safe metrics tracker for production observability.
    
    Features:
        - Per-agent token and latency tracking
        - Per-operation metrics (retrieval, generation, embedding)
        - Aggregate statistics for dashboards
        - Cost estimation based on token usage
        
    Usage:
        tracker = get_metrics_tracker()
        
        # Record an operation
        tracker.record_operation(
            operation_type="agent",
            operation_name="analyst",
            latency_ms=1234.5,
            tokens_input=500,
            tokens_output=200,
        )
        
        # Get summary
        summary = tracker.get_summary()
    """
    
    # Approximate costs per 1M tokens (adjust based on actual pricing)
    COST_PER_MILLION_TOKENS = {
        "groq/llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
        "groq/llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "cohere/embed-english-v3.0": {"input": 0.10, "output": 0.0},
        "cohere/rerank-english-v3.0": {"input": 0.0, "output": 0.0},  # Per query pricing
        "default": {"input": 0.50, "output": 0.50},
    }
    
    def __init__(self):
        self._lock = threading.Lock()
        self._operations: List[OperationMetric] = []
        self._agent_metrics: Dict[str, AgentMetrics] = {}
        self._start_time = datetime.utcnow()
        
        # Aggregate counters
        self._total_tokens_input = 0
        self._total_tokens_output = 0
        self._total_api_calls = 0
        self._total_latency_ms = 0.0
        self._total_retrieval_time_ms = 0.0
        self._errors = 0
        
        # Per-type aggregates
        self._type_metrics: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"calls": 0, "latency_ms": 0.0, "tokens": 0}
        )
        
        logger.info("MetricsTracker initialized")
    
    def record_operation(
        self,
        operation_type: str,
        operation_name: str,
        latency_ms: float = 0.0,
        tokens_input: int = 0,
        tokens_output: int = 0,
        retrieval_time_ms: float = 0.0,
        success: bool = True,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record a single operation metric.
        
        Args:
            operation_type: Category ("agent", "retrieval", "generation", "embedding")
            operation_name: Specific operation (e.g., "analyst", "reranker")
            latency_ms: Operation latency in milliseconds
            tokens_input: Input tokens used
            tokens_output: Output tokens generated
            retrieval_time_ms: Time spent on retrieval (subset of latency)
            success: Whether operation succeeded
            error: Error message if failed
            metadata: Additional context
        """
        metric = OperationMetric(
            operation_type=operation_type,
            operation_name=operation_name,
            latency_ms=latency_ms,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            retrieval_time_ms=retrieval_time_ms,
            success=success,
            error=error,
            metadata=metadata or {},
        )
        
        with self._lock:
            self._operations.append(metric)
            
            # Update totals
            self._total_tokens_input += tokens_input
            self._total_tokens_output += tokens_output
            self._total_api_calls += 1
            self._total_latency_ms += latency_ms
            self._total_retrieval_time_ms += retrieval_time_ms
            
            if not success:
                self._errors += 1
            
            # Update per-type metrics
            self._type_metrics[operation_type]["calls"] += 1
            self._type_metrics[operation_type]["latency_ms"] += latency_ms
            self._type_metrics[operation_type]["tokens"] += tokens_input + tokens_output
            
            # Update agent metrics if applicable
            if operation_type == "agent":
                if operation_name not in self._agent_metrics:
                    self._agent_metrics[operation_name] = AgentMetrics(agent_name=operation_name)
                self._agent_metrics[operation_name].update(metric)
        
        logger.debug(
            f"Recorded {operation_type}/{operation_name}: "
            f"latency={latency_ms:.0f}ms, tokens={tokens_input+tokens_output}"
        )
    
    def estimate_cost(self, model: str = "default") -> Dict[str, float]:
        """
        Estimate API costs based on token usage.
        
        Args:
            model: Model identifier for pricing lookup
        
        Returns:
            Dict with input_cost, output_cost, total_cost (in USD)
        """
        pricing = self.COST_PER_MILLION_TOKENS.get(
            model, self.COST_PER_MILLION_TOKENS["default"]
        )
        
        with self._lock:
            input_cost = (self._total_tokens_input / 1_000_000) * pricing["input"]
            output_cost = (self._total_tokens_output / 1_000_000) * pricing["output"]
        
        return {
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(input_cost + output_cost, 6),
            "model": model,
        }
    
    def get_agent_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get per-agent metrics."""
        with self._lock:
            return {
                name: {
                    "total_calls": m.total_calls,
                    "total_tokens_input": m.total_tokens_input,
                    "total_tokens_output": m.total_tokens_output,
                    "total_latency_ms": m.total_latency_ms,
                    "avg_latency_ms": m.avg_latency_ms,
                    "min_latency_ms": m.min_latency_ms if m.min_latency_ms != float('inf') else 0,
                    "max_latency_ms": m.max_latency_ms,
                    "success_rate": m.success_count / m.total_calls if m.total_calls > 0 else 0,
                }
                for name, m in self._agent_metrics.items()
            }
    
    def get_summary(self, model: str = "default") -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dict with all aggregate metrics suitable for /metrics endpoint
        """
        with self._lock:
            uptime_seconds = (datetime.utcnow() - self._start_time).total_seconds()
            
            summary = {
                "uptime_seconds": uptime_seconds,
                "total_api_calls": self._total_api_calls,
                "total_tokens": {
                    "input": self._total_tokens_input,
                    "output": self._total_tokens_output,
                    "total": self._total_tokens_input + self._total_tokens_output,
                },
                "latency": {
                    "total_ms": self._total_latency_ms,
                    "avg_ms": self._total_latency_ms / self._total_api_calls if self._total_api_calls > 0 else 0,
                    "retrieval_total_ms": self._total_retrieval_time_ms,
                },
                "errors": {
                    "count": self._errors,
                    "rate": self._errors / self._total_api_calls if self._total_api_calls > 0 else 0,
                },
                "by_type": dict(self._type_metrics),
                "by_agent": self.get_agent_metrics(),
                "cost_estimate": self.estimate_cost(model),
                "operations_recorded": len(self._operations),
            }
        
        return summary
    
    def get_recent_operations(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get the most recent operations."""
        with self._lock:
            recent = self._operations[-limit:]
            return [
                {
                    "type": op.operation_type,
                    "name": op.operation_name,
                    "latency_ms": op.latency_ms,
                    "tokens_input": op.tokens_input,
                    "tokens_output": op.tokens_output,
                    "timestamp": op.timestamp,
                    "success": op.success,
                }
                for op in reversed(recent)
            ]
    
    def reset(self) -> None:
        """Reset all metrics (for testing or new session)."""
        with self._lock:
            self._operations.clear()
            self._agent_metrics.clear()
            self._total_tokens_input = 0
            self._total_tokens_output = 0
            self._total_api_calls = 0
            self._total_latency_ms = 0.0
            self._total_retrieval_time_ms = 0.0
            self._errors = 0
            self._type_metrics.clear()
            self._start_time = datetime.utcnow()
        
        logger.info("MetricsTracker reset")


# Global singleton instance
_global_tracker: Optional[MetricsTracker] = None


def get_metrics_tracker() -> MetricsTracker:
    """Get or create the global metrics tracker."""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = MetricsTracker()
    return _global_tracker


class MetricsContext:
    """
    Context manager for timing operations.
    
    Usage:
        with MetricsContext("agent", "analyst") as ctx:
            result = do_expensive_operation()
            ctx.tokens_input = 500
            ctx.tokens_output = 200
    """
    
    def __init__(
        self,
        operation_type: str,
        operation_name: str,
        tracker: Optional[MetricsTracker] = None,
    ):
        self.operation_type = operation_type
        self.operation_name = operation_name
        self.tracker = tracker or get_metrics_tracker()
        
        self.tokens_input = 0
        self.tokens_output = 0
        self.retrieval_time_ms = 0.0
        self.success = True
        self.error: Optional[str] = None
        self.metadata: Dict[str, Any] = {}
        
        self._start_time: Optional[float] = None
    
    def __enter__(self) -> "MetricsContext":
        self._start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        latency_ms = (time.time() - self._start_time) * 1000
        
        if exc_type is not None:
            self.success = False
            self.error = str(exc_val)
        
        self.tracker.record_operation(
            operation_type=self.operation_type,
            operation_name=self.operation_name,
            latency_ms=latency_ms,
            tokens_input=self.tokens_input,
            tokens_output=self.tokens_output,
            retrieval_time_ms=self.retrieval_time_ms,
            success=self.success,
            error=self.error,
            metadata=self.metadata,
        )
