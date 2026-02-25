"""
NEW FEATURE: Semantic Cache

Embedding-based caching to avoid recomputing similar queries.
Uses cosine similarity between query embeddings to determine cache hits.

Architecture:
    - cache_key = embedding(query)
    - Store: {query_embedding, response_json, metadata}
    - Reuse if cosine_similarity(new_query, cached_query) > threshold

Benefits:
    - Reduces LLM API calls for semantically similar questions
    - Lowers latency for repeated or paraphrased queries
    - Saves costs on embedding and generation
"""

import time
import json
import hashlib
import threading
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import numpy as np

from researchmind.core.logging import setup_logger
from researchmind.core.schemas import CacheEntry

logger = setup_logger("researchmind.retrieval.semantic_cache")


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec1 or not vec2:
        return 0.0
    a = np.array(vec1)
    b = np.array(vec2)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class SemanticCache:
    """
    Embedding-based semantic cache for query responses.
    
    Features:
        - Cosine similarity matching for semantic equivalence
        - Configurable similarity threshold
        - TTL-based expiration
        - Paper-specific caching (cache is scoped to paper context)
        - LRU eviction when cache is full
    
    Usage:
        cache = SemanticCache(embedding_model=model, threshold=0.92)
        
        # Check cache
        hit, response = cache.get(query, paper_id, query_embedding)
        if hit:
            return response
        
        # Miss: compute and store
        response = expensive_computation(query)
        cache.put(query, query_embedding, response, paper_id)
    """
    
    def __init__(
        self,
        embedding_model=None,
        threshold: float = 0.92,
        max_entries: int = 1000,
        ttl_seconds: int = 3600,  # 1 hour default
    ):
        """
        Initialize the semantic cache.
        
        Args:
            embedding_model: Langchain embedding model for query encoding.
            threshold: Cosine similarity threshold for cache hit (0.0-1.0).
            max_entries: Maximum number of cached entries.
            ttl_seconds: Time-to-live for cache entries in seconds.
        """
        self._embedding_model = embedding_model
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        
        # In-memory cache: paper_id -> List[CacheEntry]
        self._cache: Dict[str, List[CacheEntry]] = {}
        
        # SAFETY PATCH: thread-safe access from run_in_threadpool workers
        self._lock = threading.Lock()
        
        # Statistics
        self._hits = 0
        self._misses = 0
        
        logger.info(
            f"SemanticCache initialized: threshold={threshold}, "
            f"max_entries={max_entries}, ttl={ttl_seconds}s"
        )
    
    @property
    def embedding_model(self):
        """Get the embedding model (can be set later)."""
        return self._embedding_model
    
    @embedding_model.setter
    def embedding_model(self, model):
        """Set the embedding model."""
        self._embedding_model = model
    
    def _embed_query(self, query: str) -> List[float]:
        """Embed a query using the embedding model."""
        if self._embedding_model is None:
            logger.warning("No embedding model set, using hash-based key")
            # Fallback: use hash (no semantic matching)
            return []
        try:
            embedding = self._embedding_model.embed_query(query)
            return embedding
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            return []
    
    def _evict_expired(self, paper_id: str) -> None:
        """Remove expired entries for a paper."""
        if paper_id not in self._cache:
            return
        
        current_time = time.time()
        self._cache[paper_id] = [
            entry for entry in self._cache[paper_id]
            if (current_time - entry.timestamp) < self.ttl_seconds
        ]
    
    def _evict_lru(self, paper_id: str) -> None:
        """Remove least recently used entries if over capacity."""
        if paper_id not in self._cache:
            return
        
        entries = self._cache[paper_id]
        if len(entries) >= self.max_entries:
            # Sort by hit_count (LRU-like) and timestamp
            entries.sort(key=lambda e: (e.hit_count, e.timestamp))
            # Remove bottom 10%
            remove_count = max(1, len(entries) // 10)
            self._cache[paper_id] = entries[remove_count:]
            logger.debug(f"Evicted {remove_count} entries for paper {paper_id}")
    
    def get(
        self,
        query: str,
        paper_id: str = "default",
        query_embedding: Optional[List[float]] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Check if a semantically similar query exists in cache.
        
        Args:
            query: The query string.
            paper_id: Paper context for cache lookup.
            query_embedding: Pre-computed query embedding (optional).
        
        Returns:
            Tuple of (is_hit, cached_response or None).
        """
        # SAFETY PATCH: lock protects concurrent cache access from threadpool workers
        with self._lock:
            # Evict expired entries first
            self._evict_expired(paper_id)
            
            if paper_id not in self._cache or not self._cache[paper_id]:
                self._misses += 1
                return False, None
            
            # Get or compute embedding
            if query_embedding is None:
                query_embedding = self._embed_query(query)
            
            if not query_embedding:
                # No embedding available, use exact match fallback
                for entry in self._cache[paper_id]:
                    if entry.query.lower().strip() == query.lower().strip():
                        entry.hit_count += 1
                        self._hits += 1
                        logger.debug(f"Exact cache hit for query: {query[:50]}...")
                        return True, entry.response
                self._misses += 1
                return False, None
            
            # Semantic similarity search
            best_match: Optional[CacheEntry] = None
            best_similarity = 0.0
            
            for entry in self._cache[paper_id]:
                if not entry.query_embedding:
                    continue
                
                similarity = cosine_similarity(query_embedding, entry.query_embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = entry
            
            if best_match and best_similarity >= self.threshold:
                best_match.hit_count += 1
                self._hits += 1
                logger.info(
                    f"Semantic cache hit (sim={best_similarity:.3f}): "
                    f"'{query[:30]}...' matched '{best_match.query[:30]}...'"
                )
                return True, best_match.response
            
            self._misses += 1
            if best_match:
                logger.debug(
                    f"Cache miss (best_sim={best_similarity:.3f} < threshold={self.threshold})"
                )
            return False, None
    
    def put(
        self,
        query: str,
        response: Dict[str, Any],
        paper_id: str = "default",
        query_embedding: Optional[List[float]] = None,
    ) -> None:
        """
        Store a query-response pair in the cache.
        
        Args:
            query: The query string.
            response: The response to cache (dict).
            paper_id: Paper context for cache storage.
            query_embedding: Pre-computed query embedding (optional).
        """
        # SAFETY PATCH: lock protects concurrent cache access from threadpool workers
        with self._lock:
            # Initialize paper cache if needed
            if paper_id not in self._cache:
                self._cache[paper_id] = []
            
            # Evict if necessary
            self._evict_lru(paper_id)
            
            # Get or compute embedding
            if query_embedding is None:
                query_embedding = self._embed_query(query)
            
            entry = CacheEntry(
                query=query,
                query_embedding=query_embedding,
                response=response,
                timestamp=time.time(),
                hit_count=0,
                paper_id=paper_id,
            )
            
            self._cache[paper_id].append(entry)
            logger.debug(f"Cached response for query: {query[:50]}...")
    
    def invalidate(self, paper_id: str) -> int:
        """
        Invalidate all cache entries for a specific paper.
        
        Args:
            paper_id: Paper to invalidate cache for.
        
        Returns:
            Number of entries invalidated.
        """
        # SAFETY PATCH: lock protects concurrent cache access
        with self._lock:
            if paper_id in self._cache:
                count = len(self._cache[paper_id])
                del self._cache[paper_id]
                logger.info(f"Invalidated {count} cache entries for paper {paper_id}")
                return count
            return 0
    
    def clear(self) -> int:
        """Clear all cache entries."""
        # SAFETY PATCH: lock protects concurrent cache access
        with self._lock:
            total = sum(len(entries) for entries in self._cache.values())
            self._cache.clear()
            logger.info(f"Cleared entire cache ({total} entries)")
            return total
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        # SAFETY PATCH: lock protects concurrent cache access
        with self._lock:
            total_entries = sum(len(entries) for entries in self._cache.values())
            hit_rate = self._hits / (self._hits + self._misses) if (self._hits + self._misses) > 0 else 0.0
            
            return {
                "total_entries": total_entries,
                "papers_cached": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "threshold": self.threshold,
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
        }


# Global cache instance (singleton pattern)
_global_cache: Optional[SemanticCache] = None


def get_semantic_cache(
    embedding_model=None,
    threshold: float = 0.92,
    max_entries: int = 1000,
    ttl_seconds: int = 3600,
) -> SemanticCache:
    """
    Get or create the global semantic cache instance.
    
    Args:
        embedding_model: Embedding model to use.
        threshold: Similarity threshold for cache hits.
        max_entries: Maximum cache size.
        ttl_seconds: Time-to-live for entries.
    
    Returns:
        SemanticCache instance.
    """
    global _global_cache
    
    if _global_cache is None:
        _global_cache = SemanticCache(
            embedding_model=embedding_model,
            threshold=threshold,
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
        )
    elif embedding_model is not None and _global_cache.embedding_model is None:
        _global_cache.embedding_model = embedding_model
    
    return _global_cache
