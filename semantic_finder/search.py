"""Search strategies and query processing for semantic search."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Callable
import numpy as np


@dataclass
class SearchResult:
    """Represents a single search result."""
    document_id: str
    content: str
    score: float
    metadata: dict
    collection: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "collection": self.collection
        }


@dataclass
class SearchQuery:
    """Encapsulates a search query with all parameters."""
    text: str
    top_k: int = 10
    threshold: float = 0.0
    collections: Optional[List[str]] = None
    filters: Optional[dict] = None
    
    def validate(self) -> None:
        """Validate query parameters."""
        if not self.text or not self.text.strip():
            raise ValueError("Query text cannot be empty")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")


class SearchStrategy(ABC):
    """Abstract base class for search strategies."""
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, candidates: List[tuple]) -> List[SearchResult]:
        """Execute search with given strategy."""
        pass


class CosineSimilaritySearch(SearchStrategy):
    """Standard cosine similarity search."""
    
    def __init__(self, top_k: int = 10, threshold: float = 0.0):
        self.top_k = top_k
        self.threshold = threshold
    
    def search(self, query_embedding: np.ndarray, candidates: List[tuple]) -> List[SearchResult]:
        """Search using cosine similarity.
        
        Args:
            query_embedding: The query vector
            candidates: List of (doc_id, content, embedding, metadata, collection) tuples
        """
        results = []
        query_norm = np.linalg.norm(query_embedding)
        
        if query_norm == 0:
            return []
        
        for doc_id, content, embedding, metadata, collection in candidates:
            if embedding is None:
                continue
            
            candidate_norm = np.linalg.norm(embedding)
            if candidate_norm == 0:
                continue
            
            score = np.dot(query_embedding, embedding) / (query_norm * candidate_norm)
            
            if score >= self.threshold:
                results.append(SearchResult(
                    document_id=doc_id,
                    content=content,
                    score=float(score),
                    metadata=metadata or {},
                    collection=collection
                ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:self.top_k]


class HybridSearch(SearchStrategy):
    """Combines vector similarity with keyword matching."""
    
    def __init__(self, top_k: int = 10, threshold: float = 0.0, 
                 vector_weight: float = 0.7, keyword_weight: float = 0.3):
        self.top_k = top_k
        self.threshold = threshold
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self._query_terms: List[str] = []
    
    def set_query_terms(self, terms: List[str]) -> None:
        """Set the query terms for keyword matching."""
        self._query_terms = [t.lower() for t in terms]
    
    def _keyword_score(self, content: str) -> float:
        """Calculate keyword match score."""
        if not self._query_terms:
            return 0.0
        
        content_lower = content.lower()
        matches = sum(1 for term in self._query_terms if term in content_lower)
        return matches / len(self._query_terms)
    
    def search(self, query_embedding: np.ndarray, candidates: List[tuple]) -> List[SearchResult]:
        results = []
        query_norm = np.linalg.norm(query_embedding)
        
        if query_norm == 0:
            return []
        
        for doc_id, content, embedding, metadata, collection in candidates:
            if embedding is None:
                continue
            
            candidate_norm = np.linalg.norm(embedding)
            if candidate_norm == 0:
                continue
            
            vector_score = np.dot(query_embedding, embedding) / (query_norm * candidate_norm)
            keyword_score = self._keyword_score(content)
            
            combined_score = (
                self.vector_weight * vector_score + 
                self.keyword_weight * keyword_score
            )
            
            if combined_score >= self.threshold:
                results.append(SearchResult(
                    document_id=doc_id,
                    content=content,
                    score=float(combined_score),
                    metadata={**(metadata or {}), "vector_score": vector_score, "keyword_score": keyword_score},
                    collection=collection
                ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:self.top_k]


class QueryProcessor:
    """Processes and executes search queries."""
    
    def __init__(self, embed_fn: Callable[[str], np.ndarray], 
                 fetch_fn: Callable[[Optional[List[str]]], List[tuple]]):
        self.embed_fn = embed_fn
        self.fetch_fn = fetch_fn
        self._default_strategy = CosineSimilaritySearch()
    
    def execute(self, query: SearchQuery, 
                strategy: Optional[SearchStrategy] = None) -> List[SearchResult]:
        """Execute a search query.
        
        Args:
            query: The search query to execute
            strategy: Optional custom search strategy
        """
        query.validate()
        
        query_embedding = self.embed_fn(query.text)
        candidates = self.fetch_fn(query.collections)
        
        if strategy is None:
            strategy = CosineSimilaritySearch(
                top_k=query.top_k,
                threshold=query.threshold
            )
        
        results = strategy.search(query_embedding, candidates)
        
        if query.filters:
            results = self._apply_filters(results, query.filters)
        
        return results
    
    def _apply_filters(self, results: List[SearchResult], 
                       filters: dict) -> List[SearchResult]:
        """Apply metadata filters to results."""
        filtered = []
        for result in results:
            match = True
            for key, value in filters.items():
                if key not in result.metadata:
                    match = False
                    break
                if result.metadata[key] != value:
                    match = False
                    break
            if match:
                filtered.append(result)
        return filtered
