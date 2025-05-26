"""Core data structures and utilities for semantic-finder."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class Document:
    """Represents a document with its text and embedding."""
    id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if isinstance(self.embedding, list):
            self.embedding = np.array(self.embedding, dtype=np.float32)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "embedding": self.embedding.tolist(),
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            id=data["id"],
            text=data["text"],
            embedding=np.array(data["embedding"], dtype=np.float32),
            metadata=data.get("metadata", {}),
        )


@dataclass
class SearchResult:
    """Represents a search result with similarity score."""
    document: Document
    score: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "document": self.document.to_dict(),
            "score": self.score,
        }


@dataclass
class TextChunk:
    """Represents a chunk of text extracted from a larger document."""
    text: str
    start_index: int
    end_index: int
    source_id: Optional[str] = None
    chunk_index: int = 0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return float(np.dot(a, b) / (norm_a * norm_b))


def batch_cosine_similarity(
    query: np.ndarray,
    vectors: np.ndarray,
) -> np.ndarray:
    """Calculate cosine similarity between a query and multiple vectors."""
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return np.zeros(len(vectors))
    
    query_normalized = query / query_norm
    
    vector_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vector_norms = np.where(vector_norms == 0, 1, vector_norms)
    vectors_normalized = vectors / vector_norms
    
    return np.dot(vectors_normalized, query_normalized)


class TextSplitter:
    """Utility for splitting text into chunks."""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separator: str = " ",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
    
    def split(self, text: str, source_id: Optional[str] = None) -> List[TextChunk]:
        """Split text into overlapping chunks."""
        if not text:
            return []
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end < len(text):
                sep_pos = text.rfind(self.separator, start, end)
                if sep_pos > start:
                    end = sep_pos + len(self.separator)
            else:
                end = len(text)
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(TextChunk(
                    text=chunk_text,
                    start_index=start,
                    end_index=end,
                    source_id=source_id,
                    chunk_index=chunk_index,
                ))
                chunk_index += 1
            
            start = end - self.chunk_overlap
            if start >= len(text):
                break
            if end == len(text):
                break
        
        return chunks
    
    def split_documents(
        self,
        texts: List[str],
        source_ids: Optional[List[str]] = None,
    ) -> List[TextChunk]:
        """Split multiple texts into chunks."""
        if source_ids is None:
            source_ids = [None] * len(texts)
        
        all_chunks = []
        for text, source_id in zip(texts, source_ids):
            all_chunks.extend(self.split(text, source_id))
        
        return all_chunks
