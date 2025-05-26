"""Semantic Finder - A lightweight vector search library.

A library for finding semantically similar text snippets in document collections
using vector embeddings and efficient similarity search.
"""

__version__ = "0.1.0"

from .core import (
    Document,
    SearchResult,
    TextChunk,
    TextSplitter,
    cosine_similarity,
    batch_cosine_similarity,
)
from .storage import VectorStorage
from .embeddings import EmbeddingBackend
from .collections import Collection, CollectionManager, CollectionMetadata

__all__ = [
    "Document",
    "SearchResult",
    "TextChunk",
    "TextSplitter",
    "cosine_similarity",
    "batch_cosine_similarity",
    "VectorStorage",
    "EmbeddingBackend",
    "Collection",
    "CollectionManager",
    "CollectionMetadata",
]
