"""
semantic-finder: Lightweight vector search for text documents.
"""

from .core import SemanticFinder
from .embeddings import EmbeddingBackend, LocalEmbeddings, OpenAIEmbeddings
from .storage import VectorStorage

__version__ = "0.1.0"
__all__ = [
    "SemanticFinder",
    "EmbeddingBackend",
    "LocalEmbeddings",
    "OpenAIEmbeddings",
    "VectorStorage",
]
