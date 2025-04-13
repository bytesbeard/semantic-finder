"""
Core SemanticFinder class that orchestrates vector storage and embeddings.
"""

import os
from typing import List, Tuple, Optional

from .storage import VectorStorage
from .embeddings import EmbeddingBackend, LocalEmbeddings, OpenAIEmbeddings


class SemanticFinder:
    """Main interface for semantic search operations."""

    def __init__(
        self,
        db_path: str = "semantic_finder.db",
        embedding_backend: Optional[EmbeddingBackend] = None,
    ):
        """
        Initialize SemanticFinder with storage and embedding backend.

        Args:
            db_path: Path to SQLite database for vector storage
            embedding_backend: Custom embedding backend, or None for auto-detection
        """
        self.storage = VectorStorage(db_path)
        self.embeddings = embedding_backend or self._create_default_backend()

    def _create_default_backend(self) -> EmbeddingBackend:
        """Create default embedding backend based on environment."""
        backend_type = os.getenv("EMBEDDING_BACKEND", "local").lower()
        
        if backend_type == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY required for OpenAI backend")
            return OpenAIEmbeddings(api_key)
        
        return LocalEmbeddings()

    def index(self, doc_id: str, text: str) -> None:
        """
        Index a document for semantic search.

        Args:
            doc_id: Unique identifier for the document
            text: Text content to index
        """
        embedding = self.embeddings.encode(text)
        self.storage.store(doc_id, text, embedding)

    def index_batch(self, documents: List[Tuple[str, str]]) -> None:
        """
        Index multiple documents efficiently.

        Args:
            documents: List of (doc_id, text) tuples
        """
        texts = [text for _, text in documents]
        embeddings = self.embeddings.encode_batch(texts)
        
        for (doc_id, text), embedding in zip(documents, embeddings):
            self.storage.store(doc_id, text, embedding)

    def search(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[str, float, str]]:
        """
        Search for semantically similar documents.

        Args:
            query: Search query text
            top_k: Number of results to return

        Returns:
            List of (doc_id, similarity_score, text) tuples, sorted by relevance
        """
        query_embedding = self.embeddings.encode(query)
        return self.storage.search(query_embedding, top_k)

    def delete(self, doc_id: str) -> bool:
        """
        Delete a document from the index.

        Args:
            doc_id: Document identifier to delete

        Returns:
            True if document was deleted, False if not found
        """
        return self.storage.delete(doc_id)

    def count(self) -> int:
        """Return the number of indexed documents."""
        return self.storage.count()

    def clear(self) -> None:
        """Remove all documents from the index."""
        self.storage.clear()
