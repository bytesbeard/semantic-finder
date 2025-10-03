"""Core functionality for the semantic finder library.

This module provides the main SemanticFinder class that orchestrates
vector storage, embeddings, and search operations.
"""

from typing import List, Dict, Any, Optional, Union

from .storage import VectorStorage
from .embeddings import EmbeddingBackend, get_embedding_backend
from .search import SearchEngine, SearchResult
from .collections import Collection


class SemanticFinder:
    """Main interface for semantic search operations.
    
    This class provides a high-level API for indexing documents and
    performing semantic similarity searches.
    
    Attributes:
        storage: The vector storage backend.
        embedding_backend: The text embedding provider.
        search_engine: The search engine for similarity queries.
    
    Example:
        >>> finder = SemanticFinder(db_path="my_index.db")
        >>> finder.index("doc1", "This is a sample document.")
        >>> results = finder.search("sample text", top_k=5)
    """
    
    def __init__(
        self,
        db_path: str = "semantic_finder.db",
        embedding_backend: Optional[str] = None,
        embedding_config: Optional[Dict[str, Any]] = None
    ) -> None:
        """Initialize the SemanticFinder.
        
        Args:
            db_path: Path to the SQLite database file.
            embedding_backend: Name of the embedding backend to use.
                Defaults to 'sentence-transformers'.
            embedding_config: Configuration options for the embedding backend.
        """
        self.storage = VectorStorage(db_path)
        self._embedding_config = embedding_config or {}
        self._backend_name = embedding_backend or "sentence-transformers"
        self.embedding_backend: EmbeddingBackend = get_embedding_backend(
            self._backend_name,
            **self._embedding_config
        )
        self.search_engine = SearchEngine(self.storage, self.embedding_backend)
        self._collections: Dict[str, Collection] = {}
    
    def index(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        collection: Optional[str] = None
    ) -> None:
        """Index a document for semantic search.
        
        Args:
            doc_id: Unique identifier for the document.
            text: The text content to index.
            metadata: Optional metadata to associate with the document.
            collection: Optional collection name to organize documents.
        """
        embedding = self.embedding_backend.encode(text)
        self.storage.store(
            doc_id=doc_id,
            embedding=embedding,
            text=text,
            metadata=metadata or {},
            collection=collection
        )
    
    def index_batch(
        self,
        documents: List[Dict[str, Any]],
        collection: Optional[str] = None
    ) -> int:
        """Index multiple documents in a batch.
        
        Args:
            documents: List of document dicts with 'id', 'text', and optional 'metadata'.
            collection: Optional collection name for all documents.
        
        Returns:
            Number of documents successfully indexed.
        """
        texts = [doc["text"] for doc in documents]
        embeddings = self.embedding_backend.encode_batch(texts)
        
        indexed_count = 0
        for doc, embedding in zip(documents, embeddings):
            self.storage.store(
                doc_id=doc["id"],
                embedding=embedding,
                text=doc["text"],
                metadata=doc.get("metadata", {}),
                collection=collection
            )
            indexed_count += 1
        
        return indexed_count
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        collection: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> List[SearchResult]:
        """Search for semantically similar documents.
        
        Args:
            query: The search query text.
            top_k: Maximum number of results to return.
            collection: Optional collection to search within.
            threshold: Optional minimum similarity score (0-1).
        
        Returns:
            List of SearchResult objects sorted by relevance.
        """
        return self.search_engine.search(
            query=query,
            top_k=top_k,
            collection=collection,
            threshold=threshold
        )
    
    def get_collection(self, name: str) -> Collection:
        """Get or create a named collection.
        
        Args:
            name: The collection name.
        
        Returns:
            A Collection instance for organizing documents.
        """
        if name not in self._collections:
            self._collections[name] = Collection(
                name=name,
                finder=self
            )
        return self._collections[name]
    
    def delete(self, doc_id: str) -> bool:
        """Delete a document from the index.
        
        Args:
            doc_id: The document ID to delete.
        
        Returns:
            True if the document was deleted, False if not found.
        """
        return self.storage.delete(doc_id)
    
    def clear(self, collection: Optional[str] = None) -> int:
        """Clear all documents or a specific collection.
        
        Args:
            collection: Optional collection name to clear.
                If None, clears all documents.
        
        Returns:
            Number of documents deleted.
        """
        return self.storage.clear(collection=collection)
    
    def __repr__(self) -> str:
        """Return string representation of the finder."""
        return (
            f"SemanticFinder("
            f"backend='{self._backend_name}', "
            f"documents={self.storage.count()}"
            f")"
        )
