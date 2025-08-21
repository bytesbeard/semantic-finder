"""Core functionality for semantic search."""

from typing import List, Optional, Union
import numpy as np

from .storage import VectorStorage
from .embeddings import EmbeddingBackend, get_backend
from .collections import CollectionManager
from .search import (
    SearchQuery, SearchResult, SearchStrategy,
    CosineSimilaritySearch, HybridSearch, QueryProcessor
)


class SemanticFinder:
    """Main class for semantic search operations."""
    
    def __init__(self, db_path: str = "vectors.db", 
                 embedding_backend: Optional[Union[str, EmbeddingBackend]] = None):
        """Initialize the semantic finder.
        
        Args:
            db_path: Path to SQLite database file
            embedding_backend: Either a backend name ('local', 'openai') or an EmbeddingBackend instance
        """
        self.storage = VectorStorage(db_path)
        
        if embedding_backend is None:
            self.embeddings = get_backend("local")
        elif isinstance(embedding_backend, str):
            self.embeddings = get_backend(embedding_backend)
        else:
            self.embeddings = embedding_backend
        
        self.collections = CollectionManager(self.storage)
        self._query_processor = QueryProcessor(
            embed_fn=self.embeddings.encode,
            fetch_fn=self._fetch_candidates
        )
    
    def _fetch_candidates(self, collections: Optional[List[str]] = None) -> List[tuple]:
        """Fetch candidate documents for search."""
        if collections:
            all_docs = []
            for coll_name in collections:
                docs = self.storage.get_all_documents(collection=coll_name)
                for doc in docs:
                    all_docs.append((*doc, coll_name))
            return all_docs
        else:
            docs = self.storage.get_all_documents()
            return [(d[0], d[1], d[2], d[3], None) for d in docs]
    
    def index(self, document_id: str, content: str, 
              metadata: Optional[dict] = None,
              collection: Optional[str] = None) -> None:
        """Index a document for semantic search.
        
        Args:
            document_id: Unique identifier for the document
            content: Text content to index
            metadata: Optional metadata dictionary
            collection: Optional collection name
        """
        embedding = self.embeddings.encode(content)
        self.storage.store(document_id, content, embedding, metadata, collection)
    
    def index_batch(self, documents: List[dict], 
                    collection: Optional[str] = None) -> int:
        """Index multiple documents at once.
        
        Args:
            documents: List of dicts with 'id', 'content', and optional 'metadata'
            collection: Optional collection name for all documents
            
        Returns:
            Number of documents indexed
        """
        count = 0
        for doc in documents:
            doc_id = doc.get("id") or doc.get("document_id")
            content = doc.get("content") or doc.get("text")
            metadata = doc.get("metadata", {})
            
            if doc_id and content:
                self.index(doc_id, content, metadata, collection)
                count += 1
        
        return count
    
    def search(self, query: Union[str, SearchQuery], 
               top_k: int = 10,
               threshold: float = 0.0,
               collections: Optional[List[str]] = None,
               strategy: Optional[SearchStrategy] = None) -> List[SearchResult]:
        """Search for semantically similar documents.
        
        Args:
            query: Search query text or SearchQuery object
            top_k: Number of results to return
            threshold: Minimum similarity score (0-1)
            collections: Optional list of collections to search
            strategy: Optional custom search strategy
            
        Returns:
            List of SearchResult objects
        """
        if isinstance(query, str):
            search_query = SearchQuery(
                text=query,
                top_k=top_k,
                threshold=threshold,
                collections=collections
            )
        else:
            search_query = query
        
        return self._query_processor.execute(search_query, strategy)
    
    def hybrid_search(self, query: str, top_k: int = 10,
                      threshold: float = 0.0,
                      vector_weight: float = 0.7,
                      keyword_weight: float = 0.3,
                      collections: Optional[List[str]] = None) -> List[SearchResult]:
        """Perform hybrid search combining vector and keyword matching.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            threshold: Minimum combined score
            vector_weight: Weight for vector similarity (0-1)
            keyword_weight: Weight for keyword matching (0-1)
            collections: Optional list of collections to search
        """
        strategy = HybridSearch(
            top_k=top_k,
            threshold=threshold,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight
        )
        strategy.set_query_terms(query.split())
        
        search_query = SearchQuery(
            text=query,
            top_k=top_k,
            threshold=threshold,
            collections=collections
        )
        
        return self._query_processor.execute(search_query, strategy)
    
    def delete(self, document_id: str) -> bool:
        """Delete a document from the index.
        
        Args:
            document_id: ID of document to delete
            
        Returns:
            True if document was deleted
        """
        return self.storage.delete(document_id)
    
    def get(self, document_id: str) -> Optional[dict]:
        """Retrieve a document by ID.
        
        Args:
            document_id: ID of document to retrieve
            
        Returns:
            Document dict or None if not found
        """
        result = self.storage.get(document_id)
        if result:
            return {
                "id": result[0],
                "content": result[1],
                "metadata": result[3]
            }
        return None
    
    def count(self, collection: Optional[str] = None) -> int:
        """Get the number of indexed documents.
        
        Args:
            collection: Optional collection to count
        """
        return self.storage.count(collection)
    
    def clear(self, collection: Optional[str] = None) -> None:
        """Clear all indexed documents.
        
        Args:
            collection: Optional collection to clear
        """
        self.storage.clear(collection)
