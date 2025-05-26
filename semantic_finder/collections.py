"""Document collection management for semantic-finder.

Provides high-level abstractions for managing document collections,
batch indexing, and organizing search contexts.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Iterator
from datetime import datetime
import uuid

from .storage import VectorStorage
from .embeddings import EmbeddingBackend
from .core import Document, SearchResult


@dataclass
class CollectionMetadata:
    """Metadata for a document collection."""
    name: str
    description: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    document_count: int = 0
    embedding_model: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "document_count": self.document_count,
            "embedding_model": self.embedding_model,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CollectionMetadata":
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            document_count=data.get("document_count", 0),
            embedding_model=data.get("embedding_model", ""),
        )


class Collection:
    """A collection of documents for semantic search.
    
    Provides methods for adding, removing, and searching documents
    within a named collection context.
    """
    
    def __init__(
        self,
        name: str,
        storage: VectorStorage,
        embedding_backend: EmbeddingBackend,
        description: str = "",
    ):
        self.name = name
        self.storage = storage
        self.embedding_backend = embedding_backend
        self._metadata = CollectionMetadata(
            name=name,
            description=description,
            embedding_model=embedding_backend.model_name,
        )
    
    @property
    def metadata(self) -> CollectionMetadata:
        return self._metadata
    
    def add_document(
        self,
        text: str,
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """Add a single document to the collection."""
        doc_id = doc_id or str(uuid.uuid4())
        embedding = self.embedding_backend.encode(text)
        
        doc_metadata = metadata or {}
        doc_metadata["collection"] = self.name
        doc_metadata["indexed_at"] = datetime.utcnow().isoformat()
        
        document = Document(
            id=doc_id,
            text=text,
            embedding=embedding,
            metadata=doc_metadata,
        )
        
        self.storage.insert(document)
        self._metadata.document_count += 1
        self._metadata.updated_at = datetime.utcnow()
        
        return document
    
    def add_documents(
        self,
        texts: List[str],
        doc_ids: Optional[List[str]] = None,
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 32,
    ) -> List[Document]:
        """Add multiple documents to the collection with batch processing."""
        if doc_ids is None:
            doc_ids = [str(uuid.uuid4()) for _ in texts]
        if metadata_list is None:
            metadata_list = [{} for _ in texts]
        
        if len(texts) != len(doc_ids) or len(texts) != len(metadata_list):
            raise ValueError("texts, doc_ids, and metadata_list must have the same length")
        
        documents = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_ids = doc_ids[i:i + batch_size]
            batch_metadata = metadata_list[i:i + batch_size]
            
            embeddings = self.embedding_backend.encode_batch(batch_texts)
            
            for text, doc_id, embedding, metadata in zip(
                batch_texts, batch_ids, embeddings, batch_metadata
            ):
                doc_metadata = metadata.copy()
                doc_metadata["collection"] = self.name
                doc_metadata["indexed_at"] = datetime.utcnow().isoformat()
                
                document = Document(
                    id=doc_id,
                    text=text,
                    embedding=embedding,
                    metadata=doc_metadata,
                )
                
                self.storage.insert(document)
                documents.append(document)
        
        self._metadata.document_count += len(documents)
        self._metadata.updated_at = datetime.utcnow()
        
        return documents
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """Search for documents similar to the query."""
        query_embedding = self.embedding_backend.encode(query)
        
        results = self.storage.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_metadata={"collection": self.name},
        )
        
        return [r for r in results if r.score >= min_score]
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the collection."""
        success = self.storage.delete(doc_id)
        if success:
            self._metadata.document_count -= 1
            self._metadata.updated_at = datetime.utcnow()
        return success
    
    def clear(self) -> int:
        """Remove all documents from the collection."""
        count = self.storage.delete_by_metadata({"collection": self.name})
        self._metadata.document_count = 0
        self._metadata.updated_at = datetime.utcnow()
        return count
    
    def __len__(self) -> int:
        return self._metadata.document_count
    
    def __repr__(self) -> str:
        return f"Collection(name='{self.name}', documents={len(self)})"


class CollectionManager:
    """Manager for multiple document collections."""
    
    def __init__(
        self,
        storage: VectorStorage,
        embedding_backend: EmbeddingBackend,
    ):
        self.storage = storage
        self.embedding_backend = embedding_backend
        self._collections: Dict[str, Collection] = {}
    
    def create_collection(
        self,
        name: str,
        description: str = "",
    ) -> Collection:
        """Create a new collection."""
        if name in self._collections:
            raise ValueError(f"Collection '{name}' already exists")
        
        collection = Collection(
            name=name,
            storage=self.storage,
            embedding_backend=self.embedding_backend,
            description=description,
        )
        
        self._collections[name] = collection
        return collection
    
    def get_collection(self, name: str) -> Optional[Collection]:
        """Get an existing collection by name."""
        return self._collections.get(name)
    
    def get_or_create_collection(
        self,
        name: str,
        description: str = "",
    ) -> Collection:
        """Get an existing collection or create a new one."""
        if name in self._collections:
            return self._collections[name]
        return self.create_collection(name, description)
    
    def list_collections(self) -> List[CollectionMetadata]:
        """List all collections."""
        return [c.metadata for c in self._collections.values()]
    
    def delete_collection(self, name: str) -> bool:
        """Delete a collection and all its documents."""
        if name not in self._collections:
            return False
        
        collection = self._collections[name]
        collection.clear()
        del self._collections[name]
        return True
    
    def __iter__(self) -> Iterator[Collection]:
        return iter(self._collections.values())
    
    def __len__(self) -> int:
        return len(self._collections)
