"""SQLite-based vector storage with efficient similarity search.

This module provides persistent storage for document embeddings using
SQLite with optimized cosine similarity calculations.
"""

import json
import sqlite3
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from numpy.typing import NDArray


class VectorStorage:
    """SQLite-backed storage for document vectors and metadata.
    
    Uses SQLite for persistence with numpy arrays serialized as binary
    blobs for efficient storage and retrieval.
    
    Attributes:
        db_path: Path to the SQLite database file.
        dimension: Dimension of stored vectors (set on first insert).
    """
    
    def __init__(self, db_path: str = "vectors.db") -> None:
        """Initialize the vector storage.
        
        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self.dimension: Optional[int] = None
        self._init_db()
    
    def _init_db(self) -> None:
        """Initialize the database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    collection TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_collection 
                ON documents(collection)
            """)
            conn.commit()
    
    def store(
        self,
        doc_id: str,
        embedding: NDArray[np.float32],
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        collection: Optional[str] = None
    ) -> None:
        """Store a document with its embedding.
        
        Args:
            doc_id: Unique identifier for the document.
            embedding: The document's embedding vector.
            text: Original text content.
            metadata: Optional metadata dictionary.
            collection: Optional collection name.
        
        Raises:
            ValueError: If embedding dimension doesn't match existing vectors.
        """
        if self.dimension is None:
            self.dimension = len(embedding)
        elif len(embedding) != self.dimension:
            raise ValueError(
                f"Embedding dimension {len(embedding)} doesn't match "
                f"existing dimension {self.dimension}"
            )
        
        embedding_blob = embedding.astype(np.float32).tobytes()
        metadata_json = json.dumps(metadata or {})
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents 
                (doc_id, embedding, text, metadata, collection)
                VALUES (?, ?, ?, ?, ?)
                """,
                (doc_id, embedding_blob, text, metadata_json, collection)
            )
            conn.commit()
    
    def get(
        self,
        doc_id: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a document by ID.
        
        Args:
            doc_id: The document ID to retrieve.
        
        Returns:
            Document dict with id, text, embedding, and metadata,
            or None if not found.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT doc_id, embedding, text, metadata FROM documents WHERE doc_id = ?",
                (doc_id,)
            )
            row = cursor.fetchone()
        
        if row is None:
            return None
        
        return {
            "id": row[0],
            "embedding": np.frombuffer(row[1], dtype=np.float32),
            "text": row[2],
            "metadata": json.loads(row[3])
        }
    
    def get_all(
        self,
        collection: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve all documents, optionally filtered by collection.
        
        Args:
            collection: Optional collection name to filter by.
        
        Returns:
            List of document dictionaries.
        """
        with sqlite3.connect(self.db_path) as conn:
            if collection is not None:
                cursor = conn.execute(
                    "SELECT doc_id, embedding, text, metadata FROM documents WHERE collection = ?",
                    (collection,)
                )
            else:
                cursor = conn.execute(
                    "SELECT doc_id, embedding, text, metadata FROM documents"
                )
            rows = cursor.fetchall()
        
        return [
            {
                "id": row[0],
                "embedding": np.frombuffer(row[1], dtype=np.float32),
                "text": row[2],
                "metadata": json.loads(row[3])
            }
            for row in rows
        ]
    
    def delete(self, doc_id: str) -> bool:
        """Delete a document by ID.
        
        Args:
            doc_id: The document ID to delete.
        
        Returns:
            True if a document was deleted, False otherwise.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE doc_id = ?",
                (doc_id,)
            )
            conn.commit()
            return cursor.rowcount > 0
    
    def clear(self, collection: Optional[str] = None) -> int:
        """Clear documents from storage.
        
        Args:
            collection: Optional collection to clear.
                If None, clears all documents.
        
        Returns:
            Number of documents deleted.
        """
        with sqlite3.connect(self.db_path) as conn:
            if collection is not None:
                cursor = conn.execute(
                    "DELETE FROM documents WHERE collection = ?",
                    (collection,)
                )
            else:
                cursor = conn.execute("DELETE FROM documents")
            conn.commit()
            return cursor.rowcount
    
    def count(self, collection: Optional[str] = None) -> int:
        """Count documents in storage.
        
        Args:
            collection: Optional collection to count.
        
        Returns:
            Number of documents.
        """
        with sqlite3.connect(self.db_path) as conn:
            if collection is not None:
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM documents WHERE collection = ?",
                    (collection,)
                )
            else:
                cursor = conn.execute("SELECT COUNT(*) FROM documents")
            return cursor.fetchone()[0]
    
    def __len__(self) -> int:
        """Return the number of stored documents."""
        return self.count()
