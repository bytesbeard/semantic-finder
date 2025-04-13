"""
SQLite-based vector storage with cosine similarity search.
"""

import sqlite3
import json
import numpy as np
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity


class VectorStorage:
    """SQLite storage backend for document vectors."""

    def __init__(self, db_path: str):
        """
        Initialize vector storage with SQLite database.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at ON documents(created_at)
            """)
            conn.commit()

    def store(self, doc_id: str, text: str, embedding: np.ndarray) -> None:
        """
        Store a document with its embedding.

        Args:
            doc_id: Unique document identifier
            text: Original document text
            embedding: Vector embedding as numpy array
        """
        embedding_json = json.dumps(embedding.tolist())
        
        with self._get_connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO documents (doc_id, text, embedding) VALUES (?, ?, ?)",
                (doc_id, text, embedding_json)
            )
            conn.commit()

    def search(
        self, query_embedding: np.ndarray, top_k: int = 10
    ) -> List[Tuple[str, float, str]]:
        """
        Search for similar documents using cosine similarity.

        Args:
            query_embedding: Query vector
            top_k: Number of results to return

        Returns:
            List of (doc_id, similarity_score, text) tuples
        """
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT doc_id, text, embedding FROM documents")
            rows = cursor.fetchall()

        if not rows:
            return []

        # Calculate similarities
        results = []
        query_vec = query_embedding.reshape(1, -1)
        
        for doc_id, text, embedding_json in rows:
            doc_embedding = np.array(json.loads(embedding_json)).reshape(1, -1)
            similarity = cosine_similarity(query_vec, doc_embedding)[0][0]
            results.append((doc_id, float(similarity), text))

        # Sort by similarity descending and return top_k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def delete(self, doc_id: str) -> bool:
        """Delete a document by ID. Returns True if deleted."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
            return cursor.rowcount > 0

    def count(self) -> int:
        """Return total number of stored documents."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM documents")
            return cursor.fetchone()[0]

    def clear(self) -> None:
        """Remove all documents from storage."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM documents")
            conn.commit()
