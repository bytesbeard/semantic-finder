"""
Pluggable embedding backends for text encoding.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""

    @abstractmethod
    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string to a vector."""
        pass

    def encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Encode multiple texts. Override for optimized batch processing."""
        return [self.encode(text) for text in texts]

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class LocalEmbeddings(EmbeddingBackend):
    """
    Local embedding backend using sentence-transformers.
    
    Uses all-MiniLM-L6-v2 by default for good balance of speed and quality.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize local embeddings.

        Args:
            model_name: Sentence-transformers model name
        """
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, text: str) -> np.ndarray:
        """Encode text using local sentence-transformers model."""
        return self.model.encode(text, convert_to_numpy=True)

    def encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch encode for efficiency."""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return [emb for emb in embeddings]

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()


class OpenAIEmbeddings(EmbeddingBackend):
    """
    OpenAI API embedding backend.
    
    Uses text-embedding-3-small by default.
    """

    def __init__(
        self, api_key: str, model: str = "text-embedding-3-small"
    ):
        """
        Initialize OpenAI embeddings.

        Args:
            api_key: OpenAI API key
            model: OpenAI embedding model name
        """
        self.api_key = api_key
        self.model = model
        self._client = None
        self._dimension = 1536  # Default for text-embedding-3-small

    @property
    def client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def encode(self, text: str) -> np.ndarray:
        """Encode text using OpenAI API."""
        response = self.client.embeddings.create(
            input=text,
            model=self.model
        )
        return np.array(response.data[0].embedding)

    def encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch encode using OpenAI API."""
        response = self.client.embeddings.create(
            input=texts,
            model=self.model
        )
        return [np.array(item.embedding) for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dimension
