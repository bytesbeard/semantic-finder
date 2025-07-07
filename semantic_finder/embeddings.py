"""Pluggable embedding backends for text encoding."""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import numpy as np
import hashlib
import json


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""
    
    def __init__(self, model_name: str, dimension: int):
        self.model_name = model_name
        self.dimension = dimension
    
    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of texts into embeddings.
        
        Args:
            texts: List of text strings to encode.
            
        Returns:
            numpy array of shape (len(texts), dimension)
        """
        pass
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode([text])[0]
    
    def get_info(self) -> Dict[str, Any]:
        """Return backend information."""
        return {
            "backend": self.__class__.__name__,
            "model_name": self.model_name,
            "dimension": self.dimension
        }


class SentenceTransformerBackend(EmbeddingBackend):
    """Local embedding backend using sentence-transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model = None
        self._model_name = model_name
        self._dimension = None
    
    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install with: pip install sentence-transformers"
                )
    
    @property
    def model_name(self) -> str:
        return self._model_name
    
    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        return self._dimension
    
    def encode(self, texts: List[str]) -> np.ndarray:
        self._load_model()
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.astype(np.float32)


class OpenAIBackend(EmbeddingBackend):
    """API-based embedding backend using OpenAI."""
    
    MODEL_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        model_name: str = "text-embedding-3-small"
    ):
        self._api_key = api_key
        self._model_name = model_name
        self._client = None
        
        if model_name not in self.MODEL_DIMENSIONS:
            raise ValueError(f"Unknown model: {model_name}")
        
        super().__init__(model_name, self.MODEL_DIMENSIONS[model_name])
    
    def _get_client(self):
        if self._client is None:
            try:
                import openai
                self._client = openai.OpenAI(api_key=self._api_key)
            except ImportError:
                raise ImportError(
                    "openai is required for OpenAI embeddings. "
                    "Install with: pip install openai"
                )
        return self._client
    
    def encode(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()
        
        response = client.embeddings.create(
            input=texts,
            model=self.model_name
        )
        
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings, dtype=np.float32)


class CohereBackend(EmbeddingBackend):
    """API-based embedding backend using Cohere."""
    
    MODEL_DIMENSIONS = {
        "embed-english-v3.0": 1024,
        "embed-multilingual-v3.0": 1024,
        "embed-english-light-v3.0": 384,
        "embed-multilingual-light-v3.0": 384,
    }
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        model_name: str = "embed-english-v3.0",
        input_type: str = "search_document"
    ):
        self._api_key = api_key
        self._model_name = model_name
        self._input_type = input_type
        self._client = None
        
        if model_name not in self.MODEL_DIMENSIONS:
            raise ValueError(f"Unknown model: {model_name}")
        
        super().__init__(model_name, self.MODEL_DIMENSIONS[model_name])
    
    def _get_client(self):
        if self._client is None:
            try:
                import cohere
                self._client = cohere.Client(self._api_key)
            except ImportError:
                raise ImportError(
                    "cohere is required for Cohere embeddings. "
                    "Install with: pip install cohere"
                )
        return self._client
    
    def encode(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()
        
        response = client.embed(
            texts=texts,
            model=self.model_name,
            input_type=self._input_type
        )
        
        return np.array(response.embeddings, dtype=np.float32)
    
    def encode_query(self, text: str) -> np.ndarray:
        """Encode a query with appropriate input type."""
        original_type = self._input_type
        self._input_type = "search_query"
        try:
            return self.encode_single(text)
        finally:
            self._input_type = original_type


class MockBackend(EmbeddingBackend):
    """Mock backend for testing purposes."""
    
    def __init__(self, dimension: int = 384):
        super().__init__("mock", dimension)
    
    def encode(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            # Create deterministic embeddings based on text hash
            hash_bytes = hashlib.sha256(text.encode()).digest()
            seed = int.from_bytes(hash_bytes[:4], 'big')
            rng = np.random.RandomState(seed)
            embedding = rng.randn(self.dimension).astype(np.float32)
            # Normalize to unit vector
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding)
        return np.array(embeddings, dtype=np.float32)


class EmbeddingRegistry:
    """Registry for managing available embedding backends."""
    
    _backends = {
        "sentence-transformers": SentenceTransformerBackend,
        "openai": OpenAIBackend,
        "cohere": CohereBackend,
        "mock": MockBackend,
    }
    
    @classmethod
    def register(cls, name: str, backend_class: type):
        """Register a new backend."""
        if not issubclass(backend_class, EmbeddingBackend):
            raise TypeError("Backend must inherit from EmbeddingBackend")
        cls._backends[name] = backend_class
    
    @classmethod
    def get(cls, name: str, **kwargs) -> EmbeddingBackend:
        """Get a backend instance by name."""
        if name not in cls._backends:
            raise ValueError(
                f"Unknown backend: {name}. "
                f"Available: {list(cls._backends.keys())}"
            )
        return cls._backends[name](**kwargs)
    
    @classmethod
    def list_backends(cls) -> List[str]:
        """List available backend names."""
        return list(cls._backends.keys())


def get_embedder(
    backend: str = "sentence-transformers",
    **kwargs
) -> EmbeddingBackend:
    """Convenience function to get an embedding backend.
    
    Args:
        backend: Name of the backend to use.
        **kwargs: Additional arguments passed to the backend.
        
    Returns:
        Configured embedding backend instance.
    """
    return EmbeddingRegistry.get(backend, **kwargs)
