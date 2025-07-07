"""Tests for embedding backends."""

import pytest
import numpy as np
from semantic_finder.embeddings import (
    EmbeddingBackend,
    MockBackend,
    EmbeddingRegistry,
    get_embedder,
)


class TestMockBackend:
    """Tests for the mock embedding backend."""
    
    def test_encode_single(self):
        backend = MockBackend(dimension=384)
        embedding = backend.encode_single("hello world")
        
        assert embedding.shape == (384,)
        assert embedding.dtype == np.float32
    
    def test_encode_batch(self):
        backend = MockBackend(dimension=256)
        texts = ["hello", "world", "test"]
        embeddings = backend.encode(texts)
        
        assert embeddings.shape == (3, 256)
        assert embeddings.dtype == np.float32
    
    def test_deterministic(self):
        backend = MockBackend(dimension=128)
        text = "the same text"
        
        emb1 = backend.encode_single(text)
        emb2 = backend.encode_single(text)
        
        np.testing.assert_array_equal(emb1, emb2)
    
    def test_normalized(self):
        backend = MockBackend(dimension=384)
        embedding = backend.encode_single("some text")
        
        norm = np.linalg.norm(embedding)
        assert np.isclose(norm, 1.0, atol=1e-6)
    
    def test_different_texts(self):
        backend = MockBackend(dimension=384)
        
        emb1 = backend.encode_single("text one")
        emb2 = backend.encode_single("text two")
        
        assert not np.allclose(emb1, emb2)
    
    def test_get_info(self):
        backend = MockBackend(dimension=512)
        info = backend.get_info()
        
        assert info["backend"] == "MockBackend"
        assert info["model_name"] == "mock"
        assert info["dimension"] == 512


class TestEmbeddingRegistry:
    """Tests for the embedding registry."""
    
    def test_get_mock(self):
        backend = EmbeddingRegistry.get("mock", dimension=256)
        
        assert isinstance(backend, MockBackend)
        assert backend.dimension == 256
    
    def test_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            EmbeddingRegistry.get("nonexistent")
    
    def test_list_backends(self):
        backends = EmbeddingRegistry.list_backends()
        
        assert "mock" in backends
        assert "sentence-transformers" in backends
        assert "openai" in backends
        assert "cohere" in backends
    
    def test_register_custom(self):
        class CustomBackend(EmbeddingBackend):
            def __init__(self):
                super().__init__("custom", 100)
            
            def encode(self, texts):
                return np.zeros((len(texts), 100), dtype=np.float32)
        
        EmbeddingRegistry.register("custom", CustomBackend)
        backend = EmbeddingRegistry.get("custom")
        
        assert isinstance(backend, CustomBackend)
    
    def test_register_invalid(self):
        class NotABackend:
            pass
        
        with pytest.raises(TypeError):
            EmbeddingRegistry.register("invalid", NotABackend)


class TestGetEmbedder:
    """Tests for the convenience function."""
    
    def test_default_backend(self):
        # Default is sentence-transformers, but we test with mock
        backend = get_embedder("mock")
        assert isinstance(backend, MockBackend)
    
    def test_with_kwargs(self):
        backend = get_embedder("mock", dimension=512)
        assert backend.dimension == 512
