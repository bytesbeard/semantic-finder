"""Tests for search strategies and query processing."""

import pytest
import numpy as np

from semantic_finder.search import (
    SearchResult, SearchQuery, 
    CosineSimilaritySearch, HybridSearch,
    QueryProcessor
)


class TestSearchResult:
    def test_to_dict(self):
        result = SearchResult(
            document_id="doc1",
            content="test content",
            score=0.95,
            metadata={"source": "test"},
            collection="main"
        )
        
        d = result.to_dict()
        assert d["document_id"] == "doc1"
        assert d["content"] == "test content"
        assert d["score"] == 0.95
        assert d["metadata"] == {"source": "test"}
        assert d["collection"] == "main"


class TestSearchQuery:
    def test_valid_query(self):
        query = SearchQuery(text="test query", top_k=5, threshold=0.5)
        query.validate()  # Should not raise
    
    def test_empty_text_raises(self):
        query = SearchQuery(text="", top_k=5)
        with pytest.raises(ValueError, match="empty"):
            query.validate()
    
    def test_invalid_top_k_raises(self):
        query = SearchQuery(text="test", top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            query.validate()
    
    def test_invalid_threshold_raises(self):
        query = SearchQuery(text="test", threshold=1.5)
        with pytest.raises(ValueError, match="threshold"):
            query.validate()


class TestCosineSimilaritySearch:
    def test_basic_search(self):
        strategy = CosineSimilaritySearch(top_k=2, threshold=0.0)
        
        query_embedding = np.array([1.0, 0.0, 0.0])
        candidates = [
            ("doc1", "content1", np.array([1.0, 0.0, 0.0]), {}, "coll1"),
            ("doc2", "content2", np.array([0.5, 0.5, 0.0]), {}, "coll1"),
            ("doc3", "content3", np.array([0.0, 1.0, 0.0]), {}, "coll1"),
        ]
        
        results = strategy.search(query_embedding, candidates)
        
        assert len(results) == 2
        assert results[0].document_id == "doc1"
        assert results[0].score == pytest.approx(1.0)
    
    def test_threshold_filtering(self):
        strategy = CosineSimilaritySearch(top_k=10, threshold=0.8)
        
        query_embedding = np.array([1.0, 0.0, 0.0])
        candidates = [
            ("doc1", "content1", np.array([1.0, 0.0, 0.0]), {}, None),
            ("doc2", "content2", np.array([0.5, 0.5, 0.0]), {}, None),
        ]
        
        results = strategy.search(query_embedding, candidates)
        
        assert len(results) == 1
        assert results[0].document_id == "doc1"
    
    def test_empty_candidates(self):
        strategy = CosineSimilaritySearch()
        results = strategy.search(np.array([1.0, 0.0]), [])
        assert results == []


class TestHybridSearch:
    def test_hybrid_scoring(self):
        strategy = HybridSearch(
            top_k=10, 
            vector_weight=0.5, 
            keyword_weight=0.5
        )
        strategy.set_query_terms(["python", "programming"])
        
        query_embedding = np.array([1.0, 0.0])
        candidates = [
            ("doc1", "python programming guide", np.array([0.8, 0.2]), {}, None),
            ("doc2", "java development", np.array([1.0, 0.0]), {}, None),
        ]
        
        results = strategy.search(query_embedding, candidates)
        
        # doc1 should rank higher due to keyword match despite lower vector score
        assert len(results) == 2
        assert results[0].document_id == "doc1"
        assert "vector_score" in results[0].metadata
        assert "keyword_score" in results[0].metadata


class TestQueryProcessor:
    def test_execute_query(self):
        def mock_embed(text):
            return np.array([1.0, 0.0])
        
        def mock_fetch(collections):
            return [
                ("doc1", "content1", np.array([1.0, 0.0]), {}, None),
                ("doc2", "content2", np.array([0.0, 1.0]), {}, None),
            ]
        
        processor = QueryProcessor(mock_embed, mock_fetch)
        
        query = SearchQuery(text="test", top_k=1)
        results = processor.execute(query)
        
        assert len(results) == 1
        assert results[0].document_id == "doc1"
    
    def test_filter_application(self):
        def mock_embed(text):
            return np.array([1.0, 0.0])
        
        def mock_fetch(collections):
            return [
                ("doc1", "content1", np.array([1.0, 0.0]), {"category": "A"}, None),
                ("doc2", "content2", np.array([0.9, 0.1]), {"category": "B"}, None),
            ]
        
        processor = QueryProcessor(mock_embed, mock_fetch)
        
        query = SearchQuery(text="test", top_k=10, filters={"category": "B"})
        results = processor.execute(query)
        
        assert len(results) == 1
        assert results[0].document_id == "doc2"
