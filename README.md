# semantic-finder

A lightweight vector search library for finding semantically similar text snippets in document collections. Enables developers to quickly add semantic search capabilities without complex infrastructure.

## Features

- SQLite-based vector storage with cosine similarity search
- Flask REST API for indexing and querying documents
- Streamlit dashboard for visual exploration
- Docker-ready deployment
- Pluggable embedding backends (local and API-based)

## Installation

```bash
pip install -e .
# Or install dependencies directly
pip install -r requirements.txt
```

## Quick Start

### Using the Python API

```python
from semantic_finder import SemanticFinder

# Initialize with default local embeddings
finder = SemanticFinder("my_index.db")

# Index documents
finder.index("doc1", "Python is a programming language")
finder.index("doc2", "JavaScript runs in browsers")
finder.index("doc3", "Python is great for data science")

# Search for similar documents
results = finder.search("coding with Python", top_k=2)
for doc_id, score, text in results:
    print(f"{doc_id}: {score:.3f} - {text}")
```

### Running the REST API

```bash
python -m semantic_finder.api
# API available at http://localhost:5000

# Index a document
curl -X POST http://localhost:5000/index \
  -H "Content-Type: application/json" \
  -d '{"id": "doc1", "text": "Hello world"}'

# Search
curl "http://localhost:5000/search?q=greeting&top_k=5"
```

### Running the Dashboard

```bash
streamlit run semantic_finder/dashboard.py
```

### Docker Deployment

```bash
docker build -t semantic-finder .
docker run -p 5000:5000 -p 8501:8501 semantic-finder
```

## Configuration

Set embedding backend via environment variable:

```bash
export EMBEDDING_BACKEND=local  # default, uses sentence-transformers
export EMBEDDING_BACKEND=openai  # requires OPENAI_API_KEY
```

## License

MIT
