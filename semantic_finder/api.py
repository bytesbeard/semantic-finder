"""
Flask REST API for semantic search operations.
"""

import os
from flask import Flask, request, jsonify
from . import SemanticFinder

app = Flask(__name__)

# Initialize finder with configurable database path
DB_PATH = os.getenv("SEMANTIC_FINDER_DB", "semantic_finder.db")
finder = SemanticFinder(DB_PATH)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "documents": finder.count()})


@app.route("/index", methods=["POST"])
def index_document():
    """
    Index a document.
    
    Request body: {"id": "doc_id", "text": "document text"}
    """
    data = request.get_json()
    
    if not data or "id" not in data or "text" not in data:
        return jsonify({"error": "Missing 'id' or 'text' field"}), 400
    
    try:
        finder.index(data["id"], data["text"])
        return jsonify({"status": "indexed", "id": data["id"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/index/batch", methods=["POST"])
def index_batch():
    """
    Index multiple documents.
    
    Request body: {"documents": [{"id": "...", "text": "..."}, ...]}
    """
    data = request.get_json()
    
    if not data or "documents" not in data:
        return jsonify({"error": "Missing 'documents' field"}), 400
    
    try:
        documents = [(doc["id"], doc["text"]) for doc in data["documents"]]
        finder.index_batch(documents)
        return jsonify({"status": "indexed", "count": len(documents)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/search", methods=["GET"])
def search():
    """
    Search for similar documents.
    
    Query params: q (query text), top_k (optional, default 10)
    """
    query = request.args.get("q")
    if not query:
        return jsonify({"error": "Missing 'q' parameter"}), 400
    
    top_k = request.args.get("top_k", default=10, type=int)
    
    try:
        results = finder.search(query, top_k=top_k)
        return jsonify({
            "query": query,
            "results": [
                {"id": doc_id, "score": score, "text": text}
                for doc_id, score, text in results
            ]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/document/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    """Delete a document by ID."""
    try:
        deleted = finder.delete(doc_id)
        if deleted:
            return jsonify({"status": "deleted", "id": doc_id})
        return jsonify({"error": "Document not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    """Get index statistics."""
    return jsonify({
        "document_count": finder.count(),
        "database_path": DB_PATH
    })


def main():
    """Run the API server."""
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)


if __name__ == "__main__":
    main()
