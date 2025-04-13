"""
Streamlit dashboard for visual exploration of semantic search.
"""

import os
import streamlit as st
from semantic_finder import SemanticFinder

# Page configuration
st.set_page_config(
    page_title="Semantic Finder",
    page_icon="🔍",
    layout="wide"
)

# Initialize finder
@st.cache_resource
def get_finder():
    db_path = os.getenv("SEMANTIC_FINDER_DB", "semantic_finder.db")
    return SemanticFinder(db_path)

finder = get_finder()

# Main UI
st.title("🔍 Semantic Finder")
st.markdown("*Find semantically similar text in your document collection*")

# Sidebar for indexing
with st.sidebar:
    st.header("📄 Index Documents")
    
    doc_id = st.text_input("Document ID")
    doc_text = st.text_area("Document Text", height=150)
    
    if st.button("Index Document", type="primary"):
        if doc_id and doc_text:
            finder.index(doc_id, doc_text)
            st.success(f"Indexed: {doc_id}")
        else:
            st.error("Please provide both ID and text")
    
    st.divider()
    
    # Stats
    st.header("📊 Statistics")
    st.metric("Total Documents", finder.count())
    
    if st.button("Clear All Documents", type="secondary"):
        finder.clear()
        st.rerun()

# Main search area
st.header("Search")

col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input("Enter your search query", placeholder="Type something to search...")
with col2:
    top_k = st.number_input("Results", min_value=1, max_value=50, value=10)

if query:
    with st.spinner("Searching..."):
        results = finder.search(query, top_k=top_k)
    
    if results:
        st.subheader(f"Found {len(results)} results")
        
        for i, (doc_id, score, text) in enumerate(results, 1):
            with st.container():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**{i}. {doc_id}**")
                    st.write(text)
                with col2:
                    # Color code score
                    if score > 0.8:
                        st.success(f"Score: {score:.3f}")
                    elif score > 0.5:
                        st.warning(f"Score: {score:.3f}")
                    else:
                        st.info(f"Score: {score:.3f}")
                st.divider()
    else:
        st.info("No results found. Try indexing some documents first.")

# Sample data section
st.header("🎯 Quick Start")
with st.expander("Load sample data"):
    if st.button("Load Sample Documents"):
        samples = [
            ("python-intro", "Python is a high-level programming language known for its simplicity and readability."),
            ("js-basics", "JavaScript is the language of the web, running in browsers and on servers with Node.js."),
            ("rust-safety", "Rust provides memory safety without garbage collection through its ownership system."),
            ("go-concurrency", "Go excels at concurrent programming with goroutines and channels."),
            ("ml-overview", "Machine learning enables computers to learn patterns from data without explicit programming."),
            ("docker-containers", "Docker containers package applications with their dependencies for consistent deployment."),
        ]
        finder.index_batch(samples)
        st.success(f"Loaded {len(samples)} sample documents!")
        st.rerun()
