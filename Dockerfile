FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Install the package
RUN pip install -e .

# Create data directory
RUN mkdir -p /data
ENV SEMANTIC_FINDER_DB=/data/semantic_finder.db

# Expose ports for API and Streamlit
EXPOSE 5000 8501

# Default command runs the API
CMD ["python", "-m", "semantic_finder.api"]
