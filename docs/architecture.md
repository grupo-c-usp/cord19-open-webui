# Architecture Overview

The Cord-19 GenAI project follows a microservices architecture optimized for RAG workflows.

## System Components

1. **Open WebUI:**
   - The user interface for interacting with the AI.
   - Orchestrates requests to the Pipelines backend.
2. **Pipelines (This Project):**
   - A Python-based middleware that implements the RAG logic.
   - Handles query optimization, retrieval, and final response generation.
3. **Databricks Vector Search:**
   - Stores the Cord-19 dataset embeddings.
   - Provides semantic and hybrid search capabilities.
4. **Ollama:**
   - Serves local models for both embeddings (`all-minilm`) and generation (`llama3.1`).

## Request Flow

1. **Query Optimization:** The user's question is rewritten using HyDE to include scientific keywords.
2. **Retrieval:** The optimized query is sent to Databricks Vector Search.
3. **Reranking:** (Optional) Top results are reranked for better relevance.
4. **Augmentation:** Retrieved context and conversation history are formatted into a scientific prompt.
5. **Generation:** The final prompt is sent to Ollama for the response.
