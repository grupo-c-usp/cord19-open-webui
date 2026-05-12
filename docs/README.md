# Cord-19 GenAI Pipeline Documentation

Welcome to the documentation for the Cord-19 GenAI Pipeline. This project provides a specialized RAG (Retrieval-Augmented Generation) backend for COVID-19 research data.

## Table of Contents

1. [Architecture Overview](architecture.md)
   - High-level system design and component interaction.
2. [Setup Guide](setup.md)
   - Prerequisites, environment configuration, and running the stack.
3. [Development Guidelines](development.md)
   - Coding standards, managing dependencies, and pipeline customization.

## Key Features

- **Databricks Vector Search Integration:** Efficient retrieval of scientific literature.
- **Ollama Local LLMs:** On-premise generation for privacy and cost efficiency.
- **Advanced RAG Techniques:**
  - **HyDE (Hypothetical Document Embeddings):** Query optimization for better retrieval.
  - **Reranking:** Quality improvement using Databricks Reranker.
  - **Context-Aware Summarization:** History management to optimize context window usage.
