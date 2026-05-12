# Setup Guide

Follow these steps to get the project running locally.

## Prerequisites

- **Python 3.10+** and **Poetry**
- **Docker** and **Docker Compose**
- **NVIDIA GPU** (Optional, but highly recommended for Ollama performance)
- **Databricks Account:** With an active Vector Search index.

## Environment Configuration

Create a `.env` file in the root directory:

```env
# Databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.net
DATABRICKS_INDEX=catalog.schema.index_name
DATABRICKS_CLIENT_ID=your-client-id
DATABRICKS_CLIENT_SECRET=your-client-secret

# Ollama
OLLAMA_BASE_URL=http://ollama:11434
```

## Running the Stack

1. **Generate requirements:**
   ```bash
   poetry run task requirements
   ```
2. **Start Docker Compose:**
   ```bash
   docker-compose up -d
   ```
3. **Access the UI:**
   Open `http://localhost:3000` in your browser.

## Local Development

If you want to run the pipeline logic outside of Docker:
1. Install dependencies: `poetry install`
2. Run tests: `poetry run pytest`
