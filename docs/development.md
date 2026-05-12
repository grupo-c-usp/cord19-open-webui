# Development Guidelines

## Project Structure

- `app/pipelines/`: Contains the pipeline implementations.
- `app/pipelines/databricks_rag.py`: The main RAG logic.
- `scripts/`: Utility scripts (e.g., requirements generation).
- `tests/`: Unit and integration tests.

## Pipeline Conventions

### The Pipeline Class
Each pipeline must be a Python class that Open WebUI can discover. Key methods:
- `pipe(user_message, messages, body, **kwargs)`: The main entry point. Handles query optimization, context retrieval, and generation.
- `on_startup()` / `on_shutdown()`: Lifecycle hooks for initialization and cleanup.

### Valves
Valves are configuration parameters exposed in the Open WebUI.
- Defined as a nested `Valves` class inheriting from `pydantic.BaseModel`.
- Must include `description` and `default` (prefer `os.getenv`).

## Testing

### Unit Tests
- Located in `tests/unit/`.
- Use `pytest` and `MagicMock` to isolate logic from Databricks and Ollama.
- Run with: `poetry run pytest tests/unit/`

### Smoke Tests
- Located in `tests/smoke/e2e_test.py`.
- Performs a live test of the entire pipeline (requires actual credentials).
- Run with: `poetry run python tests/smoke/e2e_test.py`

## Linting

The project uses `flake8` for linting.
- Configuration: `.flake8` (Max line length: 120).
- Run with: `poetry run flake8 .`

## Managing Dependencies

1. Add a new package: `poetry add <package-name>`
2. Update the Docker requirements: `poetry run task requirements`
3. Commit both `pyproject.toml` and `poetry.lock`.

