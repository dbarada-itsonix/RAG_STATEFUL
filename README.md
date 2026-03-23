
# RAG_STATEFUL — Stateful Retrieval-Augmented Generation

Lightweight stateful RAG service that combines a vector store (Milvus), a simple LLM wrapper, and a persisted session memory (SQLAlchemy). Designed as a minimal, extensible starting point for building conversational assistants with hybrid memory (recent raw turns + periodic summaries) and a condense-question style query rewrite.

## Features
- Persisted sessions and messages (SQLAlchemy — default: SQLite)
- Vector storage with Milvus (pymilvus)
- Ingestion pipeline: load → chunk → embed → store
- Hybrid memory: keep last N raw turns + rolling summary
- Condense-question flow (LlamaIndex-style) for query rewriting
- FastAPI endpoints for ingestion and conversational queries

## Quickstart

1. Create and activate a Python virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: Some environments (system-managed Python) may require using a virtualenv or adding `--break-system-packages` when installing. If you plan to enable the LlamaIndex helpers, install them inside the venv.

2. Configure environment variables by copying `.env` and editing values as needed:

```bash
cp .env.example .env
# edit .env to set OPENAI_API_KEY, DATABASE_URL, MILVUS settings, etc.
```

3. Start the API server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8002
```

## Docker & Ingestion

If you run Milvus and its dependencies with Docker (see `docker-compose.yaml`), follow these steps to bring services up and ingest files from the `data/` folder:

1. Start Milvus and dependencies (skip this step if Milvus is already running from another project on `localhost:19530`):

```bash
docker compose up -d
```

> **Note:** The `docker-compose.yaml` in this project uses container names `rag-stateful-etcd/minio/milvus` and exposes Milvus on host port `19531` to avoid conflicts with other running Milvus instances. If you want this project to connect to an already-running Milvus (e.g. from another project on port `19530`), just skip the `docker compose` step — the `.env` already points to `localhost:19530`.

2. Verify containers are healthy (optional):

```bash
docker compose ps
```

3. Start the FastAPI app (in a virtualenv on the host):

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8002
```

4. Ingest all files from the `data/` folder. This POSTs to the `/api/v1/ingest` endpoint which loads, chunks, embeds and inserts into Milvus:

```bash
curl -s -X POST "http://localhost:8002/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{"force_reingest": false}' | jq .
```

You can also run the included `scripts/example_requests.sh` which demonstrates a single ingest + query flow.

## Important Endpoints
- `POST /api/v1/ingest` — Run ingestion for a document source (loader + chunking + embed + insert)
- `POST /api/v1/query` — Submit a user message; runs condense→retrieve→generate flow and persists session
- `GET /api/v1/sessions` — List sessions (filter by `?user_id=`)
- `GET /api/v1/health` — Health check

Reusing a session ID
--------------------

The API returns a `session_id` with each query response. To continue a conversation in the same session, include that `session_id` field in subsequent `POST /api/v1/query` requests. Example:

Get a new session (server returns `session_id` in the JSON response):

```bash
curl -s -X POST "http://localhost:8002/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, what's in the docs?", "user_id": "default"}' | jq .
```

Use the returned `session_id` for follow-ups to keep the same conversation context:

```bash
curl -s -X POST "http://localhost:8002/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"message": "Can you summarise that?", "session_id": "<PASTE_SESSION_ID_HERE>", "user_id": "default"}' | jq .
```

## Configuration
- Core settings live in `core/config.py` and are loaded from `.env`.
- Database models are in `database/models.py` and SQL engine/session handling is in `database/connection.py`.
- The vector store adapter is `database/vector_store.py` (Milvus).

## Development Notes
- The project uses a hybrid memory strategy: recent raw turns (configurable window) are kept verbatim for context; a running summary is updated only after a configurable number of exchanges to keep context concise.
- The condense-question style rewriter relies on optional helpers (LlamaIndex/OpenAI wrappers). If you don't need that feature, the pipeline can be adjusted to use a simpler rewrite or skip rewriting.
- Milvus must be running and reachable if you plan to use the vector retrieval functionality.

## Troubleshooting
- If `pip install` fails with "externally-managed-environment", create and use a virtual environment before installing dependencies.
- If Milvus connectivity fails, check host/port and collection settings in `.env` and ensure Milvus server is running.

## Tests & Validation
- There are no automated tests included by default. To validate end-to-end: start Milvus, ingest sample documents, then call `/query` and inspect session persistence and vector search results.

## Contributing
- This repository is scaffolded for iterative improvements. To add features, follow the existing architecture: `ingestion/` for loaders, `llm/` for model wrappers, `retrieval/` for retrievers, and `session/` for memory strategies.



## Examples

Below are quick curl examples for common flows and a small script you can run locally.

1) Ingest example (POST /api/v1/ingest)

```bash
curl -X POST "http://localhost:8002/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{"force_reingest": false}'
```

2) Query example (POST /api/v1/query)

```bash
curl -X POST "http://localhost:8002/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the key points from the uploaded docs.", "user_id": "default"}'
```

3) Example script

Save the following as `scripts/example_requests.sh`, make it executable, and run it.

```bash
#!/usr/bin/env bash
# Example requests for local testing
BASE=http://localhost:8002

echo "Running ingest request..."
curl -s -X POST "$BASE/ingest" \
	-H "Content-Type: application/json" \
	-d '{"source":"filesystem","path":"data/sample.txt","collection":"default"}' | jq .

echo "\nRunning query request..."
curl -s -X POST "$BASE/query" \
	-H "Content-Type: application/json" \
	-d '{"session_id":"auto","message":"What are the main takeaways?"}' | jq .
```

Note: See [app/routes.py](app/routes.py) for exact request schemas. All routes are under the `/api/v1/` prefix.
