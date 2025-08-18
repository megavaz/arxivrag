# arxivrag

Retrieval-Augmented Generation (RAG) over arXiv (Computer Science) papers, built with FastAPI, Weaviate, and OpenAI via LangChain. The system ingests recent abstracts, retrieves relevant papers with hybrid search (BM25 + vectors), lazily parses full-text sections on-demand, fuses results across multiple query variants, and generates a grounded answer with citations.

## Features

- Hybrid search with Weaviate (vector + BM25)
- Query expansion via prompt set and cross-query fusion (RRF or score-sum)
- Lazy full-text section cache: HTML → LaTeX → PDF fallback; chunking + embedding
- Section-level retrieval restricted to the top-m abstracts
- Grounded answer generation with inline citations like `[arxiv_id:section]`
- JSON `citations` list (abs links) derived from retrieved sources
- Async API with progress reporting and persisted job status/results
- CLI for querying (sync/async) and ingestion scheduling
- Telegram bot with queueing, per-user rate limit (1 in-flight), progress updates
- Cleanup and reset utilities for Weaviate collections

---

## Architecture & Pipeline

High-level flow:

1) Ingest abstracts (daily or on-demand)
- Query arXiv API for `cs.*` (configurable), last N days
- Upsert `Abstract` objects in Weaviate with external vectors
  - Embedded text: `title + "\n\n" + abstract`
  - Metadata: `arxiv_id`, `title`, `authors`, `primary_cat`, `version`, `pdf_url`, `html_url`, `fulltext_ready=false`

2) Query-time pipeline
- Query expansion: run multiple prompts (`application/rewrite_promptset.py`) to produce alternative queries, each emitted as `<question_N>...</question_N>`; deduplicate
- Abstract retrieval: hybrid search for each query variant, then cross-query fusion:
  - Fusion options: `ranked` (RRF) or `relative` (sum of scores)
- Section caching for top-m fused abstracts (on-demand):
  - Fetch and parse sections from arXiv HTML; fallback to LaTeX source or PDF text if needed
  - Filter small fragments, remove References/Appendix, chunk long sections
  - Embed and upsert `Section` objects (ephemeral cache)
  - Mark `Abstract.fulltext_ready=true`
- Section retrieval: hybrid search over `Section` restricted to the top-m abstract IDs; again fuse across query variants; keep top-k chunks

3) Answer generation
- Build a numbered context from top-k chunks and prompt a chat model (`application/prompts/grounded_answer.txt`)
- Model answers free-form with inline citations like `[2508.12345v1:S-3.1]`
- Server computes `citations` as unique `https://arxiv.org/abs/{id}` links from used sources

4) Progress tracking
- Async endpoints return `job_id` immediately, progress events persisted to `jobs/`
- CLI and Telegram bot poll status and display stage/percent

---

## Data Model (Weaviate)

- `Abstract` (persistent)
  - `arxiv_id` (text, with version)
  - `title`, `abstract`, `authors`, `primary_cat`, `version`, `pdf_url`, `html_url`
  - `fulltext_ready` (bool)
  - External vector: embedding of title+abstract

- `Section` (ephemeral cache)
  - `arxiv_id`, `section_path`, `html_anchor`, `text`, `version`, `last_access_ts`
  - External vector: embedding of section text or chunk

---

## Prerequisites

- Python 3.10+
- Weaviate 1.24+ (or Weaviate Cloud Service)
  - Local (Docker) quick start (persistent volume + gRPC enabled):

    ```bash
    docker run -d \
      -p 8080:8080 \
      -p 50051:50051 \
      -v $HOME/weaviate_data:/var/lib/weaviate \
      --name weaviate \
      cr.weaviate.io/semitechnologies/weaviate:1.32.3
    ```

  - Ensure gRPC is exposed on 50051 for the v4 client
- OpenAI API key (for embeddings + chat)

---

## Setup

1) Clone and install

```
pip install -r requirements.txt

# Important: install langchain-weaviate separately
pip install -Uqq langchain-weaviate
```

2) Configure environment (.env)

See `.env.example` and create `.env` in the repo root. Important keys:

- `OPENAI_API_KEY=...`
- `WEAVIATE_URL=http://localhost:8080`
- `WEAVIATE_API_KEY=` (optional if your Weaviate requires auth)
- Ingestion controls (optional): `ARXIV_CATEGORIES`, `ARXIV_INGEST_DAYS`, etc.
- Server: `SERVER_HOST`, `SERVER_PORT`
- Telegram bot (optional): `TELEGRAM_BOT_TOKEN`, `RAG_SERVER_URL`, queue params

3) Start the API server

```
python -m application.server
```

Health check: GET `http://127.0.0.1:8000/health` → `{ "status": "ok" }`

---

## Ingest Abstracts

Run once (or schedule) to populate Weaviate with recent `cs.*` abstracts.

```
python ingest_recent.py --days 3 --categories cs.* --sort updated
```

You can also schedule ingestion periodically:

```
# Every N hours
python schedule_ingest.py --every-hours 12 --run-now

# Daily at HH:MM
python schedule_ingest.py --at 03:15 --run-now
```

---

## Querying the API

Synchronous:

```
python query_api.py "What are recent advancements in flow matching approaches?" \
  --n 30 --m 8 --alpha 0.5 --fusion ranked \
  --section-alpha 0.5 --section-limit 20 --k 8 --cross-fusion ranked --parse html
```

Async with progress polling:

```
python query_api.py "..." --async --progress-interval 1.5
```

The response contains:
- `abstracts`: fused abstract hits
- `top_chunks`: fused section hits (top-k)
- `expanded_queries`: when expansion is enabled
- `answer`: grounded free-form answer
- `citations`: list of abs links (e.g., `https://arxiv.org/abs/2507.23147`)
- `sections_cached`, `processed_abstracts`, `errors` (section caching telemetry)

API endpoints (for integrating other clients):
- `POST /query` → final result (synchronous)
- `POST /query_async` → `{ job_id }`
- `GET /query_status/{job_id}` → status/stage/percent/events
- `GET /query_result/{job_id}` → `{ status, result?, error? }`

Job status and results are also persisted as JSON in `jobs/` for resilience across reloads.

---

## Telegram Bot

The bot queues `/query` requests, provides progress updates, and sends the final answer with citations. Per-user rate limit: one in-flight request (queued or running).

1) Create bot with @BotFather
- `/newbot` → choose name and unique username → copy the token

2) Configure `.env`
- `TELEGRAM_BOT_TOKEN=123456:ABC...`
- `RAG_SERVER_URL=http://127.0.0.1:8000/` (public URL if remote)
- Optionally tweak `BOT_CONCURRENCY`, `BOT_STATUS_POLL_SEC`, and RAG_* params

3) Run the bot

```
python telegram_bot.py
```

4) Use the bot
- `/start` → greeting
- `/query your question here` → enqueues and runs
- `/status` → shows global queue and your current job status/position

Notes
- The bot uses long polling (no webhook required).
- If you increase `BOT_CONCURRENCY`, multiple requests are processed in parallel; queued users see updated positions.

---

## Cleanup & Maintenance

Purge section cache and reset flags:

```
python cleanup_db.py --mode sections
```

Full reset (deletes both collections; destructive):

```
python cleanup_db.py --mode all --yes
```

You can set up a periodic cleanup policy externally (cron) if desired. The pipeline also sets `last_access_ts` for sections; you can extend cleanup to prune older sections by timestamp if needed.

---

## RAG Techniques Employed

- Hybrid retrieval (BM25 + vector) via Weaviate hybrid with configurable alpha and fusion
- Multi-query expansion using a prompt set; XML parsing of `<question_N>` blocks
- Cross-query fusion across variants:
  - `ranked` = Reciprocal Rank Fusion (RRF)
  - `relative` = sum of similarity scores
- Section-level retrieval restricted to top-m abstracts (reduces noise and cost)
- Section parsing heuristics:
  - Primary: arXiv HTML `<section id^='S-'>` and headers
  - Fallbacks: LaTeX tarball parsing; PDF text extraction
  - Filtering: remove References/Appendix and common fluff; chunk by words with overlap
- Grounded answering with explicit citation keys `[arxiv_id:section]` (anchor- or title-based), and independent JSON citations list (abs links)

Batching & Concurrency
- Expansion prompts batched with `ChatOpenAI.batch` (configurable max concurrency)
- Query embeddings batched per phase (`embed_documents(queries)`)
- Section chunk embeddings called in one batch per paper; Weaviate inserts batched
- Weaviate hybrid queries are per-variant (no server-side multi-query bulk API), executed sequentially

---

## Troubleshooting

- `.env` not loaded: ensure you run commands from the repo root; `python-dotenv` is used by the bot; the API uses `pydantic-settings` with `.env` by default
- Weaviate client errors: confirm `WEAVIATE_URL` and that gRPC is exposed on 50051 (default)
- OpenAI errors (rate limits): reduce `n`, `m`, or prompt expansion; try again later
- Section parsing errors: HTML sometimes missing; LaTeX/PDF fallbacks attempt recovery
- Async 404 status: resolved via persisted job store in `jobs/` (ensure the process can write to this folder)

---

## Repository Layout

- `application/`
  - `server.py`: FastAPI app and endpoints (sync + async with progress)
  - `settings.py`: configuration via `.env`
  - `ingest_abstracts.py`: arXiv ingestion job
  - `query_pipeline.py`: retrieval, expansion, section caching, fusion
  - `arxiv_api.py`: arXiv feed helpers
  - `latex_parser.py`, `pdf_parser.py`: section parsing fallbacks
  - `embeddings.py`: LangChain OpenAI embeddings helper
  - `weaviate_client.py`, `weaviate_schema.py`: client and schema management
  - `rewrite_promptset.py`: prompt list for query expansion
  - `prompts/grounded_answer.txt`: answer-generation template
  - `job_store.py`: persisted job status/result JSON
- `ingest_recent.py`, `schedule_ingest.py`: CLI utilities
- `query_api.py`: CLI client (sync/async with progress)
- `cleanup_db.py`: DB cleanup utilities
- `telegram_bot.py`: Telegram bot (queue, per-user rate limit, progress)
- `jobs/`: persisted job status/result JSON files

---

## Security & Notes

- Keep your `OPENAI_API_KEY` and `TELEGRAM_BOT_TOKEN` secret; do not commit `.env`
- Consider rate-limiting user access via the bot if exposing broadly
- For production, deploy the API with a proper ASGI server and reverse proxy; secure Weaviate
