# E-commerce AI Support

A local portfolio project with two independent applications: a storefront with embedded AI support, and a public workspace where a human operator handles tickets and live conversations. Customers stay on the storefront throughout their support experience.

Phase 1 is implemented and verified locally: **124 tests passed**, with one optional database-role test skipped. Start with the [demo guide](docs/demo-guide.md), [verification results](docs/verification.md), [module map](MODULES.md), and [API contracts](docs/api-contracts.md). Earlier module notes describe historical checkpoints.

## Included functionality

- A catalog of 30 products across eight categories, product reviews, seller ratings, customer selection, and customer-scoped shopping bags.
- Fictional checkout using saved dummy addresses/payment methods, persisted orders, purchase-time snapshots, shipments, and refund records. No money is collected.
- An embedded assistant with four tools: view order details, retrieve policy documents, create a support ticket, and connect to human support.
- Automatic tickets for verified missed delivery/refund promises, case deduplication, brief delivery-dispute/missing-item checks, and Wait/Connect choices.
- A public support queue with manual claims, one live conversation at a time, asynchronous updates, resolution/reopening, and in-app notifications.
- Versioned policy retrieval, source citations, LangGraph checkpoints, and saved AI execution traces. Unsupported questions acknowledge missing evidence.

## Architecture and stack

```mermaid
flowchart LR
    Customer[Storefront + embedded chat] --> Commerce[E-commerce FastAPI :8000]
    Commerce --> Graph[LangGraph + LangChain Google adapter]
    Graph --> Google[Google-hosted language model]
    Commerce --> CommerceDB[(PostgreSQL commerce schema)]
    Commerce -->|HTTP API| Support[Support FastAPI :8001]
    Operator[Public support workspace] --> Support
    Support --> SupportDB[(PostgreSQL support schema)]
    Support -->|Read customer/order context| Commerce
```

Both frontends use HTML, CSS, and JavaScript ES modules served by their own FastAPI backend. There is no Node build step. Python 3.13, uv, FastAPI, SQLAlchemy, Alembic, psycopg, LangChain, and LangGraph provide the backend stack. Applications communicate through HTTP rather than importing each other's code or querying each other's tables.

Initial RAG uses PostgreSQL's indexed English full-text search over versioned Markdown policy sections. It requires no Chroma, pgvector, embeddings, or separate vector service. This is lexical retrieval; semantic retrieval can be evaluated later behind the same document tool. Sources live in [ecommerce/data/policies](ecommerce/data/policies).

The Google-hosted model defaults to `gemma-4-31b-it`, configurable through `ECOMMERCE_LLM_MODEL`. Direct planner and grounded-answer calls have succeeded. The LangChain adapter validates JSON plans/answers. The model interprets each message in context: social messages receive a direct reply and end the graph without business tools; substantive requests enter the bounded evidence → support rules → answer workflow. Backend dispatch validates allowed tool operations. This does not assume provider-native function calling. Live runs also encountered intermittent Google `500 INTERNAL` responses; saved-message/human-choice recovery works, but uniformly successful live AI answers are not claimed. All AI replies, including greetings, now require model availability; quotas remain account-specific.

## Local setup

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.9+, and PostgreSQL. Local Windows PostgreSQL is the current development choice; Supabase is a later hosting option. Run commands from the repository root.

```powershell
uv sync --locked --all-packages
```

Create `ecommerce_rag` in pgAdmin if it does not exist. Preserve existing environment files and credentials. On a fresh checkout, create `ecommerce/backend/.env` and `support/backend/.env` using these fields. Both are ignored by Git; enter passwords/API keys locally, never in command arguments or source control.

E-commerce environment:

```dotenv
ECOMMERCE_ENVIRONMENT=development
ECOMMERCE_DB_HOST=127.0.0.1
ECOMMERCE_DB_PORT=5432
ECOMMERCE_DB_NAME=ecommerce_rag
ECOMMERCE_DB_USER=postgres
ECOMMERCE_DB_PASSWORD="your-local-postgres-password"
ECOMMERCE_SUPPORT_API_URL=http://127.0.0.1:8001
GOOGLE_API_KEY="your-google-api-key"
ECOMMERCE_LLM_MODEL=gemma-4-31b-it
```

Support environment:

```dotenv
SUPPORT_ENVIRONMENT=development
SUPPORT_DB_HOST=127.0.0.1
SUPPORT_DB_PORT=5432
SUPPORT_DB_NAME=ecommerce_rag
SUPPORT_DB_USER=postgres
SUPPORT_DB_PASSWORD="your-local-postgres-password"
SUPPORT_COMMERCE_API_URL=http://127.0.0.1:8000
SUPPORT_LIVE_WAIT_SECONDS=180
SUPPORT_TICKET_RESPONSE_HOURS=24
```

Use your existing database user if it differs. Both applications can share a database while owning separate schemas. The model key belongs only to e-commerce. The scripts load each application's own file and do not create roles or reset data.

Apply both schemas, seed fictional data, and prepare policy/checkpoint storage explicitly:

```powershell
uv run --locked --all-packages python scripts/setup_demo.py
```

This runs `ecommerce-db upgrade`, `support-db upgrade`, both `seed` commands, then `ecommerce-db knowledge`. Repeating it preserves existing records and source history. It makes no model API call. Normal server startup never migrates or seeds.

## Run

```powershell
uv run --locked --all-packages python scripts/run_demo.py
```

- [Storefront and customer chat](http://127.0.0.1:8000/).
- [Human support workspace](http://127.0.0.1:8001/).
- API docs: [e-commerce](http://127.0.0.1:8000/docs) and [support](http://127.0.0.1:8001/docs).

The launcher checks both ports before starting. Ctrl+C stops only its own two server processes, leaving PostgreSQL and unrelated programs alone. If ports are occupied, stop your old servers or choose alternatives:

```powershell
uv run --locked --all-packages python scripts/run_demo.py --commerce-port 8100 --support-port 8101
```

Alternate ports update both backend-to-backend URLs only in child-process environments; saved files are untouched. To run independently, use separate terminals:

```powershell
uv run --locked --env-file ecommerce/backend/.env --package ecommerce-api uvicorn ecommerce_api.main:app --host 127.0.0.1 --port 8000
uv run --locked --env-file support/backend/.env --package support-api uvicorn support_api.main:app --host 127.0.0.1 --port 8001
```

Both APIs expose `/api/v1` for service information, `/api/v1/health` for liveness, and `/api/v1/ready` for their own database/migration readiness. Health does not verify the model or peer application. Browsing/checkout works without a model key; model-dependent support answers require available Google API quota.

## Logs and Gemini responses

Restart the APIs after updating the code. Application logs appear as JSON lines in the terminal and in `logs/ecommerce.log` and `logs/support.log` when launched from the repository root. Each file rotates at 5 MB, keeping three backups. The `logs/` directory is ignored by Git.

Watch Gemini calls and AI turns live in PowerShell:

```powershell
Get-Content logs/ecommerce.log -Tail 50 -Wait
```

Gemini calls emit `gemini.request_started`, `gemini.response_received`, and `gemini.response_validated`, or `gemini.request_failed`. Records include the model, operation (`Analysis` or `GroundedAnswer`), call ID, duration, token usage, and finish/block reasons when supplied. `response_text` shows the provider's text before JSON validation, including invalid output, with a default 8,000-character limit. Provider failures include a redacted error message and a safe error category. `ai.model_fallback` explains when the assistant switches to its saved-message/human-support response. Greetings and deterministic answers can complete without calling Gemini.

Response text is logged by default in development and disabled in test/production. Override this in `ecommerce/backend/.env` with `ECOMMERCE_LLM_LOG_RESPONSES=true` or `false`; adjust the text limit with `ECOMMERCE_LLM_LOG_RESPONSE_MAX_CHARS`. Responses can contain customer information. Configured API keys/database passwords and common credential URL parameters are redacted; request bodies, prompts, and query strings are omitted from application request logs.

Both backends accept and return `X-Request-ID` (1–64 letters, digits, underscores, or hyphens; invalid values get a generated ID). This ID is included in application logs and forwarded between backends. HTTP records include the route template, status, and duration. AI turn records also include conversation/message/run IDs, tool names, and completion status. Uvicorn retains its own server/access logging.

Use `ECOMMERCE_LOG_LEVEL` / `SUPPORT_LOG_LEVEL` to control verbosity and `ECOMMERCE_LOG_FILE` / `SUPPORT_LOG_FILE` to change file paths. An empty file setting enables terminal-only logging. Each service also supports `*_LOG_MAX_BYTES` and `*_LOG_BACKUP_COUNT`; see its `.env.example`. Keep one server process per log file with the built-in rotating handler.

## Verify

```powershell
uv run --locked --all-packages pytest -W error
uv run --locked --all-packages --env-file ecommerce/backend/.env --env-file support/backend/.env pytest --postgres -W error
uv run --locked --all-packages ruff check .
uv run --locked --all-packages ruff format --check .
```

The default suite skips opt-in PostgreSQL integration tests. PostgreSQL tests expect migrated/seeded schemas and use rollback-isolated fixtures. Support tests additionally create/drop their own temporary test schema, requiring schema DDL permissions without changing live support records. Workflow tests use controlled model responses; live provider/browser verification is reported separately. An optional restricted-role check is skipped when that role is unconfigured. Final measured results are recorded in [MODULES.md](MODULES.md).

## Code map

```text
ecommerce/
  frontend/                  storefront, bag, orders, chat, notifications
  data/policies/             authored fictional policy corpus
  backend/
    src/ecommerce_api/
      commerce/              catalog, checkout, snapshots, source data
      knowledge/             source versions, section chunks, lexical search
      ai/                    model, graph, four tools, checkpoints, traces
      support_client.py      HTTP boundary to support
    migrations/              commerce-owned schema revisions
    tests/
support/
  frontend/                  public operator workspace
  backend/
    src/support_api/         conversations, tickets, live handoffs, notifications
    migrations/              support-owned schema revisions
    tests/
scripts/                     explicit setup and two-server launcher
docs/                        planning history, API contract, demo guide
```

## Scope and later work

The customer dropdown and public operator page intentionally omit authentication. Dummy payment details are display data. The assistant cannot issue refunds, cancel orders, change shipments, or authorize replacements. Updates remain inside the software; no actual calls, SMS, or email.

One conversation covers one order and one issue. The server locks customer input during waiting/follow-up, persists a default three-minute timeout, and keeps the case for later updates. Live chat has one global operator slot. Polling reads saved state without invoking the model.

Product discovery/review analysis, semantic retrieval, authentication, real payments/carriers, production deployment, and Supabase data transfer are future work. Product attributes, reviews, and seller ratings already prepare the next product-understanding phase.
