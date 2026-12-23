# AI Shopping Agent

A shopping assistant for a fashion store: it gives product advice, answers policy questions using RAG, creates orders and helps with payment.
Built with LangGraph, FastAPI, PostgreSQL and ChromaDB. It runs on OpenAI, Gemini, Claude or Ollama just by changing `.env`.

## Quick start

Requires Python 3.10 or later. The commands below use PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

On Linux/macOS: `source .venv/bin/activate` and `cp .env.example .env`.

### 1. Configure the LLM in `.env`

| To use | Configuration |
|---|---|
| OpenAI | `LLM_MODE=api`, `API_PROVIDER=openai`, `OPENAI_API_KEY=...` |
| Gemini | `LLM_MODE=api`, `API_PROVIDER=gemini`, `GOOGLE_API_KEY=...` |
| Claude | `LLM_MODE=api`, `API_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` |
| Ollama | `LLM_MODE=ollama`, `OLLAMA_MODEL=qwen3:8b` |

For Ollama, install it from https://ollama.com and then pull a model:

```powershell
ollama pull qwen3:8b
```

Choose a model that supports **tool calling** (Qwen 3, Llama 3.1 or later, ...). Models under 7B often call tools unreliably.

### 2. Start PostgreSQL

Pick one of two options. With Docker:

```powershell
docker compose up -d postgres
```

Without Docker (uses the PostgreSQL 16 bundled in a pip package, for development only):

```powershell
python -m scripts.dev_postgres start
```

Stop it with `python -m scripts.dev_postgres stop`.

### 3. Seed the data and ingest into RAG

```powershell
python -m app.database.seed
python -m app.rag.pipeline ingest
```

`seed` refuses to run if data already exists. `--reset` **deletes all of the application's tables** and recreates them. The first `ingest` downloads an embedding model of about 220MB.

### 4. Run

```powershell
uvicorn app.main:app --port 8000
```

- Chat UI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Check the LLM, database and vector store configuration: http://localhost:8000/api/health

### Run everything with Docker

```powershell
docker compose up --build
```

On first start, the container seeds and ingests automatically. Variants:

- With Ollama: `docker compose --profile ollama up --build`, then `docker compose exec ollama ollama pull qwen3:8b`.
- GPU server: add `-f docker-compose.yml -f docker-compose.gpu.yml` and `--profile ollama`.
- Ollama already running on the host: set `DOCKER_OLLAMA_URL=http://host.docker.internal:11434` in `.env`.

## Architecture

| Component | Role |
|---|---|
| Router | Classifies requests (one message can have several types), rewrites the question so it has full context, records size, budget and style |
| Shopping | Product search and advice, outfit matching, stock, promotions |
| RAG | Policies, guides, FAQ |
| Order | Cart, delivery details, creating, looking up and cancelling orders |
| Payment | Creates payment requests, checks transaction status |
| Response | Merges results when several agents are involved; with a single agent, keeps its answer as is |

**Memory.** State is checkpointed to PostgreSQL after every step, so restarting the server does not lose conversations or requests awaiting confirmation.
At the start of each turn, the cart and orders are reloaded from the database instead of relying on chat history.

**Human-in-the-loop.** `place_order`, `cancel_order` and `create_payment` always stop at the `approval` node. Only the exact version the customer approved is executed:
if the price, stock or address changes in the meantime, the system asks for confirmation again. The tools also check this themselves, so a direct call from the LLM is still rejected.

**Dynamic data and RAG.** Prices, stock, promotions and order status are not kept in the vector store. Product search filters with SQL first; hybrid search only ranks the results.

### LLM Factory

[`app/llm/factory.py`](app/llm/factory.py) is the only place where the LLM is initialized:

```python
get_llm()                          # from .env
get_llm("ollama", "llama3.1:8b")   # override
```

Every provider returns the same `BaseChatModel` interface. To add a provider, write an initializer function and register it in `API_PROVIDERS`.

### RAG

`ingestion` (database + Markdown) → `chunking` (by heading) → `embedding` → Chroma → vector + BM25 retrieval, fused with RRF → rerank (optional) → LLM.

```powershell
# The query is Vietnamese for "can sleepwear be exchanged"
python -m app.rag.pipeline search "đồ ngủ có đổi được không"
python -m scripts.eval_rag
```

The evaluation set has 22 questions, including some typed without Vietnamese diacritics: hit@5 = 100%, hit@1 = 73%. These questions were written by hand and also used for tuning, so add real customer questions.

After editing documents in `data/documents/guides` or data in the database, run `ingest` again (only changed parts are embedded) and restart the server.
The exception is `data/documents/policies`, which is loaded into the `store_policies` table during seeding; after that, the table is the source of truth.

### Orders and payments

1. The customer confirms: an `awaiting_payment` order and an invoice are created, and the items are held for `ORDER_PAYMENT_TTL_MINUTES` minutes. After that, the order is cancelled automatically and the stock is released.
2. The customer confirms the payment method: a `Pending` transaction and a payment link are created.
3. The payment gateway calls a signed webhook: the signature and amount are verified, and only then is the order moved to `paid`, stock deducted, a shipment created and a message posted in the chat.

The agent has no tool that can mark an order as paid. A repeated webhook is processed only once. Money that arrives after an order was cancelled, or is paid twice, is marked `needs_refund`.

| `PAYMENT_GATEWAY` | Description |
|---|---|
| `mock` | Simulated page at `/sandbox/pay/...`, blocked when `APP_ENV=production` |
| `vnpay` | VNPay 2.1.0. Requires `VNPAY_TMN_CODE`, `VNPAY_HASH_SECRET`, a public `PUBLIC_BASE_URL` and IPN registration for `<PUBLIC_BASE_URL>/api/payments/webhook/vnpay` |

For other gateways (MoMo, PayOS, Stripe, ...), subclass `PaymentGateway` in [`app/services/gateways.py`](app/services/gateways.py) and add a webhook route.

## Main API

| Endpoint | Function |
|---|---|
| `POST /api/conversations` | Create a conversation |
| `POST /api/chat` | Send a message |
| `POST /api/chat/confirm` | Approve or reject the pending action |
| `GET /api/conversations/{id}/messages` | History and new notifications |
| `GET /api/conversations/{id}/cart` | Cart |
| `GET /api/products`, `/api/products/{id}` | Search and view products |

## Testing

```powershell
pytest
```

The tests spin up a temporary PostgreSQL instance and use a scripted LLM, so no API key is needed. Coverage: sample data, the LLM factory, RAG, the cart, overselling under concurrent purchases, forged or repeated webhooks, and the whole workflow over HTTP.
To use an existing server, set `TEST_DATABASE_URL` (the database name must contain `test`, and its data will be deleted).

## Project structure

```text
app/
  agents/      prompts and tool sets for each agent
  graph/       LangGraph state, nodes, workflow
  llm/         configuration and factory
  rag/         ingestion, chunking, embedding, retriever, pipeline
  database/    models, connection, repositories (read queries), seed
  services/    business logic: orders, payments, payment gateways, chat sessions
  tools/       thin layer connecting the LLM to services
  api/         REST API and HTML pages
  schemas/     input/output data types
  static/      chat UI
data/          store documents and source data for seeding
scripts/       PostgreSQL without Docker, RAG evaluation
tests/
```

## Before going to production

- **Customer login:** each conversation is currently an anonymous guest, and the random conversation ID is the only access key.
- **Rate limiting** on `/api/chat` to prevent abuse of LLM costs.
- **Refunds:** `needs_refund` transactions need manual handling; the gateway's refund API is not called yet.
- **Schema changes:** add Alembic; the app currently only creates missing tables and does not alter existing ones.
- **Multiple workers:** use a Chroma server (`CHROMA_HOST`) and set a fixed `PAYMENT_WEBHOOK_SECRET`.
