# System Architecture & Technical Specifications
## Enterprise Supply Chain Intelligence RAG System

---

## 1. High-Level Architectural Diagram

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                            ENTERPRISE FRONTEND                              │
│                             (frontend/app.py)                               │
│  - Streamlit Dark Dashboard                                                 │
│  - Real-Time System Health (ChromaDB status, active provider, chunk count)  │
│  - Conversational Multi-Turn Chat UI                                        │
│  - Grounded Citation Cards (Source document, page number, relevance score)  │
│  - Raw Evidence Inspection Drawer                                           │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ HTTP POST /api/v1/query (JSON)
                                       │ HTTP GET  /api/v1/health
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FASTAPI BACKEND                                │
│                             (backend/main.py)                               │
│  - Application Lifespan & Config Management (backend/config.py)             │
│  - Request / Response Schema Validation (backend/api/schemas.py)            │
│  - Versioned API Routing (/api/v1/query, /api/v1/health)                    │
│  - 1MB Payload Size Limiting Middleware                                     │
│  - Granular Sub-system Latency Measurement (Instrumentation)                │
│  - Traceback & Server Error Sanitization                                    │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                                 RAG ENGINE                                  │
│                                (rag_engine/)                                │
│                                                                             │
│  1. Query Pre-Processing & Contextualization (retrieval.py)                 │
│     ├── Dynamic Anaphora Resolution ("How much was it?" -> entity spend)    │
│     └── Multi-Query Semantic Domain Expansion                               │
│                                                                             │
│  2. Dense Vector Retrieval (sentence-transformers/all-MiniLM-L6-v2)         │
│     ├── 384-dimensional dense vectors with L2 normalization                 │
│     └── ChromaDB Persistent Client (chroma_db/ - 22 Chunks)                 │
│                                                                             │
│  3. Neural Reranking (reranking.py)                                         │
│     ├── CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2)                 │
│     └── 75/25 Primary/Expanded Query Weighted Scoring & Deduplication       │
│                                                                             │
│  4. Grounded Generation Pipeline (generation.py)                            │
│     ├── Tier 1 (Primary): OpenAI API (gpt-4o-mini)                          │
│     ├── Tier 2 (Secondary Fallback): Google GenAI (gemini-2.5-flash)        │
│     └── Tier 3 (Offline Fallback): Deterministic Engine (grounding.py)      │
│                                                                             │
│  5. Citation Cross-Validation & Grounding Verification (citations.py)       │
│     └── Automated mapping of claims to retrieved source chunks & pages      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Component Breakdown

### 2.1 Backend Subsystem (`backend/`)
- **`backend/main.py`**: Initializes the FastAPI application, CORS middleware, 1MB maximum payload size limiter, global error handlers with traceback sanitization, and includes versioned API routers.
- **`backend/config.py`**: Centralized configuration management using `pydantic_settings.BaseSettings` reading from `.env`.
- **`backend/api/routes.py`**: Defines endpoints:
  - `GET /health` and `GET /api/v1/health`: Returns service health, ChromaDB connection status, chunk count (22), and active model.
  - `POST /api/v1/query`: Accepts `QueryRequest` (question + optional history), triggers RAG pipeline, and returns `QueryResponse` with structured citations, latency metrics, and groundedness stats.
- **`backend/api/schemas.py`**: Pydantic schemas validating query inputs, history turns, source objects, citation validation objects, and latency breakdowns.

### 2.2 Frontend Subsystem (`frontend/`)
- **`frontend/app.py`**: Enterprise Streamlit user interface featuring a real-time system health sidebar, chat message history, expandable citation cards, groundedness badges, and latency metrics.
- **`frontend/api_client.py`**: Encapsulated HTTP client handling requests to FastAPI backend with connection timeout handling and graceful fallback error messaging.

### 2.3 RAG Engine Subsystem (`rag_engine/`)
- **`rag_engine/__init__.py`**: Unified entrypoint exposing `ask_gemini(question, history)`.
- **`rag_engine/config.py`**: RAG hyperparameters (similarity thresholds, model identifiers, chunk limits, timeouts).
- **`rag_engine/retrieval.py`**: Implements `contextualize_query()` for dynamic anaphora resolution and `create_queries()` for domain expansion, querying ChromaDB over `all-MiniLM-L6-v2` dense vectors.
- **`rag_engine/reranking.py`**: Neural reranker using `cross-encoder/ms-marco-MiniLM-L-6-v2` scoring `[query, document]` pairs.
- **`rag_engine/generation.py`**: Multi-tier generation controller routing between OpenAI `gpt-4o-mini`, Gemini `gemini-2.5-flash`, and local deterministic fallback.
- **`rag_engine/openai_provider.py`**: OpenAI client wrapper enforcing strict grounded system prompts and prompt injection defense.
- **`rag_engine/grounding.py`**: Deterministic rule-based extraction engine for offline operation and API fallback.
- **`rag_engine/citations.py`**: Validates generated citations against retrieved document evidence and calculates groundedness ratios.

---

## 3. Data Flow & Latency Budget

```text
Step 1: User Request Ingestion        (< 5 ms)
Step 2: Conversational Rewriting      (< 5 ms)
Step 3: Multi-Query Embedding Search  (~ 1000 - 1500 ms)
Step 4: CrossEncoder Neural Rerank    (~ 500 - 800 ms)
Step 5: LLM / Fallback Generation     (~ 500 - 2000 ms LLM, < 10 ms Fallback)
Step 6: Citation Validation           (< 5 ms)
--------------------------------------------------
Total End-to-End Latency Target       < 3500 ms
```

---

## 4. Multi-Tier Provider Resilience Matrix

```text
                     ┌──────────────────────────┐
                     │   User Question Input    │
                     └─────────────┬────────────┘
                                   ▼
                     ┌──────────────────────────┐
                     │   Try OpenAI API Tier    │
                     │       (gpt-4o-mini)      │
                     └──────┬────────────┬──────┘
                   Success  │            │ Quota / Auth Error
                            ▼            ▼
                     ┌───────────┐ ┌──────────────────────────┐
                     │  Return   │ │    Try Gemini API Tier   │
                     │  Answer   │ │    (gemini-2.5-flash)    │
                     └───────────┘ └──────┬────────────┬──────┘
                                  Success │            │ Not Configured / Error
                                          ▼            ▼
                                   ┌───────────┐ ┌──────────────────────────┐
                                   │  Return   │ │ Deterministic Fallback   │
                                   │  Answer   │ │  (rag_engine/grounding)  │
                                   └───────────┘ └─────────────┬────────────┘
                                                               ▼
                                                        ┌───────────┐
                                                        │  Return   │
                                                        │  Answer   │
                                                        └───────────┘
```
