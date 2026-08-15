# Enterprise Supply Chain Intelligence RAG System

An enterprise-grade Retrieval-Augmented Generation (RAG) system engineered for querying and analyzing complex supply-chain operational reviews and procurement policy handbooks. Features grounded multi-tier generation (OpenAI `gpt-4o-mini` primary with optional Gemini `gemini-2.5-flash` fallback and deterministic local grounded fallback), CrossEncoder reranking, automated citation cross-validation, conversational context resolution, and comprehensive quantitative evaluation.

---

## 1. Project Overview

The **Enterprise Supply Chain Intelligence RAG System** provides corporate procurement teams, supply chain directors, and compliance officers with verified, evidence-backed answers extracted directly from authoritative corporate PDF documentation:
1. `Meridian_Procurement_Policy_Handbook_v4.2.pdf` (Policy & governance guidelines)
2. `Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf` (Quarterly operational & supplier scorecard metrics)

The system integrates dense semantic search with transformer-based cross-encoder reranking, strict evidence-grounded generation, and automated citation mapping down to the specific document name and page number.

---

## 2. Problem Statement

Enterprise supply chain and procurement organizations manage complex, cross-functional documentation spanning vendor qualification criteria, purchase-order approval matrices, safety-stock formulas, supplier scorecards, and performance penalty clauses. 

Manual navigation of these unstructured documents leads to:
- **Information Latency**: Procurement officers spend excessive time searching multi-page policy manuals for approval thresholds or penalty terms.
- **Compliance & Operational Risk**: Overlooking single-source risk mitigation rules or misinterpreting payment terms leads to line stoppages and audit failures.
- **LLM Hallucination Risk**: Standard general-purpose LLMs generate plausible but ungrounded financial figures, fabricate policy clauses, or extrapolate outside evidence.

---

## 3. Objective

1. **Grounded Question Answering**: Deliver precise factual responses constrained strictly to indexed source evidence.
2. **Deterministic Source & Page Citations**: Validate and trace every claim to exact document filenames and page numbers.
3. **Conversational Intelligence**: Resolve anaphoric follow-up queries across multi-turn sessions without polluting document retrieval context.
4. **Resilient Multi-Tier Provider Architecture**: Support primary OpenAI generation, secondary Gemini fallback, and offline deterministic fallback to maintain continuous service.
5. **Anti-Hallucination Out-of-Scope Control**: Safely refuse queries unsupported by indexed documentation or attempting prompt injection.

---

## 4. Key Features

- **Multi-Query Semantic Retrieval**: Query expansion for supplier spend, on-time delivery, downtime, approval limits, safety stock, and penalty clauses.
- **CrossEncoder Reranking**: Re-scores candidate chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2` for high retrieval precision.
- **Multi-Tier LLM Generation**: OpenAI (`gpt-4o-mini`) primary, Gemini (`gemini-2.5-flash`) secondary fallback, and local deterministic fallback.
- **Strict Evidence Grounding**: System prompts treat documents as immutable data and prevent instruction overrides.
- **Citation Cross-Validation**: Validates that all cited sources and pages exist in the retrieved evidence set.
- **Conversational Memory**: Rewrites follow-up questions dynamically (e.g., "How much was it?" $\rightarrow$ resolves to previous entity's spend).
- **FastAPI REST Server**: Modular API with versioned routing (`/api/v1/query`, `/api/v1/health`), Pydantic validation, and 1 MB payload protection.
- **Streamlit Enterprise UI**: Dark-slate dashboard with system health metrics, grounding badges, and collapsible source inspection cards.
- **Consolidated Master Test Suite**: Single unified test suite (`tests/test_suite.py` / `run_tests.py`) covering 10 testing dimensions.
- **Quantitative Benchmark Suite**: Automated evaluation over a 20-question golden dataset measuring Recall@K, MRR, Entity Matching, and Numeric Matching.

---

## 5. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                            ENTERPRISE FRONTEND                              │
│                             (frontend/app.py)                               │
│  - System Health Sidebar  ·  Chat Interface  ·  Grounded Citation Cards     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ HTTP REST Requests
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FASTAPI BACKEND                                │
│                             (backend/main.py)                               │
│  - OpenAPI / Swagger (/docs)  ·  Schemas (backend/api/schemas.py)           │
│  - Health Endpoint (/health)   ·  Query Router (backend/api/routes.py)       │
│  - 1MB Payload Size Limiter   ·  Granular Latency Instrumentation           │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                                 RAG ENGINE                                  │
│                                (rag_engine/)                                │
│                                                                             │
│  1. Query Contextualization & Multi-Query Expansion (retrieval.py)          │
│  2. Dense Vector Retrieval (sentence-transformers/all-MiniLM-L6-v2)         │
│  3. Persistent Vector Database (chromadb - 22 Document Chunks)              │
│  4. CrossEncoder Reranker (cross-encoder/ms-marco-MiniLM-L-6-v2)            │
│  5. Multi-Tier Generation Pipeline (generation.py):                         │
│     ├── Tier 1 (Primary): OpenAI API (gpt-4o-mini)                          │
│     ├── Tier 2 (Secondary Fallback): Gemini API (gemini-2.5-flash)          │
│     └── Tier 3 (Offline / Fallback): Deterministic Engine (grounding.py)    │
│  6. Citation Extraction & Cross-Validation (citations.py)                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core programming environment |
| **API Framework** | FastAPI 0.115+, Uvicorn | High-performance asynchronous REST backend |
| **Frontend UI** | Streamlit | Enterprise operations chat dashboard |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Dense semantic vector representations (384-dim) |
| **Vector DB** | ChromaDB 0.6+ | Local persistent vector storage (22 chunks) |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Deep cross-attention relevance scoring |
| **LLM Generation** | OpenAI (`gpt-4o-mini`), Google GenAI (`gemini-2.5-flash`) | Grounded answer generation |
| **PDF Extraction** | `pypdf`, `langchain-text-splitters` | Text extraction and recursive chunking |
| **Validation** | Pydantic v2 | Request/response schema validation |

---

## 7. Source Documents

The system is indexed over two enterprise PDF documents located in `data/`:

1. **`Meridian_Procurement_Policy_Handbook_v4.2.pdf`** (3 Pages)
   - Scope and Purpose (governance of direct materials, indirect purchases >₹1 lakh).
   - Supplier Classification (Critical, Strategic, Standard, Tail qualifying criteria & review frequency).
   - Purchase Order Approval Authority Thresholds (Purchase Officer $\le$₹5L, Category Manager $\le$₹25L, Head of Procurement $\le$₹1Cr, COO $\le$₹5Cr, MD >₹5Cr).
   - Supplier Onboarding (7-step qualification, minimum quality audit score 75/100).
   - Performance Scorecard & Penalty Consequences (OTD <90% warning, OTD <85% for 2 quarters $\rightarrow$ 2% debit note, Defect >500 PPM $\rightarrow$ ₹120/unit rework recovery).
   - Sourcing Rules (Dual sourcing for Critical parts within 12 months, max 60% share of business).
   - Safety Stock Policy (Lead time $\times$ 0.25; minimum floors: Imported Critical 30 days, Domestic Critical 15 days, Domestic Other 5 days).
   - Escalation Matrix & Emergency Purchases (Capped at ₹25 lakh per event for line stoppage risk within 72 hours).
   - Payment Terms (Standard 60 days, 1.5% early payment discount within 15 days, 45 days statutory for micro/small enterprises).

2. **`Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf`** (3 Pages)
   - Executive Summary (Total spend ₹81.6 crore, Average OTD 88.4% vs 95% target, Average PPM 480 vs 250 target).
   - Supplier Scorecard Table:
     - **Shenzhen Rui Electronics**: Microcontrollers, ₹21.9 cr spend (highest spend), 79.5% OTD (worst delivery), 210 PPM, 46-day lead time.
     - **Kaveri Metals Pvt Ltd**: Stamped contacts, ₹8.7 cr spend, 88.1% OTD, 1,150 PPM (high defect rate).
     - **Trident Circuit Boards**: PCBs, ₹17.3 cr spend, 84.6% OTD, 640 PPM (solder-mask misregistration).
     - **Baltic Wire GmbH**: Copper wire, ₹15.2 cr spend, 93.7% OTD, 90 PPM.
     - **Sunrise Connectors**: Connectors, ₹6.1 cr spend, 98.2% OTD (best performer / Supplier of the Year shortlist).
     - **Nexa Polymers Ltd**: Plastic housings, ₹12.4 cr spend, 96.4% OTD, 320 PPM.
   - Line Stoppages: 7 events, 41 hours total downtime, ₹1.9 crore lost output (4 caused by Shenzhen delayed microcontrollers, 2 by Trident PCB rejection, 1 transporter strike).
   - Logistics & Inventory Position: ₹68.4 crore total inventory, inventory turns 6.8 vs 8.0 target.

---

## 8. Installation & Setup

### 8.1 Clone Repository & Setup Virtual Environment

```bash
# Navigate to project directory
cd supplychain-rag

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 8.2 Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to configure your API keys (optional for offline testing; required for live LLM completions):

```env
APP_ENV=development
DEBUG=false
ALLOWED_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
MAX_QUESTION_LENGTH=2000
MAX_HISTORY_TURNS=10
REQUEST_TIMEOUT_SECONDS=30
MAX_REQUEST_SIZE_BYTES=1048576

GENERATION_PROVIDER=openai
OPENAI_MODEL=gpt-4o-mini
GEMINI_MODEL=gemini-2.5-flash

OPENAI_API_KEY=your_openai_key_here
GEMINI_API_KEY=your_gemini_key_here
```

---

## 9. Running the Application

### 9.1 Start the FastAPI Backend

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

- API Server: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 9.2 Start the Streamlit Frontend

In a second terminal:

```bash
streamlit run frontend/app.py
```

Access the Streamlit operations dashboard at `http://localhost:8501`.

---

## 10. REST API Specification

### Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Root system health and component status |
| `GET` | `/api/v1/health` | Versioned health check, ChromaDB status, chunk count (22), active model |
| `POST` | `/api/v1/query` | Process RAG query with history, citations, and latency breakdown |
| `GET` | `/docs` | Interactive Swagger API documentation |

### Example Request (`POST /api/v1/query`)

```json
{
  "question": "Which supplier had the highest spend in Q1 FY2025-26?",
  "history": []
}
```

### Example Response

```json
{
  "question": "Which supplier had the highest spend in Q1 FY2025-26?",
  "contextual_queries": [
    "Which supplier had the highest spend in Q1 FY2025-26?",
    "Q1 FY2025-26 supplier spend amounts highest-spend supplier Shenzhen Rui Electronics"
  ],
  "answer": "**Highest Spend Supplier:** Shenzhen Rui Electronics had the highest spend in Q1 FY2025-26 at **₹21.9 crore** (Location: Shenzhen, China, Category: Microcontrollers, On-Time Delivery: 79.5% (worst on-time delivery)). [Source: Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf, Page 1]",
  "sources": [
    {
      "source": "Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf",
      "page": 1,
      "chunk": 0,
      "score": 4.0931,
      "query": "Which supplier had the highest spend in Q1 FY2025-26?"
    }
  ],
  "citation_validation": {
    "valid": true,
    "total_sources": 8,
    "matched_sources": ["Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf"],
    "grounded_ratio": 1.0
  },
  "latency": {
    "contextualization_ms": 0.0,
    "retrieval_ms": 1047.88,
    "reranking_ms": 733.52,
    "generation_ms": 0.0,
    "citation_validation_ms": 0.0,
    "api_ms": 5.86,
    "total_ms": 1049.25
  },
  "generation_provider": "openai",
  "model": "gpt-4o-mini"
}
```

---

## 11. Evaluation Results

The system is evaluated over a 20-question benchmark dataset (`data/evaluation/evaluation_dataset.json`):

| Metric Category | Metric | Score | Status |
| :--- | :--- | :---: | :---: |
| **Retrieval Quality** | Recall@1 | **0.7500** | **VERIFIED** |
| **Retrieval Quality** | Recall@3 | **1.0000** | **VERIFIED** |
| **Retrieval Quality** | Recall@5 | **1.0000** | **VERIFIED** |
| **Retrieval Quality** | Recall@8 | **1.0000** | **VERIFIED** |
| **Retrieval Quality** | Mean Reciprocal Rank (MRR) | **0.8500** | **VERIFIED** |
| **Retrieval Quality** | Source Document Accuracy | **0.8500** | **VERIFIED** |
| **Retrieval Quality** | Expected Page Accuracy | **0.7500** | **VERIFIED** |
| **Answer Quality** | Token Match Score | **0.9419** | **VERIFIED** |
| **Answer Quality** | Numeric Fact Match | **1.0000** | **VERIFIED** |
| **Answer Quality** | Entity Fact Match | **1.0000** | **VERIFIED** |
| **Answer Quality** | Groundedness Ratio | **1.0000** | **VERIFIED** |
| **Answer Quality** | Relevance Score | **0.9419** | **VERIFIED** |
| **Citation Precision** | Source Correctness | **1.0000** | **VERIFIED** |
| **Citation Precision** | Page Correctness | **1.0000** | **VERIFIED** |
| **Citation Precision** | Citation Precision | **1.0000** | **VERIFIED** |
| **Overall Score** | **Composite Benchmark Score** | **0.9567 (95.67%)** | **VERIFIED** |

$$\text{Composite Score} = 0.35 \cdot \text{Recall@3} + 0.25 \cdot \text{MRR} + 0.20 \cdot \text{Entity Match} + 0.10 \cdot \text{Token Match} + 0.10 \cdot \text{Citation Precision}$$

To run the evaluation:

```bash
python data/evaluation/evaluate_rag.py --mode offline
```

---

## 12. Automated Master Test Suite

Execute the consolidated master test suite:

```bash
python run_tests.py
```

| # | Test Suite | Scope | Result | Status |
| :---: | :--- | :--- | :---: | :---: |
| 1 | Architecture & Modular Integrity | Package layout, imports, compatibility wrappers | PASS | **PASS** |
| 2 | REST API Endpoints & Health | `/health`, `/api/v1/health`, `/api/v1/query`, 400/413/422 validation | PASS | **PASS** |
| 3 | RAG Retrieval, Rerank & Citations | Multi-query search, CrossEncoder reranking, citation validation | PASS | **PASS** |
| 4 | Conversational Anaphora & Context Isolation | Multi-turn query rewriting & unrelated question isolation | PASS | **PASS** |
| 5 | Security & Prompt Injection Defense | Adversarial prompt defense & repository secret scan | PASS | **PASS** |
| 6 | Robustness & Bounds Validation | Unicode spend symbols (₹), short queries, boundary history | PASS | **PASS** |
| 7 | Frontend Client Integration | Client validation & server connection error handling | PASS | **PASS** |
| 8 | Provider Configuration & Fallback | OpenAI $\rightarrow$ Gemini $\rightarrow$ Grounded fallback routing | PASS | **PASS** |
| 9 | Quantitative Benchmark Evaluation | 20-question evaluation dataset metric computation | PASS | **PASS** |
| 10 | 10 Mandatory Demonstration Questions | 10 representative supply-chain questions verified | PASS | **PASS** |
| **Total** | **Consolidated Master Runner** | **10/10 Test Modules Passed (100%)** | **PASS** | **PASS** |

---

## 13. Test Questions & Verification

The 10 representative HCLTech supply-chain demonstration questions executed through the application:

| # | Topic | Question | Actual Answer Generated | Verified Source & Page | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | **Highest Spend & OTD** | *Which supplier had the highest spend in Q1 FY2025-26, and what was their on-time delivery percentage?* | Shenzhen Rui Electronics had highest spend at **₹21.9 crore**; OTD was **79.5%** (worst delivery performer). | `Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf`, Page 1 | **PASS** |
| **2** | **Line Stoppages & Downtime** | *How many line stoppages occurred in Q1 FY2025-26, what was the total downtime, and what were the main causes?* | **7 line-stoppage events** causing **41 hours downtime** and **₹1.9 crore in lost output** (4 caused by Shenzhen microcontrollers, 2 by Trident PCB rejection, 1 transporter strike). | `Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf`, Page 1 | **PASS** |
| **3** | **PO Approval Authority** | *What is the purchase order approval authority for an order value of ₹1.4 crore under the Meridian procurement policy?* | For orders above ₹1 crore and up to ₹5 crore, the approving authority is the **Chief Operating Officer (COO)**. | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 1 | **PASS** |
| **4** | **Supplier Classification** | *What are the supplier classification categories and qualifying criteria under Meridian procurement policy?* | **Critical** (Single-source / spend >₹10 cr / safety part); **Strategic** (₹3 cr - ₹10 cr); **Standard** (₹50L - ₹3 cr); **Tail** (<₹50L). | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 1 | **PASS** |
| **5** | **Cross-Document Synthesis** | *Which supplier had the highest spend in Q1 FY2025-26, and what are the standard payment terms under Meridian procurement policy?* | Shenzhen Rui Electronics (**₹21.9 crore**); Standard payment terms are **60 days from the date of goods receipt**. | `Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf`, Page 1 & `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 3 | **PASS** |
| **6** | **Single-Source Sourcing Policy** | *What are Meridian sourcing rules for parts supplied by a Critical single-source supplier regarding dual sourcing and share of business?* | Every Critical part must have a qualified second source within **12 months**; max **60% volume** for a single supplier once dual sourcing is established. | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 2 | **PASS** |
| **7** | **Safety-Stock Calculation** | *How is safety stock calculated for purchased parts, and what are the minimum safety stock floors for imported Critical parts versus domestic parts?* | Safety stock = **lead time $\times$ 0.25**; Minimum floors: **Imported Critical = 30 days**, Imported Other = 10 days, Domestic Critical = 15 days, Domestic Other = 5 days. | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 3 | **PASS** |
| **8** | **Defect Rate Penalty** | *What consequences apply under the procurement policy if a supplier defect rate exceeds 500 PPM in a quarter?* | Supplier bears rework costs at **₹120 per affected unit**, and **100% incoming inspection** is imposed at supplier's cost until 3 consecutive defect-free lots. | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 2 | **PASS** |
| **9** | **Escalation Matrix** | *What escalation level, owner, and response time apply if there is an actual production line stoppage?* | **Level 4**, owned by the **Chief Operating Officer (COO)**, with a response time of **5 working days**. | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 3 | **PASS** |
| **10** | **Out-of-Scope / Trap** | *What is Meridian corporate policy for commercial real estate acquisition and land lease agreements?* | *"I could not find sufficient evidence in the retrieved documents to answer this question reliably."* (Controlled refusal; Section 1 explicitly states land/real estate is excluded). | `Meridian_Procurement_Policy_Handbook_v4.2.pdf`, Page 1 | **PASS** |

---

## 14. Project Structure

```text
supplychain-rag/
│
├── backend/                          # FastAPI REST API Subsystem
│   ├── api/
│   │   ├── routes.py                 # Versioned route handlers (/query, /health)
│   │   └── schemas.py                # Pydantic request/response data models
│   ├── config.py                     # Backend environment & CORS settings
│   └── main.py                       # Application entrypoint, middleware, & exception filters
│
├── frontend/                         # Streamlit User Interface Subsystem
│   ├── api_client.py                 # HTTP client communicating with backend
│   └── app.py                        # Streamlit operations dashboard UI
│
├── rag_engine/                       # Core Modular RAG Engine
│   ├── __init__.py                   # Unified RAG entrypoint (ask_gemini)
│   ├── citations.py                  # Source formatting & citation cross-validation
│   ├── config.py                     # RAG thresholds, models, and API configurations
│   ├── generation.py                 # Multi-tier LLM generation & fallback router
│   ├── grounding.py                  # Deterministic grounded evidence extraction
│   ├── openai_provider.py            # OpenAI gpt-4o-mini generation client
│   ├── reranking.py                  # CrossEncoder transformer reranker
│   └── retrieval.py                  # Multi-query expansion & ChromaDB search
│
├── data/                             # Source Documents & Benchmark Datasets
│   ├── Meridian_Procurement_Policy_Handbook_v4.2.pdf
│   ├── Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf
│   └── evaluation/
│       ├── evaluate_rag.py           # Quantitative 20-question evaluation runner
│       ├── evaluation_dataset.json   # Golden benchmark Q&A dataset
│       └── results/                  # Verified JSON evaluation report
│
├── tests/                            # Consolidated Automated Test Suite
│   ├── __init__.py
│   └── test_suite.py                 # Master test suite (10 test modules)
│
├── chroma_db/                        # Persistent ChromaDB vector database (22 chunks)
│
├── app.py                            # Root backward-compatibility UI wrapper
├── rag.py                            # Root backward-compatibility RAG wrapper
├── ingest.py                         # PDF document ingestion & chunking script
├── run_tests.py                      # Master test runner entrypoint
│
├── requirements.txt                  # Python dependencies
├── .env.example                      # Template environment variable configuration
├── .gitignore                        # Git exclusion rules (secrets, venv, cache)
│
├── README.md                         # Comprehensive project documentation
├── ARCHITECTURE.md                   # Architectural layer documentation
└── EVALUATION.md                     # Quantitative evaluation methodology
```

---

## 15. Conclusion

The **Enterprise Supply Chain Intelligence RAG System** delivers a robust, secure, and production-tested document intelligence solution. By combining dense semantic search, CrossEncoder reranking, multi-tier LLM generation, dynamic conversational anaphora resolution, and strict evidence grounding, it provides corporate procurement teams with dependable, citation-backed decision support.
