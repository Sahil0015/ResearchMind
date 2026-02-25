<div align="center">

# 🧠 ResearchMind

**Production-Grade Research Paper Analysis System**

*Search ArXiv by topic → Select a paper → Three focused AI agents analyze it → Ask follow-up questions via interactive chat*

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203-8B4513?style=flat)](https://groq.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-orange)](https://smith.langchain.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

[Features](#features) · [Architecture](#architecture) · [Quick Start](#quick-start) · [API Reference](#api-endpoints) · [Deployment](#deployment)

</div>

---

## Why ResearchMind?

Reading research papers is slow. Understanding methodology, evaluating results, and identifying limitations takes hours. ResearchMind automates this with a **multi-agent RAG pipeline** — three focused AI agents produce a structured section-based analysis in minutes.

**What makes this different from a typical RAG demo:**

- **ArXiv integration** — Search by topic, browse top-5 results with abstracts, index any paper in one click (no manual PDF hunting)
- **Decoupled architecture** — Frontend and backend deploy independently, scale independently
- **Hybrid retrieval with reranking** — Dense (Pinecone Serverless) + sparse (BM25) retrieval with Cohere cross-encoder reranking — all API-based, no local ML models
- **Rate-limit-aware agents** — 3 focused LLM calls with exponential backoff and inter-call delays instead of 10+ uncontrolled requests
- **Structured analysis headings** — Fixed output sections: Summary, Key Findings, Methodology, Technical Details, Broader Impact & Future Directions, Strengths, Limitations
- **Production infrastructure** — Typed Pydantic schemas, structured logging, prompt versioning, LangSmith tracing, Docker deployment

---

## ResearchMind vs Standard RAG

| Capability | Standard RAG | ResearchMind |
|------------|--------------|----------|
| **Paper Discovery** | Manual upload only | ArXiv search → browse → one-click index |
| **Retrieval** | Single dense retriever | Hybrid (Pinecone + BM25) + Cohere reranking |
| **Agent Architecture** | None or single agent | 3 focused agents (Summarizer → Technical Analyst → Impact Assessor) |
| **Rate Limit Handling** | None | Exponential backoff + inter-call delays |
| **Output Format** | Free-form text | Fixed structured headings (7 sections) |
| **Citation Tracking** | None | Every claim linked to source chunk_ids |
| **Multi-Paper Support** | Single document | Index multiple papers + cross-paper comparison |
| **Caching** | None | Semantic cache with configurable similarity threshold |
| **Metrics** | None | Per-agent token/latency tracking, /metrics endpoint |
| **Evaluation** | Manual inspection | Hit rate, MRR, faithfulness score, benchmark reports |
| **Error Handling** | Basic try/catch | Typed exception hierarchy + retry logic |
| **Tracing** | None | LangSmith integration for full observability |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                       Frontend (Streamlit)                            │
│  ArXiv Search · Paper Selection · Analysis · Chat · Compare Papers    │
│  Pure HTTP client — zero ML dependencies (~50 MB)                     │
└───────────┬──────────────────────────────┬───────────────────────────┘
            │ ArXiv search/download         │ Other requests
            ▼                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        Backend (FastAPI)                              │
│                                                                       │
│  ┌─────────────────┐   ┌────────┐   ┌────────┐   ┌───────────────┐  │
│  │  ArXiv Search   │   │ Chunk  │   │ Embed  │──▶│ Pinecone+BM25 │  │
│  │  + PDF Download │──▶│  PDF   │──▶│(Cohere)│   │ Hybrid Index  │  │
│  └─────────────────┘   └────────┘   └────────┘   └──────┬────────┘  │
│  ┌─────────────────┐                                     │           │
│  │  Manual Upload  │─────────────────────────────────────┘           │
│  └─────────────────┘                                     │           │
│                               ┌──────────────────────────▼────────┐  │
│                               │     Semantic Cache                 │  │
│                               │  (Similarity-based lookup)        │  │
│                               └──────────────────────────┬────────┘  │
│                                                          │            │
│                               ┌──────────────────────────▼────────┐  │
│                               │     Cohere Reranker               │  │
│                               └──────────────────────────┬────────┘  │
│                                                          │            │
│  ┌───────────────────────────────────────────────────────▼────────┐  │
│  │         Section-Based Analysis (3 Focused LLM Calls)           │  │
│  │                                                                  │  │
│  │  Context pre-retrieved once → shared across all agents          │  │
│  │  Rate-limit-aware: exponential backoff + 5s inter-call delay    │  │
│  │                                                                  │  │
│  │  ┌──────────────────────────────────────────────────────────┐   │  │
│  │  │ Agent 1 — Summarizer                                      │   │  │
│  │  │ Output: Summary + Key Findings                            │   │  │
│  │  └─────────────────────────────┬────────────────────────────┘   │  │
│  │                                ▼                                  │  │
│  │  ┌──────────────────────────────────────────────────────────┐   │  │
│  │  │ Agent 2 — Technical Analyst                               │   │  │
│  │  │ Output: Methodology + Technical Details                   │   │  │
│  │  └─────────────────────────────┬────────────────────────────┘   │  │
│  │                                ▼                                  │  │
│  │  ┌──────────────────────────────────────────────────────────┐   │  │
│  │  │ Agent 3 — Impact Assessor                                 │   │  │
│  │  │ Output: Broader Impact + Strengths + Limitations          │   │  │
│  │  └──────────────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                       │
│  Observability: LangSmith Tracing · Metrics Tracking · Benchmarks     │
└───────────────────────────────────────────────────────────────────────┘
```

**Tech Stack:**

| Layer | Technology | Why |
|-------|-----------|-----|
| Paper Discovery | ArXiv REST API | Search by topic, no API key needed |
| LLM | Groq (Llama 3 70B) | Fast inference, free tier available |
| Agents | 3 direct LLM calls | Focused prompts, rate-limit-aware (vs. 10+ uncontrolled CrewAI calls) |
| Dense Retrieval | Pinecone Serverless | Persistent cloud vector store, namespace-per-session isolation |
| Sparse Retrieval | BM25 | Exact keyword matching for technical terms |
| Reranking | Cohere Rerank v3 | Cross-encoder re-scoring for precision |
| Embeddings | Cohere Embed v3 (API) | No local model, zero RAM overhead |
| Tracing | LangSmith | Token tracking, latency monitoring |
| API | FastAPI | Async-ready, auto-generated OpenAPI docs |
| UI | Streamlit | Rapid prototyping, zero frontend overhead |
| Containerization | Docker Compose | One-command deployment |

---

## Features

### Core Pipeline
- **ArXiv Search** — Type a topic, get top-5 papers with abstracts, index with one click
- **Manual PDF Upload** — Still supported as a fallback via the Upload PDF tab
- **Multimodal PDF Extraction** — Text (PyPDF), tables (pdfplumber), images with OCR (pytesseract)
- **API-Based Embeddings** — Cohere Embed v3 (no PyTorch/sentence-transformers needed, ~100 MB backend vs ~2 GB)
- **Hybrid Retrieval** — Pinecone dense + BM25 sparse search with configurable weights
- **Cross-Encoder Reranking** — Cohere Rerank v3 re-scores initial retrievals for higher precision

### Analysis (v3.0 — Section-Based)
- **3 Focused Agents** — Summarizer → Technical Analyst → Impact Assessor (vs. 10+ uncontrolled CrewAI calls)
- **Fixed Analysis Sections** — Summary · Key Findings · Methodology · Technical Details · Broader Impact & Future Directions · Strengths · Limitations
- **Groq Rate-Limit Fix** — Single context pre-retrieval pass + exponential backoff + 5s inter-agent delays
- **Background Job Polling** — `POST /analyze` returns job_id immediately; frontend polls until done

### Multi-Paper Features
- **Cross-Paper Comparison** — Index multiple papers and compare findings via `/compare` endpoint
- **Paper Library** — `/papers` lists all indexed papers in the current session

### Infrastructure
- **Semantic Cache** — Avoid recomputation for similar queries (configurable similarity threshold)
- **Cost & Latency Tracking** — Per-agent metrics via `/metrics` endpoint
- **Citation & Evidence Grounding** — All claimed chunks carry unique `chunk_id` for traceability

### Production Features
- **Decoupled Architecture** — Frontend is a pure HTTP client; backend handles all ML logic
- **Typed Data Flow** — Pydantic schemas validate data between every pipeline stage
- **Versioned Prompts** — Prompt registry with named, versioned templates
- **Structured Logging** — Module-level loggers with configurable levels
- **Custom Exceptions** — Typed error hierarchy (IngestionError, RetrievalError, GenerationError)

### Evaluation & Observability
- **Retrieval Metrics** — Hit Rate and MRR computed against golden QA pairs
- **Faithfulness Scoring** — LLM-as-judge evaluates answer grounding in retrieved context
- **Quantitative Benchmarks** — JSON + Markdown reports with hit_rate, MRR, latency_p95
- **LangSmith Tracing** — Automatic token usage, latency, and I/O pair capture for every LangChain operation

---

## Project Structure

```
ResearchMind/
├── backend/                        # FastAPI server (all ML + RAG logic)
│   ├── main.py                     # FastAPI entry point with all endpoints
│   ├── researchmind/                   # Core Python package
│   │   ├── core/                   # Config, logging, exceptions, schemas
│   │   ├── ingestion/              # PDF loading and chunking
│   │   ├── retrieval/              # Embedding, vector store, reranker, semantic cache
│   │   ├── generation/             # Groq LLM client, prompt registry, JSON parser
│   │   ├── agents/                 # CrewAI tools and 4-agent crew definition
│   │   ├── evaluation/             # RAG evaluation + benchmark reports
│   │   ├── pipeline/               # RAGPipeline orchestrator
│   │   └── tracing/                # LangSmith integration + metrics tracker
│   ├── tests/                      # Unit + integration tests
│   │   ├── test_pipeline.py
│   │   └── test_json_parser.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/                       # Streamlit UI (pure HTTP client)
│   ├── app.py                      # Streamlit application
│   ├── requirements.txt            # Minimal: streamlit + requests only
│   ├── Dockerfile
│   └── .env.example
├── papers/                         # PDF storage (gitignored)
├── docker-compose.yml
├── Makefile
├── LICENSE
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Groq API key](https://console.groq.com/) (free tier)
- [Cohere API key](https://dashboard.cohere.com/) (free tier)
- (Optional) [LangSmith API key](https://smith.langchain.com/) for tracing

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/ResearchMind.git
cd ResearchMind

# Backend
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Frontend (separate terminal)
cd ../frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cd backend
cp .env.example .env
# Edit .env with your API keys
```

```env
GROQ_API_KEY=gsk_your_key_here
COHERE_API_KEY=your_cohere_key_here
PINECONE_API_KEY=your_pinecone_key_here
LANGCHAIN_API_KEY=your_langsmith_key_here  # optional
```

### 3. Run Locally

```bash
# Terminal 1 — Backend (from repo root)
cd ResearchMind/backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Frontend (from repo root)
cd ResearchMind/frontend
python -m streamlit run app.py --server.port 8501
```

Open `http://localhost:8501`

### 4. Run with Docker

```bash
docker-compose up --build -d
# Frontend: http://localhost:8501
# Backend:  http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### 5. Run Tests

```bash
cd backend
pytest tests/ -v
```

---

## API Endpoints

| Method | Endpoint | Description | Request Body |
|--------|----------|-------------|--------------|
| `GET` | `/health` | Health check + session status | — |
| `POST` | `/configure` | Set API keys and model settings | `{"groq_api_key": "...", "cohere_api_key": "...", "pinecone_api_key": "..."}` |
| `POST` | `/arxiv/search` | Search ArXiv by topic | `{"query": "attention mechanisms", "max_results": 5}` |
| `POST` | `/arxiv/download` | Download & index an ArXiv PDF | `{"pdf_url": "https://arxiv.org/pdf/...", "title": "..."}` |
| `POST` | `/upload` | Upload and index a local PDF | `multipart/form-data` |
| `POST` | `/query` | Query the indexed paper (RAG) | `{"query": "What is the main contribution?"}` |
| `POST` | `/analyze` | Start section-based analysis (async job) | `{}` |
| `GET` | `/analyze/{job_id}` | Poll analysis job status | — |
| `GET` | `/papers` | List all indexed papers | — |
| `POST` | `/compare` | Compare multiple indexed papers | `{"paper_ids": ["id1", "id2"]}` |
| `POST` | `/reset` | Reset pipeline state for a new paper | — |

> Interactive docs at `http://localhost:8000/docs` (Swagger UI)

---

## Deployment

### Option A: Render (Free Tier)

#### Backend

1. [Render Dashboard](https://dashboard.render.com/) → **New** → **Web Service**
2. Connect GitHub repo
3. Settings:
   - **Root Directory:** `backend`
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Environment variables: `GROQ_API_KEY`, `COHERE_API_KEY`, `LANGCHAIN_API_KEY` (optional)
5. Deploy → note URL (e.g., `https://researchmind-backend.onrender.com`)

#### Frontend

1. **New** → **Web Service** on Render
2. Settings:
   - **Root Directory:** `frontend`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
3. Environment variable: `BACKEND_URL` = your backend Render URL
4. Deploy

> ⚠️ Free tier spins down after 15 min idle. First request takes 30-60s cold start.

#### Deployment Checklist
- [ ] Backend `/health` returns `200 OK`
- [ ] Frontend loads at Render URL
- [ ] PDF upload works end-to-end
- [ ] Multi-agent analysis completes without timeout

### Option B: Docker Compose

```bash
git clone https://github.com/YOUR_USERNAME/ResearchMind.git
cd ResearchMind
echo "GROQ_API_KEY=your_key" >> backend/.env
echo "COHERE_API_KEY=your_key" >> backend/.env
docker-compose up --build -d
curl http://localhost:8000/health
```

### Option C: Streamlit Community Cloud (Frontend Only)

1. Go to [share.streamlit.io](https://share.streamlit.io/)
2. Select repo → **Main file path:** `frontend/app.py`
3. Add secret: `BACKEND_URL = "https://researchmind-backend.onrender.com"`
4. Deploy

> Backend must be deployed separately (Render, Railway, etc.)

---

## Environment Variables

### Backend

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | ✅ | — | Groq API key for LLM inference |
| `COHERE_API_KEY` | ✅ | — | Cohere API key for reranking |
| `LANGCHAIN_API_KEY` | No | — | LangSmith key for tracing |
| `LANGCHAIN_TRACING_V2` | No | `false` | Enable LangSmith tracing |
| `LOG_LEVEL` | No | `INFO` | Logging level |

### Frontend

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `BACKEND_URL` | No | `http://localhost:8000` | Backend API URL |

---

## Design Decisions

### Why Decouple Frontend and Backend?
Frontend needs only `streamlit` + `requests` (~50 MB). Backend carries ML dependencies (~500 MB with API-based embeddings). Separating them enables independent deployment, scaling, and cost optimization. With API-based Cohere embeddings (no PyTorch), the backend fits comfortably on Render free tier.

### Why Cohere Embeddings (API-based)?
Local embedding models (sentence-transformers + PyTorch) consume ~1.5 GB of RAM, making free-tier cloud deployment impossible. Cohere Embed v3 provides state-of-the-art embeddings via API, shares the same API key as the reranker, and eliminates the PyTorch dependency entirely. The tradeoff is API latency (~100ms per call), which is acceptable for a research tool.

### Why Hybrid Retrieval (Pinecone + BM25)?
Dense retrieval captures semantic similarity but misses exact keyword matches. Academic papers contain domain-specific terms where BM25 excels. The ensemble combines both with configurable weights. Pinecone Serverless persists vectors across sessions (no re-ingestion on server restart), supports namespace isolation (each browser tab is a separate namespace), and runs on a free tier (2 indexes, 2 GB).

### Why Cohere Reranking?
Initial retrieval returns ~10 candidates via fast bi-encoder similarity. The cross-encoder reranker re-scores each candidate by processing query and document *together* — significantly more accurate. This **retrieve-then-rerank** pattern is the production standard.

### Why Three Direct LLM Calls Instead of CrewAI?
CrewAI with 4 agents + tool calls generates 10+ individual Groq API requests per analysis, hitting rate limits instantly on the free tier. The new approach:
- **Summarizer** — Summary + Key Findings
- **Technical Analyst** — Methodology + Technical Details  
- **Impact Assessor** — Broader Impact + Strengths + Limitations

Context is pre-retrieved once and passed to all agents. Each call has exponential backoff retry logic and a 5-second delay before the next call. Total: 3 LLM requests vs. 10+.

### Why ArXiv Integration?
Manual PDF upload requires users to already have a paper downloaded. ArXiv search lets users explore topics directly in the app — type a research area, browse abstracts, and index a paper without leaving the browser.

### Why LangSmith?
Automatic token usage tracking, latency monitoring, and trace visualization across all LangChain operations — essential for cost tracking, debugging, and optimization.

### Why Evaluation Framework?
Most RAG projects have no way to measure quality. ResearchMind includes Hit Rate/MRR for retrieval and LLM-as-judge for faithfulness — enabling data-driven improvements.

---

## Roadmap

- [x] API-based embeddings for lightweight deployment (Cohere Embed v3)
- [x] Pinecone Serverless vector store (persistent, namespace-isolated sessions)
- [x] Semantic cache for repeated/similar queries
- [x] Structured output with fixed analysis sections (7 headings)
- [x] ArXiv search integration (search by topic → browse → one-click index)
- [x] Groq rate-limit fix (3 focused LLM calls + backoff + delays)
- [x] Cross-paper comparison mode
- [x] Background job polling for analysis (no HTTP timeout)
- [ ] Ablation study: chunking strategies × retrieval weights
- [ ] Export analysis to PDF/Markdown
- [ ] Batch ArXiv indexing (index all 5 search results at once)

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

[Apache License 2.0](LICENSE)

---

<div align="center">

**Built with ❤️ for the research community**

[⬆ Back to top](#-researchmind)

</div>