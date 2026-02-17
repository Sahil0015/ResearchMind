# PaperMind - Updates coming

An advanced RAG (Retrieval-Augmented Generation) application for reading, analyzing, and critiquing research papers.

## Features

- **PDF Processing**: Extract text, tables, and images (with OCR) from research papers
- **Hybrid Retrieval**: Combines FAISS vector search with BM25 sparse retrieval
- **Reranking**: Cohere reranker for improved retrieval accuracy
- **Multiple LLM Backends**: Support for Groq, DeepSeek (via Ollama), and HuggingFace models
- **Interactive Chat**: Ask questions about uploaded papers
- **Automatic Paper Analysis**: Pre-defined queries for paper summarization

## Project Structure

```
papermind/
├── config.py                  # Configuration settings
├── requirements.txt           # Python dependencies
├── phidata_agent_app.py       # Phidata agent with Qdrant vector store
├── smolagents_rag.py          # SmolAgents-based RAG implementation
├── deepseek_ollama_app.py     # DeepSeek R1 via Ollama (local LLM)
└── rag_pipeline/              # Core RAG pipeline modules
    ├── streamlit_app.py       # Streamlit web application
    ├── rag_cli.py             # Command-line interface
    ├── process_paper.py       # Paper processing orchestration
    ├── chunking.py            # Text chunking & extraction
    ├── embedding_model.py     # Embedding model loader
    ├── vector_store.py        # FAISS vector store setup
    ├── reranker.py            # Cohere reranker
    ├── llm.py                 # LLM configuration (Groq)
    ├── prompt.py              # Prompt templates
    └── pdf_loader.py          # PDF loading utilities
```

## Installation

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file or set the following environment variables:

```bash
GROQ_API_KEY=your_groq_api_key
COHERE_API_KEY=your_cohere_api_key
QDRANT_API_KEY=your_qdrant_api_key      # For phidata agent
QDRANT_URL=your_qdrant_url              # For phidata agent
HF_TOKEN=your_huggingface_token         # For smolagents
```

## Usage

### 1. Streamlit Web App (Recommended)

```bash
cd rag_pipeline
streamlit run streamlit_app.py
```

### 2. Command Line Interface

```bash
cd rag_pipeline
python rag_cli.py
```

### 3. DeepSeek Local (Ollama)

```bash
# First, ensure Ollama is running with DeepSeek model
ollama run deepseek-r1:1.5b

# Then run the app
streamlit run deepseek_ollama_app.py
```

### 4. Phidata Agent

```bash
streamlit run phidata_agent_app.py
```

## Frameworks & Tools

| Component | Technology |
|-----------|------------|
| Framework | LangChain, Phidata, SmolAgents |
| Vector Store | FAISS, Qdrant |
| Reranker | Cohere |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| LLM | Groq (Llama 3.3 70B), DeepSeek R1 |
| UI | Streamlit |

## Models

| Model Type | Model Name |
|------------|------------|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `rerank-english-v3.0` |
| Inference | `llama3-70b-8192` (Groq) |
| Local | `deepseek-r1:1.5b` (Ollama) |

## How It Works

1. **Upload PDF**: User uploads a research paper
2. **Text Extraction**: Extracts text, tables, and OCR from images
3. **Chunking**: Splits content into overlapping chunks
4. **Embedding**: Generates embeddings using HuggingFace model
5. **Indexing**: Stores in FAISS vector store with BM25 hybrid retrieval
6. **Query**: User asks questions about the paper
7. **Retrieval**: Hybrid retriever fetches relevant chunks
8. **Reranking**: Cohere reranker improves relevance
9. **Generation**: LLM generates response based on retrieved context

## License

See [LICENSE](LICENSE) for details.
