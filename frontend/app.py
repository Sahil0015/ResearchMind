"""
ResearchMind — Streamlit Frontend.

A decoupled frontend that communicates with the ResearchMind FastAPI backend
via HTTP requests. Contains zero backend logic — all processing happens
on the backend server.

Environment:
    BACKEND_URL  — URL of the FastAPI backend (default: http://localhost:8000)
"""

import hashlib
import json
import os
import time
import uuid

import requests
import streamlit as st

# ── Configuration ─────────────────────────────────────────────────────────────

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")


def _secret(key: str, default: str = "") -> str:
    """Read a value from st.secrets (Streamlit Cloud / Render) or fall back."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="ResearchMind", layout="wide")


# ── Session State ─────────────────────────────────────────────────────────────

def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        # One random UUID per browser tab — sent as X-Session-ID on every request
        "session_id": str(uuid.uuid4()),
        "configured": False,
        "ingested": False,
        "analysis_result": None,
        "analysis_job_id": None,
        "chat_history": [],
        "ingest_result": None,
        "config_hash": "",   # hash of last config sent to backend
        # ArXiv search state
        "arxiv_results": [],
        # Pre-fill API keys from secrets on first load
        "groq_key": _secret("GROQ_API_KEY"),
        "cohere_key": _secret("COHERE_API_KEY"),
        "pinecone_key": _secret("PINECONE_API_KEY"),
        "langsmith_key": _secret("LANGCHAIN_API_KEY"),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── API Client Helpers ────────────────────────────────────────────────────────

def api_get(endpoint: str, headers: dict = None) -> dict:
    """GET request to the backend API."""
    resp = requests.get(f"{BACKEND_URL}{endpoint}", headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(endpoint: str, json_data: dict = None, files: dict = None, timeout: int = 60, headers: dict = None) -> dict:
    """POST request to the backend API."""
    resp = requests.post(f"{BACKEND_URL}{endpoint}", json=json_data, files=files, timeout=timeout, headers=headers)
    if resp.status_code >= 400:
        detail = resp.json().get("detail", resp.text)
        raise Exception(detail)
    return resp.json()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    """Render the configuration sidebar and return settings dict."""
    with st.sidebar:
        st.header("Configuration")

        groq_key = st.text_input("Groq API Key", type="password", key="groq_key")
        cohere_key = st.text_input("Cohere API Key", type="password", key="cohere_key")
        pinecone_key = st.text_input("Pinecone API Key", type="password", key="pinecone_key")
        langsmith_key = st.text_input(
            "LangSmith API Key (optional)", type="password", key="langsmith_key"
        )

        st.divider()
        st.subheader("Model Settings")
        model = st.selectbox(
            "Groq Model",
            [
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
                "mixtral-8x7b-32768",
                "gemma2-9b-it",
            ],
            index=0,
            key="model_select",
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, key="temp_slider")

        st.divider()
        st.subheader("Retrieval Settings")
        chunk_size = st.number_input(
            "Chunk Size", 256, 4096, 1000, step=128, key="chunk_size_input"
        )
        chunk_overlap = st.number_input(
            "Chunk Overlap", 0, 1000, 200, step=50, key="chunk_overlap_input"
        )

        st.divider()
        # Backend health check
        try:
            health = api_get("/health")
            if health.get("tracing", {}).get("enabled"):
                st.success(
                    f"LangSmith: Tracing active ({health['tracing'].get('project', '')})"
                )
            else:
                st.info("LangSmith: Tracing disabled")
            st.caption(f"Backend: {BACKEND_URL} ✓")
        except Exception:
            st.error(f"Backend unreachable: {BACKEND_URL}")

        return {
            "groq_api_key": groq_key,
            "cohere_api_key": cohere_key,
            "pinecone_api_key": pinecone_key,
            "langchain_api_key": langsmith_key,
            "llm_model": model,
            "llm_temperature": temperature,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }


# ── Configure Backend ────────────────────────────────────────────────────────

def configure_backend(config: dict, headers: dict):
    """Send configuration to the backend only when keys/settings actually change."""
    config_hash = hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if st.session_state.config_hash != config_hash:
        try:
            api_post("/configure", json_data=config, headers=headers)
            st.session_state.configured = True
            if st.session_state.config_hash and st.session_state.ingested:
                # Keys changed mid-session — require re-upload
                st.session_state.ingested = False
                st.session_state.ingest_result = None
                st.session_state.analysis_result = None
                st.session_state.analysis_job_id = None
                st.session_state.chat_history = []
                st.warning("API keys changed — please re-upload your paper.")
            st.session_state.config_hash = config_hash
        except Exception as e:
            st.error(f"Failed to configure backend: {e}")
            st.stop()


# ── Paper Discovery & Upload Section ──────────────────────────────────────────

def render_upload_section(headers: dict):
    """Render ArXiv search and manual PDF upload section."""

    # Show indexed paper info if already ingested
    if st.session_state.ingest_result:
        r = st.session_state.ingest_result
        st.info(f"Paper indexed: **{r['filename']}** ({r['total_chunks']} chunks)")
        if st.button("Index Another Paper", key="reset_for_new"):
            st.session_state.ingested = False
            st.session_state.ingest_result = None
            st.session_state.analysis_result = None
            st.session_state.analysis_job_id = None
            st.session_state.arxiv_results = []
            try:
                api_post("/reset", headers=headers)
            except Exception:
                pass
            st.rerun()
        return

    search_tab, upload_tab = st.tabs(["Search ArXiv", "Upload PDF"])

    # ── ArXiv Search Tab ──
    with search_tab:
        st.markdown("Search for research papers on ArXiv by topic or keywords.")
        query = st.text_input("Search topic", placeholder="e.g. transformer attention mechanisms", key="arxiv_query")

        if st.button("Search", key="arxiv_search_btn", disabled=not query):
            with st.spinner("Searching ArXiv..."):
                try:
                    results = api_post("/arxiv/search", json_data={"query": query, "max_results": 5}, headers=headers, timeout=30)
                    st.session_state.arxiv_results = results
                except Exception as e:
                    st.error(f"Search failed: {e}")

        # Display search results
        if st.session_state.arxiv_results:
            st.markdown("---")
            st.subheader("Search Results")
            for i, paper in enumerate(st.session_state.arxiv_results):
                with st.container():
                    st.markdown(f"**{i+1}. {paper['title']}**")
                    st.caption(f"Authors: {', '.join(paper['authors'][:5])}{'...' if len(paper['authors']) > 5 else ''}")
                    st.caption(f"Published: {paper['published']}")
                    with st.expander("Abstract"):
                        st.write(paper['abstract'])
                    if st.button("Select & Index", key=f"arxiv_select_{i}"):
                        with st.spinner(f"Downloading and indexing: {paper['title'][:60]}..."):
                            try:
                                result = api_post(
                                    "/arxiv/download",
                                    json_data={"pdf_url": paper["pdf_url"], "title": paper["title"]},
                                    headers=headers,
                                    timeout=180,
                                )
                                st.session_state.ingested = True
                                st.session_state.ingest_result = result
                                st.session_state.arxiv_results = []
                                st.rerun()
                            except Exception as e:
                                st.error(f"Failed to index paper: {e}")
                    st.markdown("---")

    # ── Manual Upload Tab ──
    with upload_tab:
        uploaded_file = st.file_uploader("Upload a Research Paper (PDF)", type=["pdf"])
        if uploaded_file:
            if st.button("Index Paper", key="index_btn"):
                with st.spinner("Indexing paper... (uploading to Pinecone, building hybrid retriever)"):
                    try:
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                        result = api_post("/upload", files=files, timeout=180, headers=headers)
                        st.session_state.ingested = True
                        st.session_state.ingest_result = result
                        st.success(
                            f"Indexed **{result['filename']}**: "
                            f"{result['total_chunks']} chunks "
                            f"({result['text_chunks']} text, {result['table_chunks']} tables, "
                            f"{result['image_chunks']} images) from {result['pages_processed']} pages"
                        )
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")


# ── Analysis Tab ──────────────────────────────────────────────────────────────

def render_analysis_tab(headers: dict):
    """Render the section-based analysis tab with background-job polling."""
    st.subheader("Paper Analysis")
    st.caption(
        "Three focused agents analyze your paper: "
        "Summarizer → Technical Analyst → Impact Assessor"
    )

    # Start a new analysis job
    if st.button("Run Analysis", key="analyze_btn", disabled=not st.session_state.ingested):
        try:
            resp = api_post("/analyze", json_data={}, headers=headers, timeout=30)
            st.session_state.analysis_job_id = resp["job_id"]
            st.session_state.analysis_result = None
            st.rerun()
        except Exception as e:
            st.error(f"Failed to start analysis: {e}")

    # Poll for job completion
    job_id = st.session_state.get("analysis_job_id")
    if job_id and not st.session_state.analysis_result:
        try:
            status = api_get(f"/analyze/{job_id}", headers=headers)
            if status["status"] == "done":
                st.session_state.analysis_result = status["result"]
                st.session_state.analysis_job_id = None
                st.rerun()
            elif status["status"] == "error":
                st.error(f"Analysis failed: {status.get('error', 'Unknown error')}")
                st.session_state.analysis_job_id = None
            else:
                st.info("Analysis running... (1-2 minutes). Page will refresh automatically.")
                time.sleep(4)
                st.rerun()
        except Exception as e:
            st.error(f"Polling failed: {e}")
            st.session_state.analysis_job_id = None

    if st.session_state.analysis_result:
        result = st.session_state.analysis_result

        # Latency info
        total_ms = result.get("total_latency_ms", 0)
        if total_ms:
            st.success(f"Analysis complete — Total: {total_ms/1000:.1f}s")

        paper_name = result.get("paper_name", "Paper")
        st.markdown(f"### Analysis: {paper_name}")

        # ── Summary ──
        st.markdown("#### Summary")
        st.write(result.get("summary", "_No summary available_"))

        # ── Key Findings ──
        st.markdown("#### Key Findings")
        key_findings = result.get("key_findings", [])
        if key_findings:
            for i, finding in enumerate(key_findings, 1):
                st.markdown(f"**{i}.** {finding}")
        else:
            st.write("_No key findings extracted_")

        # ── Methodology ──
        st.markdown("#### Methodology")
        st.write(result.get("methodology", "_No methodology details available_"))

        # ── Technical Details ──
        st.markdown("#### Technical Details")
        st.write(result.get("technical_details", "_No technical details available_"))

        # ── Broader Impact & Future Directions ──
        st.markdown("#### Broader Impact & Future Directions")
        st.write(result.get("broader_impact_and_future_directions", "_No impact analysis available_"))

        # ── Strengths ──
        st.markdown("#### Strengths")
        strengths = result.get("strengths", [])
        if strengths:
            for s in strengths:
                st.markdown(f"- {s}")
        else:
            st.write("_No strengths identified_")

        # ── Limitations ──
        st.markdown("#### Limitations")
        limitations = result.get("limitations", [])
        if limitations:
            for lim in limitations:
                st.markdown(f"- {lim}")
        else:
            st.write("_No limitations identified_")

        # ── Raw Agent Outputs (collapsible) ──
        agent_outputs = result.get("agent_outputs", {})
        if agent_outputs:
            st.divider()
            with st.expander("Raw Agent Outputs"):
                for agent_name, output in agent_outputs.items():
                    st.markdown(f"**{agent_name}**")
                    st.text(output[:2000] + "..." if len(output) > 2000 else output)
                    st.divider()


# ── Chat Tab ──────────────────────────────────────────────────────────────────

def render_chat_tab(headers: dict):
    """Render the interactive chat tab with source citations."""
    st.subheader("Chat with the Paper")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "sources" in msg:
                with st.expander("View Sources"):
                    for i, src in enumerate(msg["sources"]):
                        # NEW FEATURE: Citation + Evidence Grounding
                        chunk_id = src.get("chunk_id", f"source_{i}")
                        section = src.get("section_title", "")
                        header = f"**[{chunk_id}]** (Page {src['page']}, Type: {src['type']}"
                        if section:
                            header += f", Section: {section}"
                        header += ")"
                        st.markdown(header)
                        content = src["content"]
                        st.text(content[:300] + "..." if len(content) > 300 else content)
                        st.divider()

    # Chat input
    if prompt := st.chat_input(
        "Ask a question about the paper...",
        disabled=not st.session_state.ingested,
    ):
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # Generate response via backend
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = api_post("/query", json_data={"query": prompt}, headers=headers)
                    st.write(result["response"])

                    sources = result.get("sources", [])
                    if sources:
                        with st.expander("View Sources"):
                            for i, src in enumerate(sources):
                                # NEW FEATURE: Citation + Evidence Grounding
                                chunk_id = src.get("chunk_id", f"source_{i}")
                                section = src.get("section_title", "")
                                header = f"**[{chunk_id}]** (Page {src['page']}, Type: {src['type']}"
                                if section:
                                    header += f", Section: {section}"
                                header += ")"
                                st.markdown(header)
                                content = src["content"]
                                st.text(
                                    content[:300] + "..." if len(content) > 300 else content
                                )
                                st.divider()

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": result["response"],
                            "sources": sources,
                        }
                    )
                except Exception as e:
                    st.error(f"Query failed: {e}")

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("Clear Chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()


# ── NEW FEATURE: Comparison Tab ───────────────────────────────────────────────

def render_comparison_tab(headers: dict):
    """Render the cross-paper comparison tab."""
    st.subheader("Compare Papers")
    st.caption(
        "NEW FEATURE: Compare multiple indexed papers to identify similarities, "
        "differences, and unique contributions."
    )
    
    # Fetch indexed papers
    try:
        papers = api_get("/papers", headers=headers)
    except Exception as e:
        st.error(f"Failed to fetch papers: {e}")
        papers = []
    
    if len(papers) < 2:
        st.info(
            f"📄 {len(papers)} paper(s) indexed. "
            "Upload at least 2 papers to enable comparison."
        )
        st.markdown("**To compare papers:**")
        st.markdown("1. Upload and index multiple papers (each gets a unique paper ID)")
        st.markdown("2. Select papers to compare")
        st.markdown("3. Optionally add a focus query")
        
        if papers:
            st.markdown("**Currently indexed:**")
            for p in papers:
                st.markdown(f"- `{p['paper_id']}`: {p['paper_name']} ({p['total_chunks']} chunks)")
        return
    
    # Display indexed papers
    st.markdown("**Indexed Papers:**")
    paper_options = {f"{p['paper_name']} ({p['paper_id']})": p['paper_id'] for p in papers}
    
    selected_papers = st.multiselect(
        "Select papers to compare (minimum 2)",
        options=list(paper_options.keys()),
        default=list(paper_options.keys())[:2] if len(papers) >= 2 else [],
        key="compare_papers_select",
    )
    
    focus_query = st.text_input(
        "Focus query (optional)",
        placeholder="e.g., methodology differences, performance comparison",
        key="compare_focus_query",
    )
    
    if st.button("Compare Papers", key="compare_btn", disabled=len(selected_papers) < 2):
        selected_ids = [paper_options[name] for name in selected_papers]
        
        with st.spinner("Comparing papers..."):
            try:
                result = api_post(
                    "/compare",
                    json_data={"paper_ids": selected_ids, "query": focus_query},
                    headers=headers,
                    timeout=120,
                )
                
                st.success(f"Comparison complete ({result.get('latency_ms', 0)/1000:.1f}s)")
                
                comparison = result.get("comparison", {})
                if comparison:
                    # Similarities
                    st.markdown("### 🔗 Similarities")
                    similarities = comparison.get("similarities", [])
                    if similarities:
                        for sim in similarities:
                            st.markdown(f"✅ {sim}")
                    else:
                        st.write("_No similarities identified_")
                    
                    # Differences
                    st.markdown("### ⚡ Differences")
                    differences = comparison.get("differences", [])
                    if differences:
                        for diff in differences:
                            st.markdown(f"🔸 {diff}")
                    else:
                        st.write("_No differences identified_")
                    
                    # Novelty Summary
                    if comparison.get("novelty_summary"):
                        st.markdown("### 🎯 Novelty Summary")
                        st.write(comparison["novelty_summary"])
                    
                    # Methodology Comparison
                    if comparison.get("methodology_comparison"):
                        st.markdown("### 🔬 Methodology Comparison")
                        st.write(comparison["methodology_comparison"])
                    
                    # Results Comparison
                    if comparison.get("results_comparison"):
                        st.markdown("### 📊 Results Comparison")
                        st.write(comparison["results_comparison"])
                    
                    # Recommendation
                    if comparison.get("recommendation"):
                        st.markdown("### 💡 Recommendation")
                        st.info(comparison["recommendation"])
                
                # Raw output
                with st.expander("Raw Comparison Output"):
                    st.text(result.get("raw_output", ""))
                
                # Parsing errors
                if result.get("parsing_errors"):
                    with st.expander("⚠️ Parsing Notes"):
                        for err in result["parsing_errors"]:
                            st.caption(err)
                            
            except Exception as e:
                st.error(f"Comparison failed: {e}")


# ── NEW FEATURE: Cache Stats Widget ───────────────────────────────────────────

def render_cache_widget(headers: dict):
    """Render cache statistics in the sidebar."""
    try:
        stats = api_get("/cache/stats", headers=headers)
        
        with st.sidebar.expander("🗄️ Semantic Cache"):
            col1, col2 = st.columns(2)
            col1.metric("Hits", stats.get("hits", 0))
            col2.metric("Rate", f"{stats.get('hit_rate', 0)*100:.1f}%")
            
            st.caption(f"Entries: {stats.get('total_entries', 0)}")
            
            cache_enabled = st.checkbox(
                "Enable Cache",
                value=stats.get("enabled", True),
                key="cache_toggle",
            )
            
            # Toggle cache if changed
            if cache_enabled != stats.get("enabled", True):
                try:
                    api_post(f"/cache/toggle?enabled={cache_enabled}", headers=headers)
                except Exception:
                    pass
            
            if st.button("Clear Cache", key="clear_cache_btn"):
                try:
                    api_post("/cache/clear", headers=headers)
                    st.success("Cache cleared")
                except Exception as e:
                    st.error(f"Failed: {e}")
                    
    except Exception:
        pass  # Cache widget is optional


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    """Main Streamlit application entry point."""
    init_session_state()

    st.title("ResearchMind")
    st.caption("Research Paper Analysis with RAG + Multi-Agent Systems")

    # Sidebar configuration
    config = render_sidebar()

    # Validate required API keys
    if not config["groq_api_key"] or not config["cohere_api_key"] or not config["pinecone_api_key"]:
        st.warning("Enter your Groq, Cohere, and Pinecone API keys in the sidebar to get started.")
        return

    # Session header sent on every request — isolates this browser tab on the backend
    headers = {"x-session-id": st.session_state.session_id}

    # Configure backend (only re-sends when keys/settings actually change)
    configure_backend(config, headers)
    
    # NEW FEATURE: Semantic Cache - Show cache stats in sidebar
    render_cache_widget(headers)

    # Paper discovery (ArXiv search + manual upload)
    render_upload_section(headers)

    # Analysis, Chat, and Comparison tabs (shown after indexing)
    if st.session_state.ingested:
        tab_analysis, tab_chat, tab_compare = st.tabs([
            "Paper Analysis",
            "Chat with Paper",
            "Compare Papers",
        ])

        with tab_analysis:
            render_analysis_tab(headers)

        with tab_chat:
            render_chat_tab(headers)

        with tab_compare:
            render_comparison_tab(headers)


if __name__ == "__main__":
    main()
