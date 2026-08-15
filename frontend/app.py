import os
import sys
import streamlit as st
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import SupplyChainAPIClient

# Initialize API Client
API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
api_client = SupplyChainAPIClient(base_url=API_URL)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Supply Chain Intelligence RAG",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# INITIALIZE SESSION STATE
# -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "turn_history" not in st.session_state:
    st.session_state.turn_history = []

# -----------------------------------------------------------------------------
# ENTERPRISE STYLING (CSS)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Dark enterprise theme overrides */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Header styling */
    .header-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }

    .main-title {
        color: #38bdf8;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin-bottom: 0.25rem;
    }

    .sub-title {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 400;
    }

    /* Badges */
    .badge-grounded {
        background-color: #064e3b;
        color: #34d399;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        display: inline-block;
        border: 1px solid #059669;
    }

    .badge-latency {
        background-color: #1e1b4b;
        color: #818cf8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        display: inline-block;
        border: 1px solid #4338ca;
    }

    .badge-verified {
        background-color: #0c4a6e;
        color: #38bdf8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        display: inline-block;
        border: 1px solid #0284c7;
    }

    /* Citation cards */
    .source-card {
        background-color: #1e293b;
        border-left: 4px solid #38bdf8;
        border-radius: 4px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }

    /* Chat bubble container */
    .user-bubble {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .bot-bubble {
        background-color: #0f172a;
        border: 1px solid #38bdf8;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# SIDEBAR: SYSTEM HEALTH & KNOWLEDGE BASE METRICS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ System Status")
    health = api_client.get_health()

    if health.get("status") == "healthy":
        st.markdown("<span class='badge-grounded'>● System Online</span>", unsafe_allow_html=True)
    else:
        st.error("Backend Offline")

    st.markdown("---")
    st.markdown("### 📊 Knowledge Base")
    st.markdown(f"**Indexed Chunks:** `{health.get('total_chunks', 0)}`")
    st.markdown(f"**Embedding Model:** `{health.get('embedding_model', 'N/A')}`")
    st.markdown(f"**ChromaDB Status:** `{health.get('chroma_status', 'N/A')}`")
    st.markdown(f"**Generation Provider:** `{health.get('generation_provider', 'openai').upper()}`")
    st.markdown(f"**Generation Model:** `{health.get('generation_model', 'gpt-4o-mini')}`")
    st.markdown(f"**API Version:** `{health.get('version', '1.0.0')}`")

    st.markdown("---")
    st.markdown("### 💬 Conversation Control")
    if st.button("Clear Chat Session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.turn_history = []
        st.rerun()

# -----------------------------------------------------------------------------
# HEADER BANNER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="header-box">
        <div class="main-title">Supply Chain Intelligence Platform</div>
        <div class="sub-title">Enterprise Decision-Support System · Grounded Document Retrieval & Citation Engine</div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# RENDER CHAT HISTORY
# -----------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["answer"])

            # Metadata Badges
            val = msg.get("citation_validation", {})
            lat = msg.get("latency", {})
            col_b1, col_b2 = st.columns([1, 1])
            with col_b1:
                ratio = val.get('grounded_ratio', 1.0)
                st.markdown(
                    f"<span class='badge-grounded'>✓ Grounded: {ratio*100:.0f}% · Verified Evidence</span>",
                    unsafe_allow_html=True
                )
            with col_b2:
                gen_time_str = f" (Gen: {lat.get('generation_ms', 0):.0f} ms)" if lat.get('generation_ms') else ""
                st.markdown(
                    f"<span class='badge-latency'>⏱ Latency: {lat.get('total_ms', 0):.0f} ms{gen_time_str}</span>",
                    unsafe_allow_html=True
                )

            # Sources & Citations Tab
            sources = msg.get("sources", [])
            if sources:
                with st.expander("📄 Document Sources & Citations", expanded=False):
                    for idx, src in enumerate(sources, start=1):
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <strong>[{idx}] {src['source']}</strong> · Page {src['page']} · Chunk {src['chunk']}<br>
                                <em>Relevance Score:</em> <code>{src['score']:.4f}</code>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            # Evidence Chunks Tab
            retrieved = msg.get("retrieved_results", [])
            if retrieved:
                with st.expander("🔍 Retrieved Evidence Context (Auditing)", expanded=False):
                    for idx, item in enumerate(retrieved, start=1):
                        meta = item.get("metadata", {})
                        st.markdown(f"**Evidence Chunk #{idx}** (Source: {meta.get('source')}, Page {meta.get('page')})")
                        st.code(item.get("document", "")[:400] + "...")

# -----------------------------------------------------------------------------
# CHAT INPUT & EXECUTION
# -----------------------------------------------------------------------------
if prompt := st.chat_input("Ask a question about your supply chain documents..."):
    # Render user prompt immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call FastAPI backend via api_client
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence & generating grounded response..."):
            try:
                response_data = api_client.query(
                    question=prompt,
                    history=st.session_state.turn_history
                )

                answer_text = response_data["answer"]
                st.markdown(answer_text)

                # Badges
                val = response_data.get("citation_validation", {})
                lat = response_data.get("latency", {})
                col_b1, col_b2 = st.columns([1, 1])
                with col_b1:
                    ratio = val.get('grounded_ratio', 1.0)
                    st.markdown(
                        f"<span class='badge-grounded'>✓ Grounded: {ratio*100:.0f}% · Verified Evidence</span>",
                        unsafe_allow_html=True
                    )
                with col_b2:
                    gen_time_str = f" (Gen: {lat.get('generation_ms', 0):.0f} ms)" if lat.get('generation_ms') else ""
                    st.markdown(
                        f"<span class='badge-latency'>⏱ Latency: {lat.get('total_ms', 0):.0f} ms{gen_time_str}</span>",
                        unsafe_allow_html=True
                    )

                # Sources
                sources = response_data.get("sources", [])
                if sources:
                    with st.expander("📄 Document Sources & Citations", expanded=True):
                        for idx, src in enumerate(sources, start=1):
                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <strong>[{idx}] {src['source']}</strong> · Page {src['page']} · Chunk {src['chunk']}<br>
                                    <em>Relevance Score:</em> <code>{src['score']:.4f}</code>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                # Retrieved raw context
                retrieved_chunks = response_data.get("retrieved_results", [])
                if retrieved_chunks:
                    with st.expander("🔍 Retrieved Evidence Context (Auditing)", expanded=False):
                        for idx, chunk_obj in enumerate(retrieved_chunks, start=1):
                            c_meta = chunk_obj.get("metadata", {})
                            st.markdown(f"**Evidence Chunk #{idx}** (Source: {c_meta.get('source')}, Page {c_meta.get('page')})")
                            st.code(chunk_obj.get("document", "")[:400] + "...")

                # Append assistant response to session messages
                st.session_state.messages.append({
                    "role": "assistant",
                    "answer": answer_text,
                    "sources": sources,
                    "citation_validation": val,
                    "latency": lat,
                    "retrieved_results": retrieved_chunks
                })

                # Append turn to turn history for session contextualization
                st.session_state.turn_history.append({
                    "user": prompt,
                    "assistant": answer_text
                })

            except ValueError as ve:
                st.warning(f"Validation Error: {ve}")
            except RuntimeError as re_err:
                st.error(f"Service Error: {re_err}")
            except Exception as e:
                st.error(f"Unexpected Error: {e}")
