import streamlit as st

from rag import ask_gemini


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Supply Chain Intelligence Assistant",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Header */
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        opacity: 0.75;
        margin-bottom: 1.5rem;
    }

    /* Answer box */
    .answer-box {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 0.5rem;
        margin-bottom: 1.5rem;
    }

    /* Source cards */
    .source-card {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 0.6rem;
    }

    /* Sidebar */
    .sidebar-title {
        font-size: 1.25rem;
        font-weight: 650;
    }

    .info-label {
        font-weight: 600;
    }

    /* Small badge */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-bottom: 0.8rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📦 Supply Chain Intelligence Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Ask questions about Meridian's supply-chain documents
        using Retrieval-Augmented Generation (RAG).
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="badge">🔎 Grounded document-based Q&A</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# MAIN LAYOUT
# ============================================================

left_col, right_col = st.columns([2.5, 1])


# ============================================================
# QUESTION SECTION
# ============================================================

with left_col:

    st.subheader("💬 Ask a Question")

    question = st.text_area(
        "Enter your question",
        placeholder=(
            "Example:\n"
            "Which supplier had the highest spend in Q1 FY2025-26?"
        ),
        height=110,
        label_visibility="collapsed"
    )

    st.caption(
        "Ask questions about supplier performance, procurement policy, "
        "quality, delivery, costs, and other indexed information."
    )

    ask_button = st.button(
        "🔍 Ask Question",
        type="primary",
        use_container_width=True
    )


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

with right_col:

    st.subheader("💡 Try These")

    example_questions = [
        "Which supplier had the highest spend in Q1?",
        "How many line stoppages occurred?",
        "What is the approval authority for ₹1.4 crore?",
        "What are the supplier classification categories?",
    ]

    for example in example_questions:

        if st.button(
            example,
            use_container_width=True,
            key=f"example_{example}"
        ):
            question = example
            ask_button = True


# ============================================================
# PROCESS QUESTION
# ============================================================

if ask_button:

    if not question or not question.strip():

        st.warning(
            "⚠️ Please enter a question before clicking Ask."
        )

    else:

        st.divider()

        # ----------------------------------------------------
        # LOADING
        # ----------------------------------------------------

        with st.spinner(
            "🔎 Searching documents and generating answer..."
        ):

            try:

                result = ask_gemini(
                    question.strip()
                )

                answer = result.get(
                    "answer",
                    "No answer was returned."
                )

                sources = result.get(
                    "sources",
                    []
                )


                # ====================================================
                # ANSWER
                # ====================================================

                st.subheader("💡 Answer")

                st.markdown(
                    f"""
                    <div class="answer-box">
                        {answer}
                    </div>
                    """,
                    unsafe_allow_html=True
                )


                # ====================================================
                # SOURCES
                # ====================================================

                st.subheader(
                    f"📚 Retrieved Sources ({len(sources)})"
                )

                if not sources:

                    st.info(
                        "No document sources were returned for this answer."
                    )

                else:

                    for i, source in enumerate(
                        sources,
                        start=1
                    ):

                        metadata = source.get(
                            "metadata",
                            {}
                        )

                        document = metadata.get(
                            "source",
                            "Unknown document"
                        )

                        page = metadata.get(
                            "page",
                            "Unknown page"
                        )

                        chunk = metadata.get(
                            "chunk",
                            "Unknown chunk"
                        )

                        document_text = source.get(
                            "document",
                            "No source text available."
                        )

                        with st.expander(
                            f"📄 Source {i} — {document} | Page {page}"
                        ):

                            col1, col2 = st.columns(2)

                            with col1:

                                st.write(
                                    f"**Document:** {document}"
                                )

                            with col2:

                                st.write(
                                    f"**Page:** {page}"
                                )

                            st.write(
                                f"**Chunk:** {chunk}"
                            )

                            st.divider()

                            st.write(
                                document_text
                            )


            except Exception as e:

                st.error(
                    "❌ An error occurred while processing your question."
                )

                with st.expander(
                    "Show technical error"
                ):

                    st.exception(e)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">📊 System Information</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Current RAG system configuration"
    )

    st.divider()

    st.write(
        "📄 **Documents indexed:** 2"
    )

    st.write(
        "🗄️ **Vector database:** ChromaDB"
    )

    st.write(
        "🧠 **Embedding model:** all-MiniLM-L6-v2"
    )

    st.write(
        "🎯 **Reranker:** ms-marco-MiniLM-L-6-v2"
    )

    st.write(
        "🤖 **LLM:** Gemini"
    )

    st.divider()

    st.subheader("📚 Indexed Documents")

    st.caption(
        "The assistant currently works with the Meridian "
        "supply-chain documents."
    )

    st.write(
        "• Supply Chain Performance Review"
    )

    st.write(
        "• Procurement Policy Handbook"
    )

    st.divider()

    st.subheader("🔍 How It Works")

    st.caption(
        """
        1. Your question is converted into a search query.

        2. Relevant document chunks are retrieved.

        3. Retrieved chunks are reranked.

        4. Gemini generates a grounded answer.

        5. The supporting sources are displayed below.
        """
    )

    st.divider()

    st.caption(
        "AI Skills for the Future Project"
    )