"""
Backward-compatibility wrapper for rag_engine.
Preserves all legacy functions, configurations, and exports expected by existing code.
"""

from rag_engine.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    INITIAL_TOP_K,
    FINAL_TOP_K_PER_QUERY,
    MAX_FINAL_RESULTS,
    GENERATION_PROVIDER,
    OPENAI_MODEL,
    OPENAI_API_KEY,
    GEMINI_MODEL,
    GEMINI_API_KEY,
)

from rag_engine.retrieval import (
    get_chroma_collection,
    get_embedding_model,
    normalize_text,
    create_queries,
    retrieve_candidates,
    multi_query_retrieve,
    build_context,
)

# Alias for legacy compatibility
build_multi_query_retrieval = multi_query_retrieve

from rag_engine.reranking import (
    get_reranker,
    rerank_documents,
)

from rag_engine.grounding import (
    build_fallback_answer,
)

from rag_engine.generation import (
    get_gemini_client,
    generate_answer,
)

from rag_engine.openai_provider import (
    get_openai_client,
    generate_openai_answer,
)

from rag_engine.citations import (
    format_sources,
    validate_citations,
)

from rag_engine import ask_gemini

# Maintain legacy module-level variables
collection = get_chroma_collection()
embedding_model = get_embedding_model()
reranker = get_reranker()
client = get_gemini_client()
openai_client = get_openai_client()

if __name__ == "__main__":
    print("\n" + "=" * 90)
    print("SUPPLY CHAIN RAG TEST (WRAPPER)")
    print("=" * 90)

    question = (
        "Which supplier had the highest spend "
        "and what payment terms apply to that supplier?"
    )

    result = ask_gemini(question)

    print("\n" + "=" * 90)
    print("FINAL ANSWER")
    print("=" * 90)
    print(result["answer"])

    print("\n" + "=" * 90)
    print("SOURCES USED")
    print("=" * 90)
    for index, source in enumerate(result["sources"], start=1):
        print(
            f"{index}. {source['source']} | "
            f"Page {source['page']} | "
            f"Chunk {source['chunk']} | "
            f"Score {source['score']}"
        )

    print("\n" + "=" * 90)
    print("RAG PIPELINE COMPLETE")
    print("=" * 90)