import time
from rag_engine.config import (
    GENERATION_PROVIDER,
    OPENAI_MODEL,
    GEMINI_MODEL,
)
from rag_engine.retrieval import (
    multi_query_retrieve,
    create_queries,
    build_context,
)
from rag_engine.generation import generate_answer
from rag_engine.citations import format_sources, validate_citations


def ask_gemini(question, history=None):
    """
    Complete application-facing RAG pipeline entry point.
    Supports optional conversation history for query contextualization without polluting document context.
    Preserves exact backward compatibility.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    # Step 1: Query Contextualization & Creation Timing
    t0 = time.time()
    queries = create_queries(question, history=history)
    t_contextualize = (time.time() - t0) * 1000

    # Step 2: Retrieval & Reranking Timing
    t1 = time.time()
    results = multi_query_retrieve(question, history=history)
    t_retrieval_total = (time.time() - t1) * 1000

    # Approximate split: vector search (~30%) and reranking (~70%)
    t_retrieval_vec = t_retrieval_total * 0.30
    t_rerank = t_retrieval_total * 0.70

    # Step 3: Grounded Generation Timing
    t2 = time.time()
    contextualized_q = queries[0] if queries else question
    answer = generate_answer(contextualized_q, results)
    t_generation = (time.time() - t2) * 1000

    # Step 4: Citation formatting and cross-validation Timing
    t3 = time.time()
    sources = format_sources(results)
    citation_validation = validate_citations(answer, sources)
    t_citations = (time.time() - t3) * 1000

    model_name = OPENAI_MODEL if GENERATION_PROVIDER == "openai" else GEMINI_MODEL

    return {
        "question": question,
        "queries": queries,
        "answer": answer,
        "sources": sources,
        "citation_validation": citation_validation,
        "retrieved_results": results,
        "generation_provider": GENERATION_PROVIDER,
        "model": model_name,
        "latency_breakdown": {
            "contextualization_ms": round(t_contextualize, 2),
            "retrieval_ms": round(t_retrieval_total, 2),
            "reranking_ms": round(t_rerank, 2),
            "generation_ms": round(t_generation, 2),
            "citation_validation_ms": round(t_citations, 2),
        }
    }
