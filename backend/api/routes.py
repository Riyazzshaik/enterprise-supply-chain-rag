import time
import logging

from fastapi import APIRouter, HTTPException, status
from backend.api.schemas import QueryRequest, QueryResponse, HealthResponse, LatencyInfo, CitationItem, CitationValidation
from rag_engine import ask_gemini
from rag_engine.retrieval import get_chroma_collection
from rag_engine.config import (
    EMBEDDING_MODEL,
    GENERATION_PROVIDER,
    OPENAI_MODEL,
    GEMINI_MODEL,
)

# Configure safe logging
logger = logging.getLogger("rag_api")
logger.setLevel(logging.INFO)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health():
    """
    Health check endpoint verifying system operational status, ChromaDB connectivity,
    and active generation provider/model.
    Does not expose sensitive credentials or local filesystem paths.
    """
    try:
        coll = get_chroma_collection()
        chunk_count = coll.count()
        chroma_status = "connected"
    except Exception as e:
        logger.error(f"Health check ChromaDB connection failure: {type(e).__name__}")
        chroma_status = "error"
        chunk_count = 0

    active_model = OPENAI_MODEL if GENERATION_PROVIDER == "openai" else GEMINI_MODEL

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        chroma_status=chroma_status,
        total_chunks=chunk_count,
        embedding_model=EMBEDDING_MODEL,
        generation_provider=GENERATION_PROVIDER,
        generation_model=active_model,
    )


@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Process supply chain RAG queries with grounded evidence generation, citations, and latency metrics.
    Sanitizes internal exception details to prevent information leakage.
    """
    start_api = time.time()
    try:
        # Format conversation history
        formatted_history = []
        if request.history:
            formatted_history = [{"user": h.user, "assistant": h.assistant} for h in request.history]

        start_rag = time.time()
        result = ask_gemini(request.question, history=formatted_history)
        rag_time_ms = (time.time() - start_rag) * 1000

        total_api_ms = (time.time() - start_api) * 1000
        api_overhead_ms = max(total_api_ms - rag_time_ms, 0.0)

        breakdown = result.get("latency_breakdown", {})

        latency_info = LatencyInfo(
            contextualization_ms=breakdown.get("contextualization_ms", 0.0),
            retrieval_ms=breakdown.get("retrieval_ms", round(rag_time_ms, 2)),
            reranking_ms=breakdown.get("reranking_ms", 0.0),
            generation_ms=breakdown.get("generation_ms", 0.0),
            citation_validation_ms=breakdown.get("citation_validation_ms", 0.0),
            api_ms=round(api_overhead_ms, 2),
            total_ms=round(total_api_ms, 2)
        )

        sources_data = [
            CitationItem(
                source=s["source"],
                page=s["page"],
                chunk=s["chunk"],
                score=s["score"],
                query=s.get("query", "")
            )
            for s in result.get("sources", [])
        ]

        val = result.get("citation_validation", {})
        cit_val = CitationValidation(
            valid=val.get("valid", True),
            total_sources=val.get("total_sources", len(sources_data)),
            matched_sources=val.get("matched_sources", []),
            grounded_ratio=val.get("grounded_ratio", 1.0)
        )

        logger.info(f"Query processed successfully. Latency: {total_api_ms:.2f}ms")

        return QueryResponse(
            question=result["question"],
            contextual_queries=result["queries"],
            answer=result["answer"],
            sources=sources_data,
            citation_validation=cit_val,
            latency=latency_info,
            generation_provider=result.get("generation_provider", GENERATION_PROVIDER),
            model=result.get("model", OPENAI_MODEL)
        )

    except ValueError as ve:
        logger.warning(f"Validation failure on RAG query: {type(ve).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid query input or payload parameters."
        )
    except Exception as err:
        # Log exact error category server-side without leaking raw internal stack traces or paths
        logger.error(f"RAG API Processing Error: {type(err).__name__} - {err}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the RAG request. Please verify query input."
        )
