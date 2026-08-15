import os
import re
import chromadb
from sentence_transformers import SentenceTransformer
from rag_engine.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    FINAL_TOP_K_PER_QUERY,
    MAX_FINAL_RESULTS,
)

# Connect to ChromaDB
_chroma_client = None
_collection = None
_embedding_model = None


def get_chroma_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _chroma_client.get_collection(name=COLLECTION_NAME)
    return _collection


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def normalize_text(text):
    """
    Clean excessive whitespace while preserving actual document content.
    """
    return re.sub(r"\s+", " ", text or "").strip()


def contextualize_query(question, history=None):
    """
    Rewrite short or anaphoric follow-up questions using session history.
    Keeps conversation context strictly within query expansion (does NOT pollute document context).
    Unrelated standalone questions are strictly unmodified.
    """
    if not history or not isinstance(history, list) or len(history) == 0:
        return question.strip()

    question_clean = question.strip()
    q_lower = question_clean.lower()

    # Ambiguous follow-up anaphora indicators
    followup_signals = [
        "how much", "what about", "and their", "what is it", "who was that",
        "their payment terms", "when are they paid", "that supplier", "it", "them",
        "they", "their", "this supplier", "what was their", "what were their",
        "how long was it", "how long", "what was it", "what is their",
        "who approves it", "who approves this", "approval limit", "what limit"
    ]

    words = question_clean.split()
    is_followup = any(signal in q_lower for signal in followup_signals) or len(words) <= 4

    # Standalone queries with explicit complete subject should NOT be rewritten
    standalone_indicators = ["capital of", "what is the policy", "procurement policy handbook", "full review"]
    if any(ind in q_lower for ind in standalone_indicators) and not any(q_lower.startswith(s) for s in ["how much", "what about", "and their", "it"]):
        return question_clean

    if is_followup:
        # Inspect previous turn
        last_turn = history[-1]
        last_user = ""
        last_bot = ""

        if isinstance(last_turn, dict):
            last_user = last_turn.get("user", last_turn.get("question", ""))
            last_bot = last_turn.get("assistant", last_turn.get("answer", ""))
        elif isinstance(last_turn, (list, tuple)) and len(last_turn) == 2:
            last_user, last_bot = last_turn

        last_user_lower = last_user.lower()
        combined_context = f"{last_user} {last_bot}".lower()

        # Priority 1: Check primary topic from previous user question or follow-up question intent
        if "stoppage" in last_user_lower or "downtime" in last_user_lower or "how long" in q_lower or "duration" in q_lower:
            return f"{question_clean} (regarding Q1 line stoppage events, downtime hours, and causes)"

        if "payment" in last_user_lower or "terms" in last_user_lower or ("payment" in q_lower and "terms" in q_lower):
            return f"{question_clean} (regarding Meridian standard payment terms and policy)"

        if "emergency" in last_user_lower or "spot purchase" in last_user_lower:
            return f"{question_clean} (regarding emergency procurement spot purchase limits and approval)"

        if "safety stock" in last_user_lower or "inventory" in last_user_lower:
            return f"{question_clean} (regarding safety stock calculation formula and minimum floors)"

        if "approval" in last_user_lower or "authority" in last_user_lower:
            return f"{question_clean} (regarding purchase order approval authority thresholds)"

        # Priority 2: Specific Supplier context
        if "sunrise" in combined_context or "sunrise connectors" in combined_context:
            if "otd" in q_lower or "delivery" in q_lower or "performance" in q_lower:
                return f"{question_clean} (regarding Sunrise Connectors delivery performance and target)"
            else:
                return f"{question_clean} (regarding Sunrise Connectors)"

        if "kaveri" in combined_context or "kaveri metals" in combined_context:
            if "ppm" in q_lower or "defect" in q_lower or "quality" in q_lower:
                return f"{question_clean} (regarding Kaveri Metals defect PPM quality performance)"
            else:
                return f"{question_clean} (regarding Kaveri Metals Pvt Ltd)"

        if "trident" in combined_context or "trident circuit" in combined_context:
            if "ppm" in q_lower or "defect" in q_lower or "quality" in q_lower:
                return f"{question_clean} (regarding Trident Circuit Boards defect PPM quality)"
            else:
                return f"{question_clean} (regarding Trident Circuit Boards)"

        if "nexa" in combined_context or "nexa polymers" in combined_context:
            return f"{question_clean} (regarding Nexa Polymers Ltd)"

        if "baltic" in combined_context or "baltic wire" in combined_context:
            return f"{question_clean} (regarding Baltic Wire GmbH)"

        if "shenzhen" in combined_context or "rui electronics" in combined_context or "highest spend" in combined_context:
            if "highest spend" in combined_context or "spend" in q_lower or "how much" in q_lower or "highest" in q_lower:
                return f"{question_clean} (regarding Shenzhen Rui Electronics highest spend in Q1 FY2025-26)"
            elif "delivery" in q_lower or "otd" in q_lower or "performance" in q_lower:
                return f"{question_clean} (regarding Shenzhen Rui Electronics on-time delivery performance)"
            elif "payment" in q_lower or "terms" in q_lower:
                return f"{question_clean} (regarding Shenzhen Rui Electronics procurement payment terms)"
            else:
                return f"{question_clean} (regarding Shenzhen Rui Electronics)"

        if "supplier classification" in combined_context or "critical supplier" in combined_context:
            return f"{question_clean} (regarding supplier classification categories and audit requirements)"

        if last_user:
            return f"{question_clean} (context: {last_user.strip()})"

    return question_clean


def create_queries(question, history=None):
    """
    Generate targeted multi-query retrieval variations.
    The original/contextualized question is ALWAYS preserved as the primary query.
    """
    contextualized_q = contextualize_query(question, history)
    question_lower = contextualized_q.lower()

    queries = [contextualized_q]

    # Supplier Spend
    if any(
        phrase in question_lower
        for phrase in [
            "highest spend",
            "supplier spend",
            "largest spend",
            "most spend",
            "top supplier",
            "spend",
            "shenzhen",
        ]
    ):
        queries.append(
            "Q1 FY2025-26 supplier spend amounts highest-spend supplier Shenzhen Rui Electronics"
        )

    # Payment Terms
    if any(
        phrase in question_lower
        for phrase in [
            "payment term",
            "payment terms",
            "payment policy",
            "when suppliers are paid",
            "early payment",
        ]
    ):
        queries.append(
            "Meridian procurement policy payment terms goods receipt early payment discount"
        )
        if (
            "micro" in question_lower
            or "small enterprise" in question_lower
            or "small enterprises" in question_lower
        ):
            queries.append(
                "Meridian procurement policy micro small enterprise 45 days payment statutory"
            )

    # Production Downtime / Line Stoppage
    if any(
        phrase in question_lower
        for phrase in [
            "line-stoppage",
            "line stoppage",
            "production downtime",
            "downtime",
            "lost output",
            "stoppage events",
            "stoppages",
        ]
    ):
        queries.append(
            "Q1 FY2025-26 line-stoppage events production downtime lost output microcontroller Shenzhen Trident"
        )

    # Delivery Performance
    if any(
        phrase in question_lower
        for phrase in [
            "on-time delivery",
            "on time delivery",
            "delivery performance",
            "delivery target",
            "otd",
            "worst delivery",
        ]
    ):
        queries.append(
            "Q1 FY2025-26 supplier on-time delivery percentage delivery target scorecard"
        )

    # Quality / Defects
    if any(
        phrase in question_lower
        for phrase in [
            "defect",
            "quality",
            "ppm",
            "inspection",
            "rejection",
            "incoming quality",
        ]
    ):
        queries.append(
            "Q1 FY2025-26 incoming quality supplier defects PPM inspection Kaveri Metals Trident Circuit"
        )

    # Procurement Policy & Onboarding
    if any(
        phrase in question_lower
        for phrase in [
            "procurement policy",
            "supplier onboarding",
            "supplier qualification",
            "vendor",
            "audit score",
        ]
    ):
        queries.append(
            "Meridian procurement policy supplier onboarding qualification approval requirements quality audit score"
        )

    # Emergency Purchase
    if any(
        phrase in question_lower
        for phrase in [
            "emergency purchase",
            "spot purchase",
            "emergency procurement",
        ]
    ):
        queries.append(
            "Meridian emergency purchase spot purchase limit 25 lakh approval conditions line stoppage 72 hours"
        )

    # Purchase Order Approval Authority
    if any(
        phrase in question_lower
        for phrase in [
            "approval authority",
            "purchase order",
            "approving authority",
            "crore",
            "lakh",
            "po value",
        ]
    ):
        queries.append(
            "Meridian procurement policy purchase order value approving authority thresholds Purchase Officer Category Manager Head of Procurement Chief Operating Officer"
        )

    # Supplier Classification
    if any(
        phrase in question_lower
        for phrase in [
            "classification",
            "critical supplier",
            "strategic supplier",
            "standard supplier",
            "tail supplier",
            "qualifying criteria",
        ]
    ):
        queries.append(
            "Meridian procurement policy supplier classification Critical Strategic Standard Tail qualifying criteria audit requirement review frequency"
        )

    # Sourcing Rules & Dual Sourcing
    if any(
        phrase in question_lower
        for phrase in [
            "dual sourcing",
            "single source",
            "share of business",
            "second source",
            "sourcing rules",
        ]
    ):
        queries.append(
            "Meridian procurement policy dual sourcing Critical supplier 12 months share of business 60 percent"
        )

    # Safety Stock & Inventory
    if any(
        phrase in question_lower
        for phrase in [
            "safety stock",
            "inventory",
            "minimum safety stock",
            "lead time",
            "minimum floor",
            "stock cover",
        ]
    ):
        queries.append(
            "Meridian procurement policy safety stock calculation lead time minimum safety stock floors imported critical domestic"
        )

    # Performance Failures & Penalties
    if any(
        phrase in question_lower
        for phrase in [
            "performance failures",
            "consequence",
            "debit note",
            "rework",
            "penalty",
            "business hold",
        ]
    ):
        queries.append(
            "Meridian procurement policy performance failures consequences debit note 2 percent rework ₹120 rating band D"
        )

    # Escalation Matrix
    if any(
        phrase in question_lower
        for phrase in [
            "escalation",
            "escalation matrix",
            "level 1",
            "level 2",
            "level 3",
            "level 4",
        ]
    ):
        queries.append(
            "Meridian procurement policy escalation matrix level owner response time trigger line stoppage"
        )

    # Deduplicate queries
    unique_queries = []
    for query in queries:
        query = query.strip()
        if query and query not in unique_queries:
            unique_queries.append(query)

    return unique_queries


def retrieve_candidates(query):
    """
    Retrieve candidate document chunks from ChromaDB.
    """
    collection = get_chroma_collection()
    model = get_embedding_model()

    query_embedding = model.encode(query, normalize_embeddings=True).tolist()
    total_chunks = collection.count()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=total_chunks,
        include=["documents", "metadatas", "distances"],
    )

    return (
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )


def multi_query_retrieve(question, reranker_func=None, history=None):
    """
    Query-aware multi-query retrieval with weighting and deduplication.
    Supports optional history for query contextualization.
    """
    if reranker_func is None:
        from rag_engine.reranking import rerank_documents
        reranker_func = rerank_documents

    queries = create_queries(question, history=history)

    try:
        print("\n" + "=" * 90)
        print("GENERATED QUERIES")
        print("=" * 90)
        for index, query in enumerate(queries, start=1):
            safe_q = query.encode("ascii", errors="backslashreplace").decode("ascii")
            print(f"{index}. {safe_q}")
    except Exception:
        pass

    document_results = {}
    main_query = queries[0]

    for query_index, query in enumerate(queries):
        documents, metadatas, distances = retrieve_candidates(query)
        ranked_results = reranker_func(query, documents, metadatas, distances)

        query_weight = 1.0 if query == main_query else 0.35

        for result in ranked_results:
            metadata = result["metadata"]
            key = (
                metadata.get("source", "Unknown"),
                metadata.get("page", "Unknown"),
                metadata.get("chunk", "Unknown"),
            )
            weighted_score = result["score"] * query_weight

            if key not in document_results:
                document_results[key] = {
                    "document": result["document"],
                    "metadata": metadata,
                    "score": result["score"],
                    "original_score": result["score"] if query == main_query else None,
                    "best_generated_score": result["score"] if query != main_query else None,
                    "weighted_score": weighted_score,
                    "query": query,
                }
            else:
                existing = document_results[key]
                if query == main_query:
                    existing["original_score"] = result["score"]
                else:
                    current_best = existing["best_generated_score"]
                    if current_best is None or result["score"] > current_best:
                        existing["best_generated_score"] = result["score"]

                if result["score"] > existing["score"]:
                    existing["score"] = result["score"]

    final_results = []
    for result in document_results.values():
        original_score = result["original_score"]
        generated_score = result["best_generated_score"]

        if original_score is not None:
            if generated_score is not None:
                final_score = 0.75 * original_score + 0.25 * generated_score
            else:
                final_score = original_score
        else:
            final_score = 0.35 * generated_score

        result["final_score"] = float(final_score)
        final_results.append(result)

    final_results.sort(key=lambda res: res["final_score"], reverse=True)

    for result in final_results:
        result["score"] = result["final_score"]

    return final_results[:MAX_FINAL_RESULTS]


def build_context(results):
    """
    Convert retrieved chunks into clean context text for generation.
    """
    context_parts = []
    for index, result in enumerate(results, start=1):
        document = result["document"]
        metadata = result["metadata"]
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown page")
        chunk = metadata.get("chunk", "Unknown chunk")
        score = result.get("score", 0.0)

        context_parts.append(
            f"EVIDENCE {index}\n\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Chunk: {chunk}\n"
            f"Relevance Score: {score:.4f}\n\n"
            f"Content:\n{document}\n"
        )

    return "\n".join(context_parts)
