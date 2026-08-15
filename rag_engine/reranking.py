from sentence_transformers import CrossEncoder
from rag_engine.config import RERANKER_MODEL, FINAL_TOP_K_PER_QUERY
from rag_engine.retrieval import normalize_text

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        print("\nLoading reranker...")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print("Reranker loaded.")
    return _reranker


def rerank_documents(query, documents, metadatas, distances):
    """
    Rerank retrieved documents using a CrossEncoder.
    """
    if not documents:
        return []

    reranker = get_reranker()
    pairs = [[query, doc] for doc in documents]
    scores = reranker.predict(pairs, show_progress_bar=False)

    ranked_results = []
    for doc, metadata, distance, score in zip(documents, metadatas, distances, scores):
        ranked_results.append(
            {
                "document": normalize_text(doc),
                "metadata": metadata or {},
                "distance": float(distance),
                "score": float(score),
                "query": query,
            }
        )

    ranked_results.sort(key=lambda item: item["score"], reverse=True)
    return ranked_results[:FINAL_TOP_K_PER_QUERY]
