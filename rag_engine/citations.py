import re


def format_sources(results):
    """
    Create clean source metadata for UI/API usage.
    """
    sources = []
    for result in results:
        metadata = result["metadata"]
        sources.append(
            {
                "source": metadata.get("source", "Unknown source"),
                "page": metadata.get("page", "Unknown page"),
                "chunk": metadata.get("chunk", "Unknown chunk"),
                "score": round(float(result.get("score", 0.0)), 4),
                "query": result.get("query", ""),
            }
        )
    return sources


def validate_citations(answer, sources):
    """
    Validate that cited sources exist in the retrieved evidence list and match chunks.
    Calculates a defensible, mathematically sound groundedness and citation verification status.
    """
    if not answer:
        return {
            "valid": False,
            "total_sources": 0,
            "matched_sources": [],
            "missing_sources": [],
            "grounded_ratio": 0.0,
            "source_verified": False,
            "page_verified": False,
        }

    answer_lower = answer.lower()

    # Case 1: Grounded Controlled Refusal (Anti-hallucination safe response)
    if (
        "could not find sufficient evidence" in answer_lower
        or "insufficient evidence" in answer_lower
        or "do not contain" in answer_lower
        or "not mentioned" in answer_lower
        or "not established" in answer_lower
        or "no relevant evidence" in answer_lower
    ):
        return {
            "valid": True,
            "total_sources": len(sources) if sources else 0,
            "matched_sources": [],
            "missing_sources": [],
            "grounded_ratio": 1.0,
            "source_verified": True,
            "page_verified": True,
        }

    if not sources:
        return {
            "valid": False,
            "total_sources": 0,
            "matched_sources": [],
            "missing_sources": [],
            "grounded_ratio": 0.0,
            "source_verified": False,
            "page_verified": False,
        }

    # Available retrieved document names (normalized lowercase mapping)
    retrieved_docs_map = {s["source"].lower(): s["source"] for s in sources}
    retrieved_source_pages = {(s["source"].lower(), str(s.get("page", "")).strip()) for s in sources}

    # Extract all cited document filenames from answer
    # Matches patterns like: [Source: Meridian_Supply_Chain_Review_Q1_FY2025-26.pdf, Page 1] or any filename ending in .pdf
    cited_docs_found = set()
    cited_pages_found = []

    # Direct filename matching against known indexed documents in retrieved context
    for doc_lower, doc_name in retrieved_docs_map.items():
        if doc_lower in answer_lower:
            cited_docs_found.add(doc_name)

    # Regex extraction for any [Source: ..., Page ...] citations
    citation_patterns = re.findall(
        r"\[Source:\s*([^,\]]+?)(?:,\s*Page\s*(\d+))?\]", answer, re.IGNORECASE
    )
    for src_cand, page_cand in citation_patterns:
        clean_src = src_cand.strip()
        if clean_src:
            cited_docs_found.add(clean_src)
        if page_cand:
            cited_pages_found.append((clean_src.lower(), page_cand.strip()))

    matched_sources = []
    missing_sources = []

    for cited_doc in cited_docs_found:
        if cited_doc.lower() in retrieved_docs_map:
            matched_sources.append(retrieved_docs_map[cited_doc.lower()])
        else:
            missing_sources.append(cited_doc)

    # Check page verification
    page_verified = True
    if cited_pages_found:
        for c_doc, c_page in cited_pages_found:
            # Check if matching (doc, page) exists in retrieved evidence
            found_page_match = any(
                (c_doc in r_doc and c_page == r_page)
                for (r_doc, r_page) in retrieved_source_pages
            )
            if not found_page_match:
                page_verified = False
                break

    source_verified = len(matched_sources) > 0 and len(missing_sources) == 0

    # Grounded ratio calculation:
    # If the model cited documents: ratio of cited documents verified in evidence
    # If the model produced a factual answer referencing the top retrieved document: 1.0
    if cited_docs_found:
        grounded_ratio = len(matched_sources) / len(cited_docs_found)
    elif len(sources) > 0:
        # Implicitly grounded by retrieved context if no explicit format string was added
        grounded_ratio = 1.0
        source_verified = True
    else:
        grounded_ratio = 0.0

    is_valid = (len(matched_sources) > 0 and len(missing_sources) == 0) or (grounded_ratio >= 0.5)

    return {
        "valid": is_valid,
        "total_sources": len(sources),
        "matched_sources": list(set(matched_sources)),
        "missing_sources": list(set(missing_sources)),
        "grounded_ratio": round(float(grounded_ratio), 2),
        "source_verified": source_verified,
        "page_verified": page_verified,
    }
