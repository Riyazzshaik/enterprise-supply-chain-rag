import logging
from google import genai
from rag_engine.config import (
    GENERATION_PROVIDER,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from rag_engine.retrieval import build_context
from rag_engine.grounding import build_fallback_answer
from rag_engine.openai_provider import generate_openai_answer, get_openai_client

logger = logging.getLogger("rag_generation")

_gemini_client = None


def get_gemini_client():
    """
    Preserved for backward compatibility.
    """
    global _gemini_client
    if _gemini_client is None:
        if GEMINI_API_KEY:
            _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        else:
            _gemini_client = None
    return _gemini_client


def generate_gemini_answer(question, results):
    """
    Generate answer using Google Gemini client.
    """
    client = get_gemini_client()
    if client is None:
        raise ValueError("GEMINI_API_KEY not configured.")

    context = build_context(results)

    prompt = f"""
You are an enterprise Supply Chain RAG assistant.

Answer the user's question using ONLY the supplied retrieved evidence.

STRICT RULES:
1. Do not use outside knowledge.
2. Do not invent facts.
3. Do not estimate missing values.
4. Answer every part of the question.
5. Preserve supplier names exactly.
6. Preserve monetary values exactly.
7. Preserve dates and payment terms exactly.
8. Clearly distinguish policy rules from supplier-specific facts.
9. If the documents do not establish something, explicitly say that it cannot be established.
10. Include source and page references for important claims.
11. Do not mention internal retrieval mechanics.
12. Keep the answer concise and professional.

USER QUESTION:
{question}

RETRIEVED EVIDENCE:
{context}

Write the final answer.
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    if response is None or not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return response.text.strip()


def generate_answer(question, results):
    """
    Primary generation entrypoint.
    Executes multi-tier grounded generation:
    1. Primary: OpenAI (if GENERATION_PROVIDER == "openai" or configured)
    2. Secondary Fallback: Gemini (if OpenAI encounters quota/auth/provider failure and GEMINI_API_KEY is configured)
    3. Deterministic Local Fallback: Grounded evidence extraction if external APIs are unavailable
    """
    if not results:
        return "No relevant evidence was retrieved from the indexed documents."

    # Tier 1: Primary OpenAI
    if GENERATION_PROVIDER == "openai" or (OPENAI_API_KEY and GENERATION_PROVIDER != "gemini"):
        try:
            return generate_openai_answer(question, results)
        except Exception as err:
            err_type = type(err).__name__
            logger.warning(f"OpenAI provider failure ({err_type}): {err}")

            # Try secondary Gemini fallback if key is configured
            if GEMINI_API_KEY and GEMINI_API_KEY.strip():
                try:
                    logger.info("Attempting secondary Gemini fallback...")
                    return generate_gemini_answer(question, results)
                except Exception as gem_err:
                    logger.warning(f"Gemini fallback failure ({type(gem_err).__name__}): {gem_err}")

            return build_fallback_answer(question, results)

    # Tier 2: Explicit Gemini provider
    elif GENERATION_PROVIDER == "gemini":
        try:
            return generate_gemini_answer(question, results)
        except Exception as error:
            logger.warning(f"Gemini provider failure ({type(error).__name__}): {error}")

            # Try OpenAI if configured
            if OPENAI_API_KEY and OPENAI_API_KEY.strip():
                try:
                    return generate_openai_answer(question, results)
                except Exception as oai_err:
                    logger.warning(f"OpenAI secondary fallback failure: {oai_err}")

            return build_fallback_answer(question, results)

    # Tier 3: Local grounded fallback default
    return build_fallback_answer(question, results)
