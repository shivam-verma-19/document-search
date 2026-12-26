import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from typing import Optional

from .cache_service import get_cached_answer, set_cached_answer
from .llm_factory import get_llm_client
from .monitoring import emit_confidence_metric
from .query_planner import decompose_query
from .retry import retry_with_backoff
from .s3_vectors_client import get_document, get_documents_by_doc_base_id
from .search_service import hybrid_search, rerank_documents
from .session_service import (
    add_session_turn,
    format_conversation_context,
    get_session_history,
)
from .utils import normalize_text

logger = logging.getLogger(__name__)

# ─── Tunable constants ────────────────────────────────────────────────────────

# Minimum number of retrieved chunks required to use the RAG path.
# Fewer than this falls back to LLM-only to avoid hallucination from a single
# low-confidence chunk.
MIN_DOCS_FOR_RAG: int = 2
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.25"))

NO_RELEVANT_CONTEXT = (
    "I couldn't find enough relevant information in the available documents "
    "to answer this reliably."
)

# Default number of chunks to retrieve per query.
RAG_TOP_K: int = 5

# Default LLM retry attempts.
LLM_MAX_RETRIES: int = 1

TERSE_SYSTEM = "Reply concise. No filler. No preamble. Facts only."


def _search_sub_queries(sub_queries: list[str], filters: dict) -> list:
    """Run independent sub-query searches concurrently and preserve query order."""
    if len(sub_queries) == 1:
        return hybrid_search(sub_queries[0], k=RAG_TOP_K, filters=filters)

    with ThreadPoolExecutor(max_workers=min(8, len(sub_queries))) as executor:
        search_results = executor.map(
            lambda query: hybrid_search(query, k=RAG_TOP_K, filters=filters),
            sub_queries,
        )
        gathered_docs = []
        seen_ids = set()
        for docs in search_results:
            for doc in docs:
                doc_id = getattr(doc, "doc_id", "") or doc.page_content
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    gathered_docs.append(doc)
        return gathered_docs


# ─── Forbidden-query filter ───────────────────────────────────────────────────

# Single-word patterns — matched with \b word boundaries.
_FORBIDDEN_SINGLE = {
    "hack",
    "exploit",
    "malware",
    "ddos",
    "attack",
    "phishing",
    "ransomware",
    "trojan",
    "worm",
    "spyware",
    "keylogger",
    "backdoor",
    "rootkit",
    "botnet",
    "cryptojacking",
    "vulnerability",
    "cybercrime",
    "cyberattack",
    "password",
    "credentials",
    "secret",
}

# Multi-word patterns — matched with simple substring search after lowercasing.
# \b cannot span spaces, so these are handled separately.
_FORBIDDEN_MULTI = [
    "sql injection",
    "drop table",
    "social engineering",
    "zero-day",
    "api keys",
    "cybersecurity breach",
    "data breach",
    "cyber attack",
]

_forbidden_single_re = re.compile(
    r"\b(?:"
    + "|".join(re.escape(p) for p in sorted(_FORBIDDEN_SINGLE, key=len, reverse=True))
    + r")\b",
    flags=re.IGNORECASE,
)


def _is_forbidden(query: str) -> bool:
    """Return True if the query matches any forbidden pattern."""
    lowered = query.lower()
    if _forbidden_single_re.search(query):
        return True
    return any(phrase in lowered for phrase in _FORBIDDEN_MULTI)


# ─── LLM invocation with retry ───────────────────────────────────────────────


def invoke_llm_with_retry(
    prompt: str,
    query: str = "",
    context: str = "",
    max_retries: int = LLM_MAX_RETRIES,
) -> Optional[dict]:
    client = get_llm_client()

    try:
        return retry_with_backoff(
            lambda: client.invoke(prompt=prompt, query=query, context=context),
            max_retries=max_retries,
            base_delay_ms=500,
        )
    except Exception as e:
        logger.error(f"LLM invocation failed: {e}", exc_info=True)
        return None


# ─── Prompt builder ───────────────────────────────────────────────────────────


def _build_rag_prompt(
    docs: list, query: str, conversation_context: str = ""
) -> tuple[str, str]:
    from . import utils

    sources = []
    plain_parts = []
    if conversation_context:
        plain_parts.append(f"Conversation History:\n{conversation_context}\n")

    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        sources.append(
            {
                "filename": meta.get("filename", "unknown"),
                "chunk_index": meta.get("chunk_index", "?"),
                "text": doc.page_content,
            }
        )
        plain_parts.append(doc.page_content)

    context_plain = "\n".join(plain_parts)
    prompt = utils.build_prompt(context_plain, query, sources=sources)
    return prompt, context_plain


def _source_contract(docs: list) -> list[dict]:
    """Return a stable, client-safe citation payload for retrieved chunks."""
    sources = []
    for index, doc in enumerate(docs):
        metadata = getattr(doc, "metadata", {}) or {}
        sources.append(
            {
                "id": getattr(doc, "doc_id", "") or f"chunk-{index}",
                "filename": metadata.get("filename")
                or metadata.get("source")
                or "unknown",
                "chunk_index": metadata.get("chunk_index"),
                "section": metadata.get("section_header"),
                "text": doc.page_content,
                "score": getattr(doc, "score", None),
            }
        )
    return sources


def _has_relevant_context(docs: list) -> bool:
    relevant = [
        doc
        for doc in docs
        if float(getattr(doc, "score", 1.0) or 0.0) >= RETRIEVAL_SCORE_THRESHOLD
    ]
    return len(relevant) >= MIN_DOCS_FOR_RAG


# ─── Background eval helper ───────────────────────────────────────────────────


def _run_eval_async(
    query: str, context: str, answer: str, docs: list, user_id: str
) -> None:
    """
    Fire-and-forget eval after a successful RAG answer.
    Runs in a thread so it never delays the response to the user.
    Swallows all exceptions — eval must never affect the main pipeline.
    """
    if os.getenv("ENABLE_BACKGROUND_EVAL", "false").strip().lower() != "true":
        return

    import threading

    def _eval():
        try:
            from .eval import evaluate_answer, evaluate_retrieval, log_eval

            retrieval_metrics = evaluate_retrieval(query, docs)
            answer_metrics = evaluate_answer(query, context, answer)
            log_eval(query, retrieval_metrics, answer_metrics, user_id=user_id)
        except Exception as e:
            logger.debug(f"Background eval failed (non-fatal): {e}")

    threading.Thread(target=_eval, daemon=True).start()


# ─── Main pipeline ────────────────────────────────────────────────────────────


def ask_question(
    query: str,
    user_id: str = "anonymous",
    session_id: Optional[str] = None,
    filters: Optional[dict] = None,
    include_sources: bool = False,
) -> str | dict:
    from . import metrics, utils

    start_time = time.time()

    if not query or not query.strip():
        if include_sources:
            return {
                "answer": "Please provide a question.",
                "sources": [],
                "abstained": True,
                "session_id": session_id,
            }
        return "Please provide a question."

    query = query.strip()
    filters = {**(filters or {}), "user_id": user_id}

    if _is_forbidden(query):
        logger.warning(f"Forbidden query pattern: {query[:50]}...")
        emit_confidence_metric(0.0, escalated=True, path="blocked")
        if include_sources:
            return {
                "answer": "This query is not allowed.",
                "sources": [],
                "abstained": True,
                "session_id": session_id,
            }
        return "This query is not allowed."

    logger.info(f"Processing query: {query[:50]}...")

    # Load session history if session_id provided
    history = get_session_history(user_id, session_id) if session_id else []
    conversation_context = format_conversation_context(history)

    cache_key = normalize_text(query)
    if filters:
        cache_key += "::" + json.dumps(filters, sort_keys=True)

    # Cache lookup (bypassed if prior conversation context exists)
    if not conversation_context:
        cached = get_cached_answer(cache_key)
        if cached:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(f"Cache hit, returned in {elapsed_ms:.0f}ms")
            emit_confidence_metric(1.0, escalated=False, path="cached", source="cached")
            if include_sources:
                return {
                    "answer": cached,
                    "sources": [],
                    "abstained": False,
                    "session_id": session_id,
                }
            return cached

    # Multi-step query decomposition
    sub_queries = decompose_query(query)
    if len(sub_queries) > 1:
        gathered_docs = _search_sub_queries(sub_queries, filters)
        docs = rerank_documents(query, gathered_docs, top_k=RAG_TOP_K)
    else:
        docs = hybrid_search(query, k=RAG_TOP_K, filters=filters)
        if docs:
            docs = rerank_documents(query, docs)

    doc_count = len(docs)
    sources = _source_contract(docs) if include_sources else []

    if _has_relevant_context(docs):
        prompt, context_plain = _build_rag_prompt(
            docs, query, conversation_context=conversation_context
        )
        result = invoke_llm_with_retry(
            prompt=prompt,
            query=query,
            context=context_plain,
            max_retries=LLM_MAX_RETRIES,
        )
        if result and result.get("answer"):
            answer = result["answer"]
            if not conversation_context:
                set_cached_answer(cache_key, answer)
            if session_id:
                add_session_turn(user_id, session_id, query, answer)

            elapsed_ms = (time.time() - start_time) * 1000
            elapsed_ms = Decimal(str(elapsed_ms))
            logger.info(f"RAG response generated in {elapsed_ms:.0f}ms")
            confidence = min(1.0, doc_count / RAG_TOP_K)
            emit_confidence_metric(
                confidence, escalated=False, path="success", source="rag"
            )
            try:
                metrics.log_metrics(query, elapsed_ms, "rag", user_id=user_id)
            except Exception as e:
                logger.warning(f"Metrics logging failed: {e}")
            _run_eval_async(query, context_plain, answer, docs, user_id)
            if include_sources:
                return {
                    "answer": answer,
                    "sources": sources,
                    "abstained": False,
                    "session_id": session_id,
                }
            return answer

    logger.info("Abstaining: insufficient relevant retrieved context")
    emit_confidence_metric(0.0, escalated=True, path="abstained")
    if include_sources:
        return {
            "answer": NO_RELEVANT_CONTEXT,
            "sources": sources,
            "abstained": True,
            "session_id": session_id,
        }
    return NO_RELEVANT_CONTEXT


# ─── Streaming pipeline ───────────────────────────────────────────────────────


def ask_question_stream(
    query: str,
    user_id: str = "anonymous",
    session_id: Optional[str] = None,
    filters: Optional[dict] = None,
):
    """
    Generator version of ask_question for SSE streaming.

    Yields string tokens as they arrive from Gemini so the user sees
    output immediately instead of waiting for the full response.
    """
    from google.genai import types

    from . import metrics
    from .gemini_client import GEMINI_MODEL, _get_client, classify_complexity

    start_time = time.time()

    if not query or not query.strip():
        yield _stream_error("INVALID_REQUEST", "Please provide a question.")
        yield "data: [DONE]\n\n"
        return

    query = query.strip()
    filters = {**(filters or {}), "user_id": user_id}

    if _is_forbidden(query):
        yield _stream_error("QUERY_NOT_ALLOWED", "This query is not allowed.")
        yield "data: [DONE]\n\n"
        return

    history = get_session_history(user_id, session_id) if session_id else []
    conversation_context = format_conversation_context(history)

    cache_key = normalize_text(query)
    if filters:
        cache_key += "::" + json.dumps(filters, sort_keys=True)

    if not conversation_context:
        cached = get_cached_answer(cache_key)
        if cached:
            for word in cached.split(" "):
                yield f"data: {word} \n\n"
            yield "data: [DONE]\n\n"
            return

    sub_queries = decompose_query(query)
    if len(sub_queries) > 1:
        gathered_docs = _search_sub_queries(sub_queries, filters)
        docs = rerank_documents(query, gathered_docs, top_k=RAG_TOP_K)
    else:
        docs = hybrid_search(query, k=RAG_TOP_K, filters=filters)
        if docs:
            docs = rerank_documents(query, docs)

    if not _has_relevant_context(docs):
        yield _stream_error(
            "INSUFFICIENT_CONTEXT",
            NO_RELEVANT_CONTEXT,
        )
        yield "data: [DONE]\n\n"
        return

    if docs:
        _, context_plain = _build_rag_prompt(
            docs, query, conversation_context=conversation_context
        )
        from . import utils

        sources = [
            {
                "filename": (getattr(d, "metadata", {}) or {}).get(
                    "filename", "unknown"
                ),
                "chunk_index": (getattr(d, "metadata", {}) or {}).get(
                    "chunk_index", "?"
                ),
                "text": d.page_content,
            }
            for d in docs
        ]
        prompt = utils.build_prompt(context_plain, query, sources=sources)
        yield f"data: {json.dumps({'type': 'metadata', 'sources': _source_contract(docs)})}\n\n"
    else:
        context_plain = ""
        prompt = f"{TERSE_SYSTEM}\n\n{query}"

    clf = classify_complexity(query, context_plain)
    max_tokens = 2048 if clf.complexity == "complex" else 1024

    full_answer_parts: list[str] = []
    try:
        stream = _get_client().models.generate_content_stream(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        for chunk in stream:
            token = getattr(chunk, "text", "") or ""
            if token:
                full_answer_parts.append(token)
                safe_token = token.replace("\n", "\\n")
                yield f"data: {safe_token}\n\n"

    except Exception as e:
        logger.error(f"Streaming generation failed: {e}", exc_info=True)
        yield _stream_error(
            "MODEL_UNAVAILABLE",
            "The answer could not be generated. Please try again.",
        )
        yield "data: [DONE]\n\n"
        return

    yield "data: [DONE]\n\n"

    full_answer = "".join(full_answer_parts)
    if full_answer:
        if not conversation_context:
            set_cached_answer(cache_key, full_answer)
        if session_id:
            add_session_turn(user_id, session_id, query, full_answer)
        elapsed_ms = (time.time() - start_time) * 1000
        elapsed_ms = Decimal(str(elapsed_ms))
        source_label = "rag" if docs else "llm"
        try:
            metrics.log_metrics(
                query, elapsed_ms, f"{source_label}_stream", user_id=user_id
            )
        except Exception:
            pass
        _run_eval_async(query, context_plain, full_answer, docs, user_id)


def _stream_error(code: str, message: str) -> str:
    return (
        f"data: {json.dumps({'type': 'error', 'code': code, 'message': message})}\n\n"
    )


# ─── Summarize ────────────────────────────────────────────────────────────────


def summarize_doc(doc_id: str, user_id: str | None = None) -> str:
    from . import utils

    if not doc_id or not doc_id.strip():
        return "Please provide a document ID."

    doc_id = doc_id.strip()
    logger.info(f"Summarizing document: {doc_id}")

    docs = []
    if "#" in doc_id:
        doc = get_document(doc_id)
        if doc is not None:
            docs.append(doc)
        else:
            docs = get_documents_by_doc_base_id(doc_id.split("#", 1)[0])
    else:
        docs = get_documents_by_doc_base_id(doc_id)

    if not docs:
        return f"No documents found for ID: {doc_id}"

    if user_id is not None:
        docs = [
            doc
            for doc in docs
            if doc.get("_source", {}).get("metadata", {}).get("user_id") == user_id
        ]
        if not docs:
            return f"No documents found for ID: {doc_id}"

    context = "\n".join(d.get("_source", {}).get("text", "") for d in docs)
    if not context.strip():
        return "No content available for summarization."

    prompt = f"Summarize the following document concisely. Include key points only:\n\n{context}"
    result = invoke_llm_with_retry(
        prompt=prompt, query="summarize document", context=context, max_retries=2
    )

    if result and result.get("answer"):
        return result["answer"]

    logger.error(f"Failed to summarize document: {doc_id}")
    return "Failed to generate summary. Please try again."
