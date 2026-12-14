import concurrent.futures
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO

import boto3
from botocore.exceptions import ClientError
from langchain_core.documents import Document
from pypdf import PdfReader

from .bm25_cache import append_to_corpus
from .chunker import chunk_text
from .config import get_settings
from .embeddings import get_embedding
from .s3_vectors_client import index_document


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts concurrently using ThreadPoolExecutor."""
    if not texts:
        return []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(8, len(texts))
    ) as executor:
        futures = [executor.submit(get_embedding, text) for text in texts]
        return [f.result() for f in futures]


def index_chunks_batch(index_payloads: list[dict]) -> None:
    """Index chunk payloads concurrently while preserving failure propagation."""
    if not index_payloads:
        return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(8, len(index_payloads))
    ) as executor:
        futures = [
            executor.submit(index_document, **payload) for payload in index_payloads
        ]
        for future in futures:
            future.result()


logger = logging.getLogger(__name__)
settings = get_settings()

_s3_client = None
_dynamodb_resource = None
_IDEMPOTENCY_TABLE = os.getenv("DYNAMODB_IDEMPOTENCY_TABLE", "rag-processed-keys")
_STALE_PROCESSING_SECONDS = int(os.getenv("IDEMPOTENCY_LEASE_SECONDS", "600"))


def get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


def get_dynamodb_resource():
    global _dynamodb_resource
    if _dynamodb_resource is None:
        _dynamodb_resource = boto3.resource("dynamodb")
    return _dynamodb_resource


def get_idempotency_table():
    return get_dynamodb_resource().Table(_IDEMPOTENCY_TABLE)


# ─── DynamoDB-backed idempotency ──────────────────────────────────────────────


def already_processed(key: str) -> bool:
    try:
        table = get_idempotency_table()
        resp = table.get_item(Key={"s3_key": key})
        return "Item" in resp
    except ClientError as e:
        logger.warning(f"Idempotency check failed, assuming not processed: {e}")
        return False


def claim_processing(key: str) -> bool:
    now = int(time.time())
    try:
        table = get_idempotency_table()
        table.put_item(
            Item={
                "s3_key": key,
                "status": "processing",
                "processing_started": now,
                "ttl": now + 7 * 24 * 3600,
            },
            ConditionExpression=(
                "attribute_not_exists(s3_key) OR "
                "(#status <> :processed AND "
                "(attribute_not_exists(processing_started) OR "
                "processing_started < :stale_before))"
            ),
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":processed": "processed",
                ":stale_before": now - _STALE_PROCESSING_SECONDS,
            },
        )
        return True
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code")
        if error_code == "ConditionalCheckFailedException":
            return False
        logger.error("Failed to claim idempotency row for %s", key, exc_info=True)
        raise


def release_processing(key: str) -> None:
    try:
        get_idempotency_table().delete_item(
            Key={"s3_key": key},
            ConditionExpression="#status = :processing",
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={":processing": "processing"},
        )
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
            logger.error(
                "Failed to release idempotency claim for %s", key, exc_info=True
            )


def mark_processed(key: str) -> None:
    try:
        table = get_idempotency_table()
        table.update_item(
            Key={"s3_key": key},
            UpdateExpression="SET #status = :processed, processed_at = :processed_at, #ttl = :ttl",
            ExpressionAttributeNames={"#status": "status", "#ttl": "ttl"},
            ExpressionAttributeValues={
                ":processed": "processed",
                ":processed_at": int(time.time()),
                ":ttl": int(time.time()) + 7 * 24 * 3600,
            },
        )
    except ClientError:
        logger.error("Failed to mark key as processed: %s", key, exc_info=True)
        raise


# ─── Text extraction ──────────────────────────────────────────────────────────


def extract_text_from_file(content: bytes, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        return _extract_from_pdf(content)
    return content.decode("utf-8", errors="ignore")


def _extract_from_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        logger.error(f"PDF parse error: {e}")
        return ""


# ─── Pipeline steps ───────────────────────────────────────────────────────────


def _download_from_s3(bucket: str, key: str) -> bytes:
    obj = get_s3_client().get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()


def _chunk_and_embed(text: str, key: str) -> tuple[list[Document], str, list[dict]]:
    """Return (chunks, doc_base_id, chunk_texts)."""
    filename = key.split("/")[-1]
    doc_base_id = str(uuid.uuid5(uuid.NAMESPACE_URL, key))
    user_id = key.split("/")[0] if "/" in key else "anonymous"
    file_type = filename.split(".")[-1].lower() if "." in filename else "unknown"
    upload_date = datetime.now(timezone.utc).isoformat()

    source_metadata = {
        "filename": filename,
        "s3_key": key,
        "doc_base_id": doc_base_id,
        "user_id": user_id,
        "file_type": file_type,
        "upload_date": upload_date,
    }
    chunks = chunk_text(text, source_metadata=source_metadata)
    new_texts: list[dict] = []
    langchain_docs: list[Document] = []

    # Build embed texts with section header injection for richer vector context
    embed_texts: list[str] = []
    for chunk in chunks:
        section_header = chunk.metadata.get("section_header", "")
        if section_header:
            embed_text = f"[Section: {section_header}]\n{chunk.text}"
        else:
            embed_text = chunk.text
        embed_texts.append(embed_text)

    # Batch embed all chunks concurrently.
    embeddings = get_embeddings_batch(embed_texts)

    index_payloads: list[dict] = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_doc_id = f"{doc_base_id}#{chunk.metadata['chunk_index']}"
        metadata = {
            "user_id": user_id,
            "chunk_index": chunk.metadata["chunk_index"],
            "doc_base_id": doc_base_id,
            "filename": filename,
            "s3_key": key,
            "file_type": file_type,
            "upload_date": upload_date,
            "section_header": chunk.metadata.get("section_header", "General"),
        }
        index_payloads.append(
            {
                "doc_id": chunk_doc_id,
                "text": chunk.text,
                "embedding": embedding,
                "metadata": metadata,
            }
        )

    # Index chunks concurrently. The S3 Vectors API calls are independent.
    index_chunks_batch(index_payloads)

    for chunk in chunks:
        chunk_doc_id = f"{doc_base_id}#{chunk.metadata['chunk_index']}"
        new_texts.append(
            {
                "doc_id": chunk_doc_id,
                "text": chunk.text,
                "metadata": {"user_id": user_id},
            }
        )
        langchain_docs.append(Document(page_content=chunk.text))

    return langchain_docs, doc_base_id, new_texts


# ─── Main processor (called by SQS worker Lambda) ────────────────────────────


def process_file_from_s3(bucket: str, key: str) -> dict:
    if not claim_processing(key):
        logger.info(f"Skipping already-claimed key: {key}")
        return {"status": "skipped", "key": key}

    try:
        content = _download_from_s3(bucket, key)
        text = extract_text_from_file(content, key)
        if not text.strip():
            logger.warning("No extractable text in %s", key)
            mark_processed(key)
            return {"status": "empty", "key": key}

        chunks, doc_base_id, new_texts = _chunk_and_embed(text, key)
        append_to_corpus(new_texts)
        mark_processed(key)
        logger.info(
            "Processed %s: %s chunks, doc_base_id=%s", key, len(chunks), doc_base_id
        )
        return {
            "status": "processed",
            "chunks": len(chunks),
            "key": key,
            "doc_id": doc_base_id,
        }
    except ClientError as e:
        release_processing(key)
        logger.error("S3 processing failed for %s: %s", key, e)
        return {"status": "error", "key": key, "reason": str(e)}
    except Exception:
        release_processing(key)
        raise
