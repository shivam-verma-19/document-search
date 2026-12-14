"""
Tests for processor.py.

Verifies:
- DynamoDB-backed idempotency (replaces in-memory set)
- S3 download + text extraction
- Embedding + indexing flow
- BM25 corpus cache updated after indexing
- already_processed returns True after mark_processed
"""

import os
import threading
from io import BytesIO
from unittest.mock import MagicMock, call, patch

import pytest
from botocore.exceptions import ClientError

os.environ.setdefault("AWS_DEFAULT_REGION", "ap-south-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")

import backend.app.processor as proc

mock_s3v = MagicMock()
mock_s3v.index_document = MagicMock()
mock_embeddings = MagicMock()
mock_embeddings.get_embedding = MagicMock(return_value=[0.1] * 768)

mock_append_to_corpus = MagicMock()


@pytest.fixture(autouse=True)
def mock_processor_dependencies(monkeypatch):
    monkeypatch.setattr(proc, "index_document", mock_s3v.index_document)
    monkeypatch.setattr(proc, "get_embedding", mock_embeddings.get_embedding)
    monkeypatch.setattr(proc, "append_to_corpus", mock_append_to_corpus)


def _mock_dynamodb_table(has_item: bool = False):
    t = MagicMock()
    t.get_item.return_value = {"Item": {"s3_key": "key"}} if has_item else {}
    return t


class TestIdempotency:
    def test_claim_processing_succeeds_first_call(self):
        mock_t = _mock_dynamodb_table(has_item=False)
        with patch.object(proc, "get_idempotency_table", return_value=mock_t):
            assert proc.claim_processing("some/key.pdf") is True
        mock_t.put_item.assert_called_once()
        call_kwargs = mock_t.put_item.call_args.kwargs
        assert "attribute_not_exists(s3_key)" in call_kwargs["ConditionExpression"]
        assert (
            "processing_started < :stale_before" in call_kwargs["ConditionExpression"]
        )

    def test_claim_processing_fails_already_claimed(self):
        from botocore.exceptions import ClientError

        mock_t = MagicMock()
        mock_t.put_item.side_effect = ClientError(
            {"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem"
        )
        with patch.object(proc, "get_idempotency_table", return_value=mock_t):
            assert proc.claim_processing("some/key.pdf") is False

    def test_mark_processed_updates_status(self):
        mock_t = _mock_dynamodb_table()
        with patch.object(proc, "get_idempotency_table", return_value=mock_t):
            proc.mark_processed("some/key.pdf")
        mock_t.update_item.assert_called_once()
        call_kwargs = mock_t.update_item.call_args.kwargs
        assert "UpdateExpression" in call_kwargs
        assert "processed" in call_kwargs["UpdateExpression"]


class TestTextExtraction:
    def test_plain_text(self):
        content = b"hello world"
        assert proc.extract_text_from_file(content, "file.txt") == "hello world"

    def test_pdf_extraction(self):
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "pdf text"

        with patch.object(proc, "PdfReader") as mock_reader:
            mock_reader.return_value.pages = [mock_page]
            result = proc.extract_text_from_file(b"%PDF-fake", "doc.pdf")

        assert result == "pdf text"

    def test_pdf_error_returns_empty(self):
        with patch.object(proc, "PdfReader", side_effect=Exception("bad pdf")):
            result = proc.extract_text_from_file(b"bad", "doc.pdf")
        assert result == ""


class TestProcessFileFromS3:
    def _setup_dynamo(self, has_item=False):
        mock_t = _mock_dynamodb_table(has_item)
        mock_db = MagicMock()
        mock_db.Table.return_value = mock_t
        return mock_db, mock_t

    def test_skips_already_claimed(self):
        mock_t = _mock_dynamodb_table()
        mock_t.put_item.side_effect = ClientError(
            {"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem"
        )
        mock_db = MagicMock()
        mock_db.Table.return_value = mock_t
        with patch.object(proc, "get_idempotency_table", return_value=mock_t):
            result = proc.process_file_from_s3("bucket", "user/file.txt")
        assert result["status"] == "skipped"

    def test_processes_new_file(self):
        from botocore.exceptions import ClientError

        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        mock_s3_client.get_object.return_value = {
            "Body": BytesIO(b"some text content here")
        }
        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            result = proc.process_file_from_s3("bucket", "user/file.txt")
        assert result["status"] == "processed"
        assert result["chunks"] >= 1
        mock_s3v.index_document.assert_called()
        mock_append_to_corpus.assert_called()

    def test_empty_file_returns_empty_status(self):
        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        mock_s3_client.get_object.return_value = {"Body": BytesIO(b"   ")}
        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            result = proc.process_file_from_s3("bucket", "user/empty.txt")
        assert result["status"] == "empty"

    def test_s3_download_error_returns_error_status(self):
        from botocore.exceptions import ClientError

        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        mock_s3_client.get_object.side_effect = ClientError(
            {"Error": {"Code": "NoSuchKey"}}, "GetObject"
        )
        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            result = proc.process_file_from_s3("bucket", "user/missing.txt")
        assert result["status"] == "error"
        mock_t.delete_item.assert_called_once()


class TestParallelIndexing:
    def test_chunk_index_calls_overlap(self):
        barrier = threading.Barrier(2)

        def index_chunk(**_kwargs):
            barrier.wait(timeout=2)

        payloads = [
            {"doc_id": "chunk-a", "text": "a", "embedding": [0.1], "metadata": {}},
            {"doc_id": "chunk-b", "text": "b", "embedding": [0.2], "metadata": {}},
        ]
        with patch.object(proc, "index_document", side_effect=index_chunk):
            proc.index_chunks_batch(payloads)


class TestChunkMetadataPropagation:
    """Verify filename and chunk_index are stored in S3 Vectors metadata."""

    def test_filename_stored_in_index_metadata(self):
        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        mock_s3_client.get_object.return_value = {
            "Body": BytesIO(b"some text content to chunk and index")
        }
        mock_s3v.index_document.reset_mock()

        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            proc.process_file_from_s3("bucket", "user/report.txt")

        # Every index_document call must carry filename in metadata
        for call_kwargs in [c.kwargs for c in mock_s3v.index_document.call_args_list]:
            assert call_kwargs["metadata"]["filename"] == "report.txt"

    def test_chunk_index_increments_across_chunks(self):
        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        # Enough text to produce multiple chunks
        mock_s3_client.get_object.return_value = {"Body": BytesIO(b"word " * 1000)}
        mock_s3v.index_document.reset_mock()

        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            result = proc.process_file_from_s3("bucket", "user/long.txt")

        assert result["chunks"] > 1
        chunk_indices = [
            c.kwargs["metadata"]["chunk_index"]
            for c in mock_s3v.index_document.call_args_list
        ]
        assert sorted(chunk_indices) == list(range(len(chunk_indices)))

    def test_doc_base_id_consistent_across_chunks(self):
        mock_t = MagicMock()
        mock_t.put_item.side_effect = None
        mock_s3_client = MagicMock()
        mock_s3_client.get_object.return_value = {"Body": BytesIO(b"word " * 1000)}
        mock_s3v.index_document.reset_mock()

        with patch.object(
            proc, "get_idempotency_table", return_value=mock_t
        ), patch.object(proc, "get_s3_client", return_value=mock_s3_client):
            result = proc.process_file_from_s3("bucket", "user/long.txt")

        base_ids = {
            c.kwargs["metadata"]["doc_base_id"]
            for c in mock_s3v.index_document.call_args_list
        }
        assert len(base_ids) == 1  # all chunks share one doc_base_id
        assert result["doc_id"] in base_ids
