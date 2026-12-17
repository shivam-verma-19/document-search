from unittest.mock import MagicMock, patch

import pytest

import backend.app.s3_vectors_client as m


def _reset():
    m._client = None


class TestIndexDocument:
    def test_raises_without_embedding(self):
        _reset()
        with pytest.raises(ValueError, match="Embedding required"):
            m.index_document("id1", "text")

    def test_raises_on_dimension_mismatch(self):
        _reset()
        m.EXPECTED_DIMENSION = 768
        with pytest.raises(ValueError, match="Embedding dimension mismatch"):
            m.index_document("id1", "text", embedding=[0.1, 0.2])

    def test_calls_put_vectors_and_returns_id(self):
        _reset()
        m.EXPECTED_DIMENSION = 3
        mock_client = MagicMock()
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.index_document("doc1", "hello", embedding=[0.1, 0.2, 0.3])
        mock_client.put_vectors.assert_called_once()
        assert result["_id"] == "doc1"
        assert result["result"] == "created"

    def test_metadata_merged_into_vector(self):
        _reset()
        m.EXPECTED_DIMENSION = 2
        mock_client = MagicMock()
        with patch.object(m, "_get_client", return_value=mock_client):
            m.index_document("d", "txt", embedding=[0.1, 0.2], metadata={"user": "u1"})
        call_kwargs = mock_client.put_vectors.call_args[1]
        vec_meta = call_kwargs["vectors"][0]["metadata"]
        assert vec_meta["user"] == "u1"
        assert vec_meta["text"] == "txt"


class TestSearchDocuments:
    def test_parses_response_correctly(self):
        _reset()
        mock_client = MagicMock()
        mock_client.query_vectors.return_value = {
            "vectors": [
                {"key": "k1", "metadata": {"text": "hello", "source": "file.txt"}},
                {"key": "k2", "metadata": {"text": "world"}},
            ]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.search_documents([0.1] * 768, k=2)
        assert len(result) == 2
        assert result[0]["_id"] == "k1"
        assert result[0]["_source"]["text"] == "hello"
        assert result[0]["_source"]["metadata"]["source"] == "file.txt"
        assert "text" not in result[0]["_source"]["metadata"]

    def test_empty_response_returns_empty_list(self):
        _reset()
        mock_client = MagicMock()
        mock_client.query_vectors.return_value = {"vectors": []}
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.search_documents([0.1] * 768, k=5)
        assert result == []

    def test_filters_by_metadata(self):
        _reset()
        mock_client = MagicMock()
        mock_client.query_vectors.return_value = {
            "vectors": [
                {"key": "k1", "metadata": {"text": "hello", "file_type": "pdf"}},
                {"key": "k2", "metadata": {"text": "world", "file_type": "txt"}},
            ]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.search_documents([0.1] * 768, k=5, filters={"file_type": "pdf"})
        assert len(result) == 1
        assert result[0]["_id"] == "k1"

    def test_user_filter_excludes_other_users_documents(self):
        _reset()
        mock_client = MagicMock()
        mock_client.query_vectors.return_value = {
            "vectors": [
                {
                    "key": "a",
                    "metadata": {"text": "first", "user_id": "user-a"},
                },
                {
                    "key": "b",
                    "metadata": {"text": "second", "user_id": "user-b"},
                },
            ]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.search_documents(
                [0.1] * 768,
                k=5,
                filters={"user_id": "user-a"},
            )

        assert [document["_id"] for document in result] == ["a"]


class TestSearchSimilar:
    def test_returns_texts_only(self):
        _reset()
        mock_client = MagicMock()
        mock_client.query_vectors.return_value = {
            "vectors": [
                {"key": "k1", "metadata": {"text": "chunk one"}},
                {"key": "k2", "metadata": {"text": "chunk two"}},
            ]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.search_similar([0.1] * 768, k=2)
        assert result == ["chunk one", "chunk two"]


class TestGetDocument:
    def test_returns_none_when_not_found(self):
        _reset()
        mock_client = MagicMock()
        mock_client.get_vectors.return_value = {"vectors": []}
        with patch.object(m, "_get_client", return_value=mock_client):
            assert m.get_document("missing") is None

    def test_returns_document_dict(self):
        _reset()
        mock_client = MagicMock()
        mock_client.get_vectors.return_value = {
            "vectors": [{"key": "k1", "metadata": {"text": "content", "tag": "x"}}]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.get_document("k1")
        assert result["_id"] == "k1"  # type: ignore
        assert result["_source"]["text"] == "content"  # type: ignore


class TestDeleteDocument:
    def test_deletes_chunk_key_directly(self):
        _reset()
        mock_client = MagicMock()
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.delete_document("base#0")
        mock_client.delete_vectors.assert_called_once()
        assert result["result"] == "deleted"
        assert result["deleted_count"] == 1

    def test_chunk_delete_is_limited_to_its_owner(self):
        _reset()
        mock_client = MagicMock()
        mock_client.get_vectors.return_value = {
            "vectors": [
                {
                    "key": "base#0",
                    "metadata": {"user_id": "owner-a"},
                }
            ]
        }
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.delete_document("base#0", user_id="owner-b")
        mock_client.delete_vectors.assert_not_called()
        assert result["result"] == "not_found"

    def test_base_document_delete_selects_only_owner_chunks(self):
        _reset()
        mock_client = MagicMock()
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [
            {
                "vectors": [
                    {"key": "base#0", "metadata": {"user_id": "owner-a"}},
                    {"key": "base#1", "metadata": {"user_id": "owner-b"}},
                ]
            }
        ]
        mock_client.get_paginator.return_value = mock_paginator
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.delete_document("base", user_id="owner-a")
        mock_paginator.paginate.assert_called_once_with(
            vectorBucketName=m.VECTOR_BUCKET_NAME,
            indexName=m.VECTOR_INDEX_NAME,
            returnMetadata=True,
        )
        mock_client.delete_vectors.assert_called_once()
        assert mock_client.delete_vectors.call_args.kwargs["keys"] == ["base#0"]
        assert result["deleted_count"] == 1

    def test_not_found_returns_not_found(self):
        _reset()
        mock_client = MagicMock()
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [{"vectors": []}]
        mock_client.get_paginator.return_value = mock_paginator
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.delete_document("nonexistent-base-id")
        assert result["result"] == "not_found"
        assert result["deleted_count"] == 0

    def test_deletes_all_chunks_for_base_id(self):
        _reset()
        mock_client = MagicMock()
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [
            {
                "vectors": [
                    {"key": "base#0"},
                    {"key": "base#1"},
                    {"key": "other#0"},
                ]
            }
        ]
        mock_client.get_paginator.return_value = mock_paginator
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.delete_document("base")
        assert result["deleted_count"] == 2


class TestGetAllDocuments:
    def test_returns_non_empty_texts(self):
        _reset()
        mock_client = MagicMock()
        mock_paginator = MagicMock()
        mock_paginator.paginate.return_value = [
            {
                "vectors": [
                    {"metadata": {"text": "text1"}},
                    {"metadata": {"text": "text2"}},
                    {"metadata": {}},
                    {"metadata": {"text": ""}},
                ]
            }
        ]
        mock_client.get_paginator.return_value = mock_paginator
        with patch.object(m, "_get_client", return_value=mock_client):
            result = m.get_all_documents()
        assert result == ["text1", "text2"]


class TestGenerateDocId:
    def test_ids_are_unique(self):
        ids = {m.generate_doc_id() for _ in range(10)}
        assert len(ids) == 10
