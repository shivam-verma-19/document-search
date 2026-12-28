from unittest.mock import patch

from backend.app.document_repository import HybridDocumentRepository


def test_vector_repository_maps_vector_results_and_enforces_threshold(monkeypatch):
    monkeypatch.setattr(
        "backend.app.document_repository.VECTOR_SCORE_THRESHOLD",
        0.35,
    )
    monkeypatch.setattr(
        "backend.app.s3_vectors_client.search_documents",
        lambda *args, **kwargs: [
            {
                "_id": "chunk-1",
                "_source": {
                    "text": "relevant text",
                    "metadata": {"filename": "guide.pdf", "user_id": "user-1"},
                },
                "score": 0.82,
            }
        ],
    )

    docs = HybridDocumentRepository().vector_search([0.1, 0.2], k=5)

    assert len(docs) == 1
    assert docs[0].doc_id == "chunk-1"
    assert docs[0].metadata["filename"] == "guide.pdf"
    assert docs[0].score == 0.82


def test_keyword_repository_maps_corpus_and_leaves_score_empty():
    repository = HybridDocumentRepository()
    corpus = [
        {"text": "lambda deployment guide", "doc_id": "chunk-1", "metadata": {}},
        {"text": "database scaling guide", "doc_id": "chunk-2", "metadata": {}},
    ]

    with (
        patch("backend.app.bm25_cache.get_corpus", return_value=corpus),
        patch("backend.app.bm25_cache._warm_version", 1),
    ):
        docs = repository.keyword_search("lambda deployment", k=2)

    assert docs
    assert docs[0].doc_id == "chunk-1"
    assert docs[0].score is None  # keyword hits carry no similarity
