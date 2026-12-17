import json
import os
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Env defaults (must happen before any app import)
# ---------------------------------------------------------------------------
os.environ.setdefault("AUTH_DISABLED", "true")

# Mock google.genai before any import so embeddings module loads cleanly
_mock_genai = MagicMock()
_mock_genai_client_instance = MagicMock()
_mock_genai.Client.return_value = _mock_genai_client_instance
import sys

sys.modules.setdefault("google", MagicMock())
sys.modules.setdefault("google.genai", _mock_genai)


class TestMainRoutes:
    @pytest.fixture
    def client(self, monkeypatch):
        import importlib

        monkeypatch.setenv("AUTH_DISABLED", "true")
        monkeypatch.setattr(
            "backend.app.auth.verify_token", lambda token=None: "user-id"
        )
        monkeypatch.setattr("backend.app.auth.verify_cognito_token", lambda: "user-id")
        monkeypatch.setattr("backend.app.auth.optional_auth", lambda: "user-id")
        monkeypatch.setattr(
            "backend.app.rag.ask_question", lambda q, *a, **kw: "mock answer"
        )
        monkeypatch.setattr(
            "backend.app.rag.summarize_doc",
            lambda d, user_id=None: "mock summary",
        )
        monkeypatch.setattr(
            "backend.app.ingest.upload_file_to_s3", lambda f, u: "user/file.txt"
        )
        monkeypatch.setattr(
            "backend.app.ingest.create_presigned_upload",
            lambda u, f, c, s: {
                "upload_url": "https://storage.example/upload",
                "fields": {},
                "key": f"{u}/upload_{f}",
                "content_type": c,
            },
        )
        monkeypatch.setattr(
            "backend.app.ingest.validate_uploaded_object", lambda key, user: None
        )
        monkeypatch.setattr("backend.app.ingest.enqueue_file", lambda k, u=None: None)
        monkeypatch.setattr(
            "backend.app.metrics.get_metrics",
            lambda user_id=None: [{"id": "1"}],
        )
        monkeypatch.setattr(
            "backend.app.s3_vectors_client.delete_document",
            lambda doc_id, user_id=None: {"result": "deleted", "_id": doc_id},
        )

        import backend.app.main as main_mod

        importlib.reload(main_mod)

        from fastapi.testclient import TestClient

        with TestClient(main_mod.app, raise_server_exceptions=False) as c:
            yield c

    def test_root_returns_running(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

    def test_startup_fails_when_cognito_configuration_is_missing(self, monkeypatch):
        from types import SimpleNamespace

        from fastapi.testclient import TestClient

        import backend.app.main as main_mod

        monkeypatch.setenv("APP_ENV", "development")
        monkeypatch.setenv("AUTH_DISABLED", "false")
        monkeypatch.setattr(
            "backend.app.config.get_settings",
            lambda: SimpleNamespace(
                app_env="development",
                auth_disabled=False,
                aws_region="",
                cognito_user_pool_id="",
                cognito_client_id="",
            ),
        )

        with pytest.raises(
            RuntimeError,
            match="Missing required Cognito configuration",
        ):
            with TestClient(main_mod.app):
                pass

    def test_ask_preflight_allows_local_frontend(self, client):
        resp = client.options(
            "/ask?q=ACP%3F",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert "authorization" in resp.headers["access-control-allow-headers"].lower()

    def test_ask_requires_query_param(self, client):
        resp = client.get("/ask", headers={"Authorization": "Bearer fake"})
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
        assert resp.json()["error"]["message"] == (
            "Please check your request and try again."
        )
        assert "details" not in resp.json()["error"]

    def test_ask_returns_answer(self, client):
        resp = client.get("/ask?q=hello", headers={"Authorization": "Bearer fake"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "mock answer"

    def test_ask_with_session_and_filters(self, client):
        resp = client.get(
            "/ask?q=hello&session_id=s123&file_type=pdf&section=intro",
            headers={"Authorization": "Bearer fake"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "mock answer"
        assert data["session_id"] == "s123"

    def test_delete_session(self, client, monkeypatch):
        monkeypatch.setattr(
            "backend.app.session_service.clear_session", lambda u, s: True
        )
        resp = client.delete("/session/s123", headers={"Authorization": "Bearer fake"})
        assert resp.status_code == 200
        assert resp.json()["session_id"] == "s123"
        assert resp.json()["cleared"] is True

    def test_summary_returns_summary(self, client):
        resp = client.get(
            "/summary?doc_id=abc123", headers={"Authorization": "Bearer fake"}
        )
        assert resp.status_code == 200
        assert resp.json()["summary"] == "mock summary"

    def test_delete_document(self, client):
        resp = client.delete(
            "/document/doc123", headers={"Authorization": "Bearer fake"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_id"] == "doc123"
        assert data["message"] == "deleted"

    def test_metrics_endpoint(self, client):
        resp = client.get("/metrics", headers={"Authorization": "Bearer fake"})
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_metrics_request_log_includes_action_metadata(self, client, monkeypatch):
        import backend.app.main as main_mod

        log_event = MagicMock()
        monkeypatch.setattr(main_mod.request_logger, "log", log_event)

        response = client.get(
            "/metrics",
            headers={"Authorization": "Bearer fake"},
        )

        assert response.status_code == 200
        event = json.loads(log_event.call_args.args[1])
        assert event["service"] == "api"
        assert event["action"] == "metrics.read"
        assert event["method"] == "GET"
        assert event["route"] == "/metrics"
        assert event["status_code"] == 200
        assert event["request_id"]
        assert isinstance(event["duration_ms"], float)

    def test_manual_evaluation_endpoint(self, client, monkeypatch):
        import importlib
        from types import SimpleNamespace

        eval_module = importlib.import_module("backend.app.eval")

        monkeypatch.setattr(
            eval_module,
            "evaluate_retrieval",
            lambda query, docs: SimpleNamespace(
                context_precision=0.8, context_recall=0.7
            ),
        )
        monkeypatch.setattr(
            eval_module,
            "evaluate_answer",
            lambda query, context, answer: SimpleNamespace(
                faithfulness=0.9, relevance=0.85
            ),
        )

        response = client.post(
            "/eval",
            json={
                "query": "What is in this context?",
                "answer": "It describes a test.",
                "contexts": ["This is a test context."],
            },
            headers={"Authorization": "Bearer fake"},
        )

        assert response.status_code == 200
        assert response.json() == {
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "context_precision": 0.8,
            "context_recall": 0.7,
        }

    def test_manual_evaluation_rejects_oversized_context(self, client):
        response = client.post(
            "/eval",
            json={
                "query": "question",
                "answer": "answer",
                "contexts": ["x" * 5001],
            },
            headers={"Authorization": "Bearer fake"},
        )
        assert response.status_code == 422

    def test_upload_endpoint(self, client):
        resp = client.post(
            "/upload",
            files={"file": ("test.txt", b"hello", "text/plain")},
            headers={"Authorization": "Bearer fake"},
        )
        assert resp.status_code == 200
        assert resp.json()["message"] == "queued"

    def test_presigned_upload_requires_authentication(self, client):
        response = client.post(
            "/upload/presign",
            json={
                "filename": "file.pdf",
                "content_type": "application/pdf",
                "size": 20,
            },
        )
        assert response.status_code == 401

    def test_presigned_upload_and_completion(self, client):
        response = client.post(
            "/upload/presign",
            json={
                "filename": "file.pdf",
                "content_type": "application/pdf",
                "size": 20,
            },
            headers={"Authorization": "Bearer fake"},
        )
        assert response.status_code == 200
        assert response.json()["key"].startswith("user-id/")

        completion = client.post(
            "/upload/complete",
            json={"key": response.json()["key"]},
            headers={"Authorization": "Bearer fake"},
        )
        assert completion.status_code == 200
        assert completion.json()["message"] == "queued"

    def test_upload_requires_authentication(self, client):
        resp = client.post(
            "/upload",
            files={"file": ("test.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"
        assert "details" not in resp.json()["error"]

    def test_auth_provider_failure_keeps_service_unavailable_status(
        self, client, monkeypatch
    ):
        from fastapi import HTTPException

        import backend.app.main as main_mod

        def unavailable_provider(_token):
            raise HTTPException(status_code=503, detail="internal provider details")

        monkeypatch.setattr(main_mod, "verify_token", unavailable_provider)
        response = client.get(
            "/metrics",
            headers={"Authorization": "Bearer fake"},
        )

        assert response.status_code == 503
        assert response.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
        assert (
            response.json()["error"]["message"]
            == "The service is temporarily unavailable. Please try again shortly."
        )
        assert "internal provider details" not in response.text

    def test_internal_error_hides_server_details(self, client):
        import backend.app.main as main_mod

        def broken_endpoint():
            raise RuntimeError("database credentials leaked")

        main_mod.app.add_api_route(
            "/internal-error-test",
            broken_endpoint,
            methods=["GET"],
        )
        response = client.get("/internal-error-test")

        assert response.status_code == 500
        assert response.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert (
            response.json()["error"]["message"]
            == "The service encountered a problem. Please try again."
        )
        assert "database credentials leaked" not in response.text
