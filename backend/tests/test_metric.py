import sys
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from fastapi import HTTPException

# Mock google.genai before any import so embeddings module loads cleanly
_mock_genai = MagicMock()
_mock_genai_client_instance = MagicMock()
_mock_genai.Client.return_value = _mock_genai_client_instance
sys.modules.setdefault("google", MagicMock())
sys.modules.setdefault("google.genai", _mock_genai)


class TestMetrics:
    def test_log_metrics_calls_dynamo_and_cloudwatch(self):
        import backend.app.metrics as metrics

        with patch.object(metrics, "_get_table") as mock_get_table, patch(
            "backend.app.metrics.push_metric"
        ) as mock_push:
            mock_table = MagicMock()
            mock_get_table.return_value = mock_table
            metrics.log_metrics("what is AI?", 123.4, "rag")
        mock_table.put_item.assert_called_once()
        item = mock_table.put_item.call_args[1]["Item"]
        assert item["query"] == "what is AI?"
        assert item["latency"] == 123.4
        assert item["source"] == "rag"
        mock_push.assert_called_with("QueryLatency", 123.4, unit="Milliseconds")

    def test_get_metrics_returns_list(self):
        import backend.app.metrics as metrics

        with patch.object(metrics, "_get_table") as mock_get_table, patch(
            "backend.app.metrics.push_metric"
        ):
            mock_table = MagicMock()
            mock_get_table.return_value = mock_table
            mock_table.scan.return_value = {
                "Items": [
                    {
                        "id": "1",
                        "query": "q",
                        "timestamp": "100",
                        "latency": 50,
                        "source": "rag",
                    }
                ],
                "LastEvaluatedKey": None,
            }
            result = metrics.get_metrics(window_seconds=3600)
        assert isinstance(result, list)

    def test_user_metrics_use_time_index(self):
        import backend.app.metrics as metrics

        with patch.object(metrics, "_get_table") as mock_get_table:
            mock_table = MagicMock()
            mock_table.query.return_value = {"Items": [], "LastEvaluatedKey": None}
            mock_get_table.return_value = mock_table
            result = metrics.get_metrics(window_seconds=3600, user_id="user-1")

        assert result == []
        mock_table.query.assert_called_once()
        assert mock_table.query.call_args.kwargs["IndexName"] == "user-timestamp-index"
        assert "#query" in mock_table.query.call_args.kwargs["ProjectionExpression"]
        assert (
            mock_table.query.call_args.kwargs["ExpressionAttributeNames"]["#query"]
            == "query"
        )
        assert (
            mock_table.query.call_args.kwargs["ExpressionAttributeNames"]["#source"]
            == "source"
        )
        mock_table.scan.assert_not_called()

    def test_get_metrics_paginates(self):
        import backend.app.metrics as metrics

        with patch.object(metrics, "_get_table") as mock_get_table, patch(
            "backend.app.metrics.push_metric"
        ):
            mock_table = MagicMock()
            mock_get_table.return_value = mock_table
            mock_table.scan.side_effect = [
                {"Items": [{"id": "1"}], "LastEvaluatedKey": {"id": "1"}},
                {"Items": [{"id": "2"}], "LastEvaluatedKey": None},
            ]
            result = metrics.get_metrics()
        assert len(result) == 2

    def test_get_metrics_storage_error_returns_503_and_pushes_failure(self):
        import backend.app.metrics as metrics

        with patch.object(metrics, "_get_table") as mock_get_table, patch(
            "backend.app.metrics.push_metric"
        ) as mock_push:
            mock_table = MagicMock()
            mock_get_table.return_value = mock_table
            mock_table.scan.side_effect = ClientError(
                {"Error": {"Code": "InternalServerError", "Message": "DynamoDB down"}},
                "Scan",
            )
            with pytest.raises(HTTPException) as exc_info:
                metrics.get_metrics()
        assert exc_info.value.status_code == 503
        mock_push.assert_called_with("MetricQueryFailure", 1, unit="Count")
