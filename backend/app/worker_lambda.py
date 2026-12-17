import json
import logging
import time
import uuid

from .processor import process_file_from_s3
from .structured_logging import log_event

logger = logging.getLogger(__name__)
event_logger = logging.getLogger("backend.events.ingest")


def handler(event, context):
    batch_item_failures = []
    request_id = getattr(context, "aws_request_id", None) or uuid.uuid4().hex

    for record in event.get("Records", []):
        message_id = record["messageId"]
        started = time.perf_counter()
        try:
            body = json.loads(record["body"])
            result = process_file_from_s3(body["bucket"], body["key"])
            status = result.get("status", "unknown")
            log_event(
                event_logger,
                logging.ERROR if status == "error" else logging.INFO,
                service="ingest-worker",
                action="ingest.process",
                request_id=request_id,
                message_id=message_id,
                status=status,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            if status == "error":
                batch_item_failures.append({"itemIdentifier": message_id})
        except Exception as exc:
            log_event(
                event_logger,
                logging.ERROR,
                service="ingest-worker",
                action="ingest.process",
                request_id=request_id,
                message_id=message_id,
                status="error",
                error_type=type(exc).__name__,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            logger.exception("Failed to process SQS message %s", message_id)
            batch_item_failures.append({"itemIdentifier": message_id})

    return {"batchItemFailures": batch_item_failures}
