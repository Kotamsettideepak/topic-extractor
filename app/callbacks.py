import json
import time
from typing import Any

import requests

from .chunking import iter_chunk_events
from .config import (
    CALLBACK_BASE_URL,
    CALLBACK_TIMEOUT_SEC,
    INTERNAL_TOKEN,
    PUSH_BATCH_SIZE,
    PUSH_MAX_RETRIES,
    PUSH_RETRY_DELAY_SEC,
)


def callback_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if INTERNAL_TOKEN:
        headers["X-Internal-Token"] = INTERNAL_TOKEN
    return headers


def post_callback(path: str, payload: dict[str, Any], timeout: float = CALLBACK_TIMEOUT_SEC) -> tuple[bool, str]:
    url = f"{CALLBACK_BASE_URL}/{path.lstrip('/')}"
    try:
        resp = requests.post(url, headers=callback_headers(), data=json.dumps(payload), timeout=timeout)
    except Exception as exc:
        return False, str(exc)
    if 200 <= resp.status_code < 300:
        return True, ""
    return False, f"status={resp.status_code} body={resp.text.strip()}"


def normalize_chunk_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    item = dict(chunk)
    text = str(item.get("text", "")).strip()
    if not text:
        text = str(item.get("data", "")).strip()
    item["text"] = text
    return item


def push_chunk_batch(job_id: str, topic_id: str, file_id: str, file_name: str, batch_index: int, chunks: list[dict[str, Any]]) -> tuple[bool, str]:
    payload = {
        "job_id": job_id,
        "topic_id": topic_id,
        "file_id": file_id,
        "file_name": file_name,
        "batch_index": batch_index,
        "chunks": chunks,
    }
    for attempt in range(1, PUSH_MAX_RETRIES + 1):
        ok, error = post_callback("chunks", payload)
        if ok:
            return True, ""
        if attempt < PUSH_MAX_RETRIES:
            time.sleep(PUSH_RETRY_DELAY_SEC)
    return False, error


def run_async_topic_job(
    *,
    job_id: str,
    topic_id: str,
    file_name: str,
    file_id: str,
    file_bytes: bytes,
    title: str | None,
    max_chars: int,
    overlap_paragraphs: int,
    pages_per_batch: int,
    page_overlap: int,
) -> None:
    ok, error = post_callback(
        "start",
        {
            "job_id": job_id,
            "topic_id": topic_id,
            "file_id": file_id,
            "file_name": file_name,
        },
    )
    if not ok:
        return

    total_chunks = 0
    failed_chunks = 0
    failed_rows: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []
    batch_index = 0

    try:
        for event in iter_chunk_events(
            file_name=file_name,
            file_bytes=file_bytes,
            title=title,
            max_chars=max_chars,
            overlap_paragraphs=overlap_paragraphs,
            pages_per_batch=pages_per_batch,
            page_overlap=page_overlap,
        ):
            if event.get("type") != "chunk":
                continue
            chunk = normalize_chunk_payload(dict(event.get("chunk") or {}))
            if not str(chunk.get("text", "")).strip():
                continue
            chunk["file_id"] = file_id
            chunk["file_name"] = file_name
            chunk["file_kind"] = "pdf"
            batch.append(chunk)
            total_chunks += 1
            if len(batch) < max(PUSH_BATCH_SIZE, 1):
                continue

            batch_index += 1
            ok, error = push_chunk_batch(job_id, topic_id, file_id, file_name, batch_index, batch)
            if not ok:
                failed_chunks += len(batch)
                for item in batch:
                    failed_rows.append(
                        {
                            "file_id": file_id,
                            "chunk_index": int(item.get("index", 0)),
                            "reason": error or "failed after retries",
                            "attempts": PUSH_MAX_RETRIES,
                            "payload": json.dumps(item, ensure_ascii=True),
                        }
                    )
            batch = []

        if batch:
            batch_index += 1
            ok, error = push_chunk_batch(job_id, topic_id, file_id, file_name, batch_index, batch)
            if not ok:
                failed_chunks += len(batch)
                for item in batch:
                    failed_rows.append(
                        {
                            "file_id": file_id,
                            "chunk_index": int(item.get("index", 0)),
                            "reason": error or "failed after retries",
                            "attempts": PUSH_MAX_RETRIES,
                            "payload": json.dumps(item, ensure_ascii=True),
                        }
                    )

        if failed_rows:
            _ = post_callback(
                "chunk-failures",
                {"job_id": job_id, "topic_id": topic_id, "failed_chunks": failed_rows},
            )

        message = "Topic extraction and indexing completed successfully."
        if failed_chunks > 0:
            message = f"Topic processing completed with {failed_chunks} failed chunks."
        _ = post_callback(
            "complete",
            {
                "job_id": job_id,
                "topic_id": topic_id,
                "total_chunks": total_chunks,
                "failed_chunks": failed_chunks,
                "message": message,
            },
        )
    except Exception as exc:
        _ = post_callback(
            "chunk-failures",
            {
                "job_id": job_id,
                "topic_id": topic_id,
                "failed_chunks": [
                    {
                        "file_id": file_id,
                        "chunk_index": -1,
                        "reason": str(exc),
                        "attempts": 1,
                        "payload": "{}",
                    }
                ],
            },
        )
