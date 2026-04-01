import argparse
import json
from pathlib import Path

import requests
import uvicorn

from .api import app
from .chunking import ProgressiveJsonWriter, chunk_file
from .config import DEFAULT_RELOAD, HOST, PORT, INTERNAL_TOKEN, PUSH_BATCH_SIZE, RAG_BACKEND_BASE_URL


def _normalize_chunk_payload(chunk: dict) -> dict:
    item = dict(chunk)
    text = str(item.get("text", "")).strip()
    if not text:
        text = str(item.get("data", "")).strip()
    item["text"] = text
    return item


def run_cli(args: argparse.Namespace) -> None:
    path = Path(args.file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not args.test_mode:
        push_topic_chunks(args, path)
        return

    output_file = args.output_file or "output.json"
    writer = None
    if output_file:
        writer = ProgressiveJsonWriter(
            output_path=Path(output_file).resolve(),
            title=args.title,
            file_name=path.name,
            chunking_strategy="docling_section_paragraph",
        )

    result = chunk_file(
        file_name=path.name,
        file_bytes=path.read_bytes(),
        title=args.title,
        max_chars=args.max_chars,
        overlap_paragraphs=args.overlap_paragraphs,
        pages_per_batch=args.pages_per_batch,
        page_overlap=args.page_overlap,
        progress_writer=writer,
    )

    rendered = json.dumps(result, indent=2, ensure_ascii=True)
    if output_file:
        Path(output_file).write_text(rendered, encoding="utf-8")
        print(f"Saved chunked output to: {Path(output_file).resolve()}")
    else:
        print(rendered)


def push_topic_chunks(args: argparse.Namespace, path: Path) -> None:
    topic_name = (args.topic_name or args.title or path.stem).strip()
    if not topic_name:
        raise ValueError("topic_name is required when test_mode is false")

    base_url = (args.backend_base_url or RAG_BACKEND_BASE_URL).rstrip("/")
    headers = {"Content-Type": "application/json"}
    if INTERNAL_TOKEN:
        headers["X-Internal-Token"] = INTERNAL_TOKEN

    create_resp = requests.post(
        f"{base_url}/topic",
        headers=headers,
        data=json.dumps({"topic_name": topic_name}, ensure_ascii=True),
        timeout=90,
    )
    if create_resp.status_code // 100 != 2:
        raise RuntimeError(f"topic create failed: status={create_resp.status_code} body={create_resp.text.strip()}")

    created = create_resp.json()
    topic_id = str(created.get("topic_id", "")).strip()
    if not topic_id:
        raise RuntimeError("rag-backend did not return topic_id")
    print(f"[topic] created topic_id={topic_id} name={topic_name}")

    start_resp = requests.post(
        f"{base_url}/internal/topic-jobs/start",
        headers=headers,
        data=json.dumps({"topic_id": topic_id}, ensure_ascii=True),
        timeout=90,
    )
    if start_resp.status_code // 100 != 2:
        raise RuntimeError(f"topic start failed: status={start_resp.status_code} body={start_resp.text.strip()}")
    print(f"[topic] start sent topic_id={topic_id} endpoint=/internal/topic-jobs/start")

    writer = None
    if args.output_file:
        writer = ProgressiveJsonWriter(
            output_path=Path(args.output_file).resolve(),
            title=args.title or topic_name,
            file_name=path.name,
            chunking_strategy="docling_section_paragraph",
        )

    result = chunk_file(
        file_name=path.name,
        file_bytes=path.read_bytes(),
        title=args.title or topic_name,
        max_chars=args.max_chars,
        overlap_paragraphs=args.overlap_paragraphs,
        pages_per_batch=args.pages_per_batch,
        page_overlap=args.page_overlap,
        progress_writer=writer,
    )

    chunks = []
    for chunk in list(result.get("chunks") or []):
        item = _normalize_chunk_payload(chunk)
        if not item["text"]:
            continue
        chunks.append(item)
    print(f"[topic] extracted total_chunks={len(chunks)} file={path.name}")
    batch_size = max(int(args.batch_size or PUSH_BATCH_SIZE), 1)
    file_id = f"{topic_id}-{path.stem}"

    sent = 0
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        payload = {
            "topic_id": topic_id,
            "file_id": file_id,
            "file_name": path.name,
            "file_kind": "pdf",
            "batch_index": (offset // batch_size) + 1,
            "chunks": [],
        }

        for index, chunk in enumerate(batch, start=offset):
            item = _normalize_chunk_payload(chunk)
            item["topic_id"] = topic_id
            item["file_id"] = file_id
            item["file_name"] = path.name
            item["file_kind"] = "pdf"
            item["index"] = int(item.get("index", index))
            payload["chunks"].append(item)

        if not payload["chunks"]:
            print(
                f"[topic] skipping empty batch batch_index={payload['batch_index']} topic_id={topic_id}",
            )
            continue

        print(
            f"[topic] sending chunks topic_id={topic_id} batch_index={payload['batch_index']} "
            f"batch_size={len(payload['chunks'])} endpoint=/internal/topic-jobs/chunks",
        )

        resp = requests.post(
            f"{base_url}/internal/topic-jobs/chunks",
            headers=headers,
            data=json.dumps(payload, ensure_ascii=True),
            timeout=90,
        )
        if resp.status_code // 100 != 2:
            raise RuntimeError(f"chunk push failed: status={resp.status_code} body={resp.text.strip()}")
        print(
            f"[topic] chunks accepted topic_id={topic_id} batch_index={payload['batch_index']} "
            f"response={resp.text.strip()}",
        )
        sent += len(batch)

    print(f"[topic] sending complete topic_id={topic_id} endpoint=/internal/topic-jobs/complete")
    complete_resp = requests.post(
        f"{base_url}/internal/topic-jobs/complete",
        headers=headers,
        data=json.dumps({"topic_id": topic_id}, ensure_ascii=True),
        timeout=90,
    )
    if complete_resp.status_code // 100 != 2:
        raise RuntimeError(f"topic completion failed: status={complete_resp.status_code} body={complete_resp.text.strip()}")
    print(f"[topic] complete accepted topic_id={topic_id} response={complete_resp.text.strip()}")

    print(json.dumps({"topic_id": topic_id, "topic_name": topic_name, "chunks_sent": sent}, indent=2, ensure_ascii=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-path")
    parser.add_argument("--title", default=None)
    parser.add_argument("--topic-name", default=None)
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--test-mode", type=lambda value: str(value).strip().lower() in {"1", "true", "yes", "y", "on"}, default=True)
    parser.add_argument("--backend-base-url", default=RAG_BACKEND_BASE_URL)
    parser.add_argument("--batch-size", type=int, default=PUSH_BATCH_SIZE)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-paragraphs", type=int, default=1)
    parser.add_argument("--pages-per-batch", type=int, default=5)
    parser.add_argument("--page-overlap", type=int, default=1)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--reload", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.file_path:
        run_cli(args)
        raise SystemExit(0)
    use_reload = args.reload or DEFAULT_RELOAD
    uvicorn.run("main:app", host=args.host, port=args.port, reload=use_reload)
