import json
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .callbacks import run_async_topic_job
from .chunking import chunk_file, iter_chunk_events

app = FastAPI(title="topic-extractor", version="6.2.0")


@app.post("/extract/chunks")
def extract_chunks(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    max_chars: int = Form(default=1200),
    overlap_paragraphs: int = Form(default=1),
    pages_per_batch: int = Form(default=5),
    page_overlap: int = Form(default=1),
) -> dict[str, Any]:
    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        return chunk_file(
            file_name=file.filename,
            file_bytes=file_bytes,
            title=title,
            max_chars=max_chars,
            overlap_paragraphs=overlap_paragraphs,
            pages_per_batch=pages_per_batch,
            page_overlap=page_overlap,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/extract/chunks/stream")
def extract_chunks_stream(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    max_chars: int = Form(default=1200),
    overlap_paragraphs: int = Form(default=1),
    pages_per_batch: int = Form(default=5),
    page_overlap: int = Form(default=1),
):
    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    def gen():
        try:
            for event in iter_chunk_events(
                file_name=file.filename,
                file_bytes=file_bytes,
                title=title,
                max_chars=max_chars,
                overlap_paragraphs=overlap_paragraphs,
                pages_per_batch=pages_per_batch,
                page_overlap=page_overlap,
            ):
                yield json.dumps(event, ensure_ascii=True) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=True) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/jobs/start", status_code=202)
def start_topic_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    job_id: str = Form(...),
    file_id: str | None = Form(default=None),
    topic_id: str = Form(...),
    title: str | None = Form(default=None),
    max_chars: int = Form(default=1200),
    overlap_paragraphs: int = Form(default=1),
    pages_per_batch: int = Form(default=5),
    page_overlap: int = Form(default=1),
) -> dict[str, Any]:
    file_bytes = file.file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file")
    if not str(job_id).strip():
        raise HTTPException(status_code=400, detail="job_id is required")
    if not str(topic_id).strip():
        raise HTTPException(status_code=400, detail="topic_id is required")

    resolved_file_id = (file_id or "").strip() or f"{topic_id.strip()}-{job_id.strip()}"
    background_tasks.add_task(
        run_async_topic_job,
        job_id=job_id.strip(),
        topic_id=topic_id.strip(),
        file_name=file.filename,
        file_id=resolved_file_id,
        file_bytes=file_bytes,
        title=title,
        max_chars=max_chars,
        overlap_paragraphs=overlap_paragraphs,
        pages_per_batch=pages_per_batch,
        page_overlap=page_overlap,
    )
    return {"accepted": True, "job_id": job_id.strip(), "topic_id": topic_id.strip()}
