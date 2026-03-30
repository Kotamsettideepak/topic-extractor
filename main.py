import argparse
import json
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pypdf import PdfReader, PdfWriter

app = FastAPI(title="topic-extractor", version="6.1.0")
converter = DocumentConverter()


class ProgressiveJsonWriter:
    def __init__(self, output_path: Path, title: str | None, file_name: str, chunking_strategy: str):
        self.output_path = output_path
        self.title = title
        self.file_name = file_name
        self.chunking_strategy = chunking_strategy
        self.windowing: dict[str, Any] | None = None
        self.chunks: list[dict[str, Any]] = []

    def set_windowing(self, windowing: dict[str, Any] | None) -> None:
        self.windowing = windowing
        self.write_snapshot()

    def add_chunk(self, chunk: dict[str, Any]) -> None:
        self.chunks.append(chunk)
        self.write_snapshot()

    def write_snapshot(self) -> None:
        payload = {
            "title": self.title,
            "file_name": self.file_name,
            "chunking_strategy": self.chunking_strategy,
            "windowing": self.windowing,
            "total_chunks": len(self.chunks),
            "chunks": self.chunks,
        }
        self.output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def clean_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(r"https?://\\S+", " ", cleaned)
    cleaned = re.sub(r"<!--\\s*formula-not-decoded\\s*-->", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--\\s*image\\s*-->", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\\b\\d+/\\d+\\b", " ", cleaned)
    cleaned = re.sub(r"\\s+", " ", cleaned)
    return cleaned.strip()


def is_section_header(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if text.startswith("#"):
        return True
    if len(text) <= 90 and text.endswith(":"):
        return True
    if len(text) <= 70 and text.isupper() and any(ch.isalpha() for ch in text):
        return True
    return False


def extract_sections(markdown: str) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_title = ""
    buffer: list[str] = []

    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if is_section_header(line):
            body = clean_text("\n".join(buffer))
            if body:
                sections.append({"title": current_title, "text": body})
            current_title = re.sub(r"^#+", "", line).strip(": ").strip()
            buffer = []
            continue
        buffer.append(raw_line)

    body = clean_text("\n".join(buffer))
    if body:
        sections.append({"title": current_title, "text": body})
    return sections


def split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [clean_text(p) for p in parts if clean_text(p)]


def dedup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def merge_paragraphs(title: str, paragraphs: list[str], max_chars: int, overlap_paragraphs: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []

    for para in paragraphs:
        tentative = "\n\n".join(window + [para]).strip()
        if len(tentative) <= max_chars:
            window.append(para)
            continue

        if window:
            chunks.append("\n\n".join(window).strip())
            keep = window[-overlap_paragraphs:] if overlap_paragraphs > 0 else []
            window = keep + [para]
            continue

        sentence_parts = re.split(r"(?<=[.!?])\s+", para)
        sentence_window: list[str] = []
        for sentence in sentence_parts:
            sentence = clean_text(sentence)
            if not sentence:
                continue
            candidate = " ".join(sentence_window + [sentence]).strip()
            if len(candidate) <= max_chars:
                sentence_window.append(sentence)
            else:
                if sentence_window:
                    chunks.append(" ".join(sentence_window).strip())
                sentence_window = [sentence]
        if sentence_window:
            chunks.append(" ".join(sentence_window).strip())
        window = []

    if window:
        chunks.append("\n\n".join(window).strip())
    return chunks


def build_chunks(
    markdown: str,
    file_name: str,
    max_chars: int,
    overlap_paragraphs: int,
    previous_title: str = "",
) -> tuple[list[dict[str, Any]], str]:
    sections = extract_sections(markdown)
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    last_title = previous_title

    for section in sections:
        raw_title = clean_text(section.get("title", ""))
        if raw_title:
            title = raw_title
            last_title = raw_title
        else:
            title = last_title or "Document"

        paragraphs = split_paragraphs(section.get("text", ""))
        if not paragraphs:
            continue

        merged = merge_paragraphs(title, paragraphs, max_chars, overlap_paragraphs)
        for chunk_text in merged:
            normalized = clean_text(chunk_text)
            if len(normalized) < 200:
                continue
            key = dedup_key(normalized)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(
                {
                    "index": len(chunks) + 1,
                    "text": normalized,
                    "section_title": title,
                    "source": file_name,
                    "type": "text",
                }
            )
    return chunks, last_title


def split_pdf_windows(file_bytes: bytes, pages_per_batch: int, page_overlap: int) -> list[dict[str, Any]]:
    if pages_per_batch <= 0:
        raise ValueError("pages_per_batch must be > 0")
    if page_overlap < 0 or page_overlap >= pages_per_batch:
        raise ValueError("page_overlap must be between 0 and pages_per_batch - 1")

    reader = PdfReader(BytesIO(file_bytes))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("PDF has no pages")

    step = pages_per_batch - page_overlap
    windows: list[dict[str, Any]] = []
    start = 0
    while start < total_pages:
        end = min(start + pages_per_batch, total_pages)
        writer = PdfWriter()
        for i in range(start, end):
            writer.add_page(reader.pages[i])
        buffer = BytesIO()
        writer.write(buffer)
        windows.append({"start_page": start + 1, "end_page": end, "bytes": buffer.getvalue()})
        if end == total_pages:
            break
        start += step
    return windows


def convert_bytes_to_markdown(file_bytes: bytes, suffix: str) -> str:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name
        doc = converter.convert(temp_path).document
        return doc.export_to_markdown()
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def chunk_window_with_fallback(
    window: dict[str, Any],
    file_name: str,
    max_chars: int,
    overlap_paragraphs: int,
    previous_title: str = "",
) -> tuple[list[dict[str, Any]], str]:
    try:
        markdown = convert_bytes_to_markdown(window["bytes"], ".pdf")
        return build_chunks(markdown, file_name, max_chars, overlap_paragraphs, previous_title)
    except Exception:
        reader = PdfReader(BytesIO(window["bytes"]))
        page_chunks: list[dict[str, Any]] = []
        running_title = previous_title
        for idx in range(len(reader.pages)):
            writer = PdfWriter()
            writer.add_page(reader.pages[idx])
            buf = BytesIO()
            writer.write(buf)
            markdown = convert_bytes_to_markdown(buf.getvalue(), ".pdf")
            single_page_chunks, running_title = build_chunks(
                markdown,
                file_name,
                max_chars,
                overlap_paragraphs,
                running_title,
            )
            page_chunks.extend(single_page_chunks)
        return page_chunks, running_title


def chunk_file(
    *,
    file_name: str,
    file_bytes: bytes,
    title: str | None,
    max_chars: int,
    overlap_paragraphs: int,
    pages_per_batch: int,
    page_overlap: int,
    progress_writer: ProgressiveJsonWriter | None = None,
) -> dict[str, Any]:
    is_pdf = file_name.lower().endswith(".pdf")

    if not is_pdf:
        markdown = convert_bytes_to_markdown(file_bytes, Path(file_name).suffix or ".txt")
        chunks, _ = build_chunks(markdown, file_name, max_chars, overlap_paragraphs)
        if progress_writer is not None:
            progress_writer.set_windowing(None)
            for c in chunks:
                progress_writer.add_chunk(c)
        return {
            "title": title,
            "file_name": file_name,
            "chunking_strategy": "docling_section_paragraph",
            "windowing": None,
            "total_chunks": len(chunks),
            "chunks": chunks,
        }

    windows = split_pdf_windows(file_bytes, pages_per_batch, page_overlap)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    window_stats: list[dict[str, Any]] = []
    running_title = ""

    if progress_writer is not None:
        progress_writer.set_windowing({
            "pages_per_batch": pages_per_batch,
            "page_overlap": page_overlap,
            "total_windows": len(windows),
            "windows": [],
        })

    for idx, window in enumerate(windows, start=1):
        window_chunks, running_title = chunk_window_with_fallback(
            window,
            file_name,
            max_chars,
            overlap_paragraphs,
            running_title,
        )
        kept = 0
        for chunk in window_chunks:
            key = dedup_key(chunk["text"])
            if key in seen:
                continue
            seen.add(key)
            chunk["index"] = len(merged) + 1
            chunk["page_number"] = window["start_page"]
            chunk["page_range"] = f"{window['start_page']}-{window['end_page']}"
            merged.append(chunk)
            kept += 1
            if progress_writer is not None:
                progress_writer.add_chunk(chunk)

        window_stats.append({
            "window": idx,
            "start_page": window["start_page"],
            "end_page": window["end_page"],
            "chunks_after_dedup": kept,
        })
        if progress_writer is not None:
            progress_writer.set_windowing({
                "pages_per_batch": pages_per_batch,
                "page_overlap": page_overlap,
                "total_windows": len(windows),
                "windows": window_stats,
            })

    return {
        "title": title,
        "file_name": file_name,
        "chunking_strategy": "docling_section_paragraph",
        "windowing": {
            "pages_per_batch": pages_per_batch,
            "page_overlap": page_overlap,
            "total_windows": len(windows),
            "windows": window_stats,
        },
        "total_chunks": len(merged),
        "chunks": merged,
    }


def iter_chunk_events(
    *,
    file_name: str,
    file_bytes: bytes,
    title: str | None,
    max_chars: int,
    overlap_paragraphs: int,
    pages_per_batch: int,
    page_overlap: int,
):
    is_pdf = file_name.lower().endswith(".pdf")
    if not is_pdf:
        markdown = convert_bytes_to_markdown(file_bytes, Path(file_name).suffix or ".txt")
        chunks, _ = build_chunks(markdown, file_name, max_chars, overlap_paragraphs)
        for idx, chunk in enumerate(chunks, start=1):
            chunk["index"] = idx
            yield {"type": "chunk", "chunk": chunk}
        yield {"type": "done", "total_chunks": len(chunks)}
        return

    windows = split_pdf_windows(file_bytes, pages_per_batch, page_overlap)
    seen: set[str] = set()
    running_title = ""
    total = 0
    window_stats: list[dict[str, Any]] = []
    yield {
        "type": "meta",
        "title": title,
        "file_name": file_name,
        "chunking_strategy": "docling_section_paragraph",
        "windowing": {
            "pages_per_batch": pages_per_batch,
            "page_overlap": page_overlap,
            "total_windows": len(windows),
        },
    }

    for idx, window in enumerate(windows, start=1):
        window_chunks, running_title = chunk_window_with_fallback(
            window,
            file_name,
            max_chars,
            overlap_paragraphs,
            running_title,
        )
        kept = 0
        for chunk in window_chunks:
            key = dedup_key(chunk["text"])
            if key in seen:
                continue
            seen.add(key)
            total += 1
            kept += 1
            chunk["index"] = total
            chunk["page_number"] = window["start_page"]
            chunk["page_range"] = f"{window['start_page']}-{window['end_page']}"
            yield {"type": "chunk", "chunk": chunk}
        window_stats.append(
            {
                "window": idx,
                "start_page": window["start_page"],
                "end_page": window["end_page"],
                "chunks_after_dedup": kept,
            }
        )
        yield {"type": "window", "windowing": window_stats, "total_chunks": total}

    yield {
        "type": "done",
        "total_chunks": total,
        "windowing": {
            "pages_per_batch": pages_per_batch,
            "page_overlap": page_overlap,
            "total_windows": len(windows),
            "windows": window_stats,
        },
    }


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-path", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-paragraphs", type=int, default=1)
    parser.add_argument("--pages-per-batch", type=int, default=5)
    parser.add_argument("--page-overlap", type=int, default=1)
    args = parser.parse_args()

    path = Path(args.file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    writer = None
    if args.output_file:
        writer = ProgressiveJsonWriter(
            output_path=Path(args.output_file).resolve(),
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
    if args.output_file:
        Path(args.output_file).write_text(rendered, encoding="utf-8")
        print(f"Saved chunked output to: {Path(args.output_file).resolve()}")
    else:
        print(rendered)
