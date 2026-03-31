import argparse
import json
from pathlib import Path

import uvicorn

from .api import app
from .chunking import ProgressiveJsonWriter, chunk_file
from .config import DEFAULT_RELOAD, HOST, PORT


def run_cli(args: argparse.Namespace) -> None:
    path = Path(args.file_path).resolve()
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-path")
    parser.add_argument("--title", default=None)
    parser.add_argument("--output-file", default=None)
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
