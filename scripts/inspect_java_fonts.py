from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class Target:
    label: str
    text: str


TARGETS = [
    Target("chapter-name", "The History and Evolution of Java"),
    Target("topic-name", "Java’s Lineage"),
    Target("topic-name", "The Birth of Modern Programming: C"),
    Target("normal-name", "Rigidity versus extensibility"),
    Target("topic-name", "The Evolution of Java"),
    Target("subtopic-name", "Encapsulation"),
    Target("topic-name", "The Bitwise Operators"),
    Target("topic-name", "The Bitwise Logical Operators"),
    Target("sub-topic", "The Bitwise NOT"),
    Target(
        "normal-name",
        "Also called the bitwise complement, the unary NOT operator, ~, inverts all of the bits of its operand. For example, the number 42, which has the following bit pattern:",
    ),
    Target(
        "normal-name",
        "Since the bitwise operators manipulate the bits within an integer",
    ),
]


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = " ".join(text.split())
    return text.strip()


def collect_lines(page: fitz.Page) -> list[dict]:
    page_dict = page.get_text("dict")
    lines: list[dict] = []
    for block in page_dict.get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            text = normalize(" ".join(span.get("text", "") for span in spans))
            if not text:
                continue
            sizes = [float(span.get("size", 0.0)) for span in spans if span.get("text", "").strip()]
            fonts = [span.get("font", "") for span in spans if span.get("text", "").strip()]
            lines.append(
                {
                    "text": text,
                    "max_size": max(sizes) if sizes else 0.0,
                    "min_size": min(sizes) if sizes else 0.0,
                    "fonts": fonts,
                    "bbox": line.get("bbox"),
                }
            )
    return lines


def find_matches(pdf_path: Path, max_pages: int) -> None:
    doc = fitz.open(pdf_path)
    try:
        all_targets = [(target, normalize(target.text)) for target in TARGETS]
        print(f"PDF: {pdf_path}")
        print(f"Scanning pages: 1 to {min(max_pages, len(doc))}")
        print("-" * 100)

        for page_index in range(min(max_pages, len(doc))):
            page = doc[page_index]
            lines = collect_lines(page)
            page_no = page_index + 1
            for target, normalized_target in all_targets:
                for line in lines:
                    line_text = line["text"]
                    if normalized_target == line_text or normalized_target in line_text or line_text in normalized_target:
                        print(f"page={page_no:>3} | kind={target.label:<13} | size={line['max_size']:<6.2f} | text={target.text}")
                        print(f"         line_text={line_text}")
                        print(f"         min_size={line['min_size']:.2f} | fonts={sorted(set(line['fonts']))}")
                        print(f"         bbox={line['bbox']}")
                        print("-" * 100)
                        break
    finally:
        doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect font sizes for target text in java.pdf")
    parser.add_argument(
        "--file-path",
        default="java.pdf",
        help="Path to the PDF file. Defaults to java.pdf in the current directory.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=100,
        help="Number of pages to scan from the start of the PDF.",
    )
    args = parser.parse_args()

    pdf_path = Path(args.file_path).resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    find_matches(pdf_path, max_pages=args.max_pages)


if __name__ == "__main__":
    main()
