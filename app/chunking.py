import json
import math
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from pypdf import PdfReader, PdfWriter

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

from .text_utils import clean_text, dedup_key, split_paragraphs, strict_dedup_key, unique_hash

_converter = None
_converter_ready = False

_KNOWN_NON_TITLES = {
    "chapter",
    "contents",
    "table of contents",
    "notes",
}
_LIST_ITEM_PATTERNS = re.compile(r"^\s*[\u2022\-*]\s+")
_CHAPTER_WORD = re.compile(r"^chapter$", re.IGNORECASE)
_CHAPTER_NUMBER = re.compile(r"^(chapter\s+)?\d+[a-z]?$", re.IGNORECASE)
_CODE_TOKENS = (
    "public static void main",
    "system.out.println",
    "class ",
    "interface ",
    "import java.",
    "package ",
    "/*",
    "*/",
    "c:\\>",
    "javac ",
    "java ",
)

_CHAPTER_FONT_MIN = 27.0
_TOPIC_FONT_MIN = 19.0
_SUBTOPIC_FONT_MIN = 16.0
_BODY_FONT_MAX = 15.9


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


def merge_paragraphs(paragraphs: list[str], max_chars: int, overlap_paragraphs: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    min_overlap_chars = max(1, int(max_chars * 0.15))

    for para in paragraphs:
        tentative = "\n\n".join(window + [para]).strip()
        if len(tentative) <= max_chars:
            window.append(para)
            continue

        if window:
            chunks.append("\n\n".join(window).strip())
            carry: list[str] = []
            carried_chars = 0
            for prev_para in reversed(window):
                carry.insert(0, prev_para)
                carried_chars += len(prev_para)
                if carried_chars >= min_overlap_chars:
                    break
            if overlap_paragraphs > 0 and len(carry) > overlap_paragraphs:
                carry = carry[-overlap_paragraphs:]
            window = carry + [para]
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        sentence_window: list[str] = []
        for sentence in sentences:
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


def _clean_ocr_text(text: str) -> str:
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    # Only collapse spaced-out OCR tokens like "J a v a" or "F O R T R A N",
    # not normal prose such as "to fully understand".
    cleaned = re.sub(
        r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b",
        lambda match: re.sub(r"\s+", "", match.group(0)),
        cleaned,
    )

    # Add spacing back for smashed camel/pascal transitions, but avoid splitting acronyms.
    cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _token_vector(text: str) -> dict[str, float]:
    tokens = re.findall(r"[a-z0-9]+", clean_text(text).lower())
    vector: dict[str, float] = {}
    for token in tokens:
        vector[token] = vector.get(token, 0.0) + 1.0
    return vector


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    common = set(left).intersection(right)
    dot = sum(left[token] * right[token] for token in common)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def apply_chunk_overlap(chunks: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    if len(chunks) < 2:
        return chunks

    overlap_chars = max(1, int(max_chars * 0.15))
    previous_text = clean_text(chunks[0].get("data", chunks[0].get("text", "")))
    for chunk in chunks[1:]:
        current_text = clean_text(chunk.get("data", chunk.get("text", "")))
        if not previous_text or not current_text:
            previous_text = current_text
            continue

        overlap_text = previous_text[-overlap_chars:].strip()
        if not overlap_text or current_text.startswith(overlap_text):
            previous_text = current_text
            continue

        chunk["data"] = clean_text(f"{overlap_text} {current_text}")
        previous_text = chunk["data"]

    return chunks


def reduce_chunk_noise(chunks: list[dict[str, Any]], min_chunk_chars: int = 220) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    previous_chapter = ""
    previous_topic = ""
    previous_sub_topic = ""
    for chunk in chunks:
        text = _clean_ocr_text(chunk.get("data", chunk.get("text", "")))
        if not text:
            continue

        chunk = dict(chunk)
        chunk["data"] = text
        chapter = chunk.get("chapter", chunk.get("chapter_title", ""))
        topic = chunk.get("topic", chunk.get("topic_title", ""))
        sub_topic = chunk.get("sub_topic", chunk.get("sub_topic_title", ""))

        if chapter != previous_chapter:
            previous_topic = ""
            previous_sub_topic = ""

        if not topic:
            topic = previous_topic
        if not sub_topic and topic and topic == previous_topic:
            sub_topic = previous_sub_topic

        chunk["topic"] = topic
        chunk["sub_topic"] = sub_topic

        if cleaned:
            prev = cleaned[-1]
            prev_text = _clean_ocr_text(prev.get("data", prev.get("text", "")))

            if dedup_key(prev_text) == dedup_key(text) or text in prev_text or prev_text in text:
                if len(text) > len(prev_text):
                    prev["data"] = text
                prev["page_to"] = max(int(prev.get("page_to", 0)), int(chunk.get("page_to", 0)))
                prev["page_range"] = f"{prev.get('page_from', 1)}-{prev.get('page_to', prev.get('page_from', 1))}"
                continue

            if (
                len(text) < min_chunk_chars
                and prev.get("chapter", prev.get("chapter_title")) == chunk.get("chapter", chunk.get("chapter_title"))
                and prev.get("topic", prev.get("topic_title")) == chunk.get("topic", chunk.get("topic_title"))
                and prev.get("sub_topic", prev.get("sub_topic_title")) == chunk.get("sub_topic", chunk.get("sub_topic_title"))
                and prev.get("type", "text") == chunk.get("type", "text")
            ):
                prev["data"] = clean_text(f"{prev_text}\n\n{text}")
                prev["page_to"] = max(int(prev.get("page_to", 0)), int(chunk.get("page_to", 0)))
                prev["page_range"] = f"{prev.get('page_from', 1)}-{prev.get('page_to', prev.get('page_from', 1))}"
                continue

        cleaned.append(chunk)
        previous_chapter = chapter or previous_chapter
        previous_topic = topic or previous_topic
        previous_sub_topic = sub_topic or previous_sub_topic

    for idx, chunk in enumerate(cleaned, start=1):
        chunk["index"] = idx
    return cleaned


def _docling_converter():
    global _converter, _converter_ready
    if _converter is not None:
        return _converter
    if _converter_ready:
        return None

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_code_enrichment = False
    pipeline_options.do_formula_enrichment = False
    pipeline_options.do_table_structure = True
    pipeline_options.generate_picture_images = False
    pipeline_options.do_picture_description = False
    pipeline_options.do_picture_classification = False

    _converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    _converter_ready = True
    return _converter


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


def extract_page_chapters(file_bytes: bytes) -> dict[int, str]:
    reader = PdfReader(BytesIO(file_bytes))
    current_chapter = ""
    page_chapters: dict[int, str] = {}

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        lines = [clean_text(line) for line in raw_text.splitlines()]
        lines = [line for line in lines if line]

        for idx, line in enumerate(lines):
            if not _CHAPTER_WORD.fullmatch(line):
                continue

            candidate_lines: list[str] = []
            saw_number = False
            for follow in lines[idx + 1 : idx + 8]:
                if _CHAPTER_NUMBER.fullmatch(follow):
                    saw_number = True
                    continue
                if not saw_number:
                    continue
                normalized = _normalize_heading_text(follow)
                if not normalized:
                    continue
                if candidate_lines:
                    # Stop once normal body text starts. Chapter-title continuation
                    # lines stay concise and title-like.
                    if not _looks_like_section_title(normalized):
                        break
                candidate_lines.append(normalized)
                if len(candidate_lines) >= 3:
                    break

            if candidate_lines:
                current_chapter = clean_text(" ".join(candidate_lines))
                break

        if current_chapter:
            page_chapters[page_number] = current_chapter

    return page_chapters


def extract_page_typography(file_bytes: bytes) -> dict[int, list[dict[str, Any]]]:
    if fitz is None:
        return {}

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page_meta: dict[int, list[dict[str, Any]]] = {}
    try:
        for page_number, page in enumerate(doc, start=1):
            entries: list[dict[str, Any]] = []
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = clean_text(" ".join(span.get("text", "") for span in spans))
                    if not line_text:
                        continue
                    line_size = max(float(span.get("size", 0.0)) for span in spans) if spans else 0.0
                    entries.append({"text": _normalize_heading_text(line_text), "size": line_size})
            page_meta[page_number] = entries
    finally:
        doc.close()
    return page_meta


def resolve_text_font_metadata(
    text: str,
    page_number: int,
    page_typography: dict[int, list[dict[str, Any]]] | None,
) -> tuple[float, str]:
    if not text or not page_typography:
        return 0.0, "body"

    normalized = _normalize_heading_text(text)
    if not normalized:
        return 0.0, "body"

    entries = page_typography.get(page_number, [])
    best_size = 0.0
    for entry in entries:
        entry_text = entry.get("text", "")
        if not entry_text:
            continue
        if normalized == entry_text:
            best_size = max(best_size, float(entry.get("size", 0.0)))
            continue
        shorter, longer = sorted((normalized, entry_text), key=len)
        if len(shorter) >= 12 and longer.startswith(shorter):
            best_size = max(best_size, float(entry.get("size", 0.0)))

    if best_size >= _CHAPTER_FONT_MIN:
        return best_size, "chapter"
    if best_size >= _TOPIC_FONT_MIN:
        return best_size, "topic"
    if best_size >= _SUBTOPIC_FONT_MIN:
        return best_size, "subtopic"
    if 0 < best_size <= _BODY_FONT_MAX:
        return best_size, "body"
    return best_size, "body"


def convert_bytes_to_doc(file_bytes: bytes, suffix: str):
    converter = _docling_converter()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name
        if converter is None:
            return None
        return converter.convert(temp_path).document
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _label_text(item: Any) -> str:
    label = getattr(item, "label", None)
    if label is None:
        return ""
    try:
        label = getattr(label, "value", label)
    except Exception:
        pass
    return clean_text(str(label)).lower()


def _content_layer_text(item: Any) -> str:
    layer = getattr(item, "content_layer", None)
    if layer is None:
        return ""
    try:
        layer = getattr(layer, "value", layer)
    except Exception:
        pass
    return clean_text(str(layer)).lower()


def _extract_item_text(item: Any, doc: Any | None = None) -> str:
    for attr in ("text", "orig", "caption", "body"):
        value = getattr(item, attr, None)
        if isinstance(value, str) and clean_text(value):
            return value
    for attr in ("export_to_markdown", "to_markdown", "export_to_text"):
        fn = getattr(item, attr, None)
        if callable(fn):
            try:
                if doc is not None and attr == "export_to_markdown":
                    value = fn(doc=doc)
                else:
                    value = fn()
                if isinstance(value, str) and clean_text(value):
                    return value
            except Exception:
                continue
    return ""


def _extract_pages(item: Any) -> tuple[int, int]:
    page_no = getattr(item, "page_no", None)
    if isinstance(page_no, int) and page_no > 0:
        return page_no, page_no
    prov = getattr(item, "prov", None)
    if isinstance(prov, list) and prov:
        pages: list[int] = []
        for p in prov:
            value = getattr(p, "page_no", None)
            if isinstance(value, int) and value > 0:
                pages.append(value)
        if pages:
            return min(pages), max(pages)
    return 1, 1


def _is_heading_label(label: str) -> bool:
    return any(token in label for token in ("title", "heading", "header", "section_header", "subtitle"))


def _is_picture_label(label: str) -> bool:
    return any(token in label for token in ("picture", "figure", "image", "illustration", "photo"))


def _normalize_heading_text(text: str) -> str:
    cleaned = clean_text(text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-")
    return cleaned


def _is_chapter_marker(text: str) -> bool:
    cleaned = _normalize_heading_text(text)
    return bool(_CHAPTER_WORD.fullmatch(cleaned) or _CHAPTER_NUMBER.fullmatch(cleaned))


def _looks_like_section_title(text: str) -> bool:
    cleaned = _normalize_heading_text(text)
    if not cleaned:
        return False
    if len(cleaned) < 3 or len(cleaned) > 100:
        return False
    if cleaned.endswith((".", "?", "!", ";", ",")):
        return False
    if cleaned.lower() in _KNOWN_NON_TITLES:
        return False
    if _LIST_ITEM_PATTERNS.search(cleaned):
        return False
    words = cleaned.split()
    if len(words) == 1:
        word = words[0]
        return len(word) >= 4 and word[0].isupper() and word.isalpha()
    if len(words) > 12:
        return False
    if re.search(r"[^A-Za-z0-9\s\-&'/():,]", cleaned):
        return False
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if not alpha_words:
        return False
    title_like = 0
    for word in alpha_words:
        base = word.strip("-&'/():,")
        if base and base[0].isupper():
            title_like += 1
    return title_like >= max(1, int(len(alpha_words) * 0.6))


def _is_noise_chunk(text: str) -> bool:
    if not text or len(text) < 120:
        return True
    alpha_count = sum(1 for c in text if c.isalnum() or c.isspace())
    if alpha_count / len(text) < 0.6:
        return True
    words = text.split()
    if len(words) > 15:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.25:
            return True
    return False


def _is_code_label(label: str) -> bool:
    return any(token in label for token in ("code", "program_listing", "listing", "source"))


def _looks_like_code_block(text: str) -> bool:
    lower = text.lower()
    token_hits = sum(1 for token in _CODE_TOKENS if token in lower)
    if token_hits >= 2:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return False
    code_like = 0
    for line in lines:
        if (
            line.endswith("{")
            or line.endswith("}")
            or line.endswith(";")
            or line.startswith("//")
            or line.startswith("/*")
            or line.startswith("*")
        ):
            code_like += 1
    return code_like >= max(2, len(lines) // 2)


def _clean_table_text(text: str) -> str:
    lines = [clean_text(line) for line in text.splitlines()]
    out: list[str] = []
    for line in lines:
        if not line:
            continue
        compact = line.replace("|", "").replace("-", "").replace(":", "").strip()
        if not compact:
            continue
        if "|" in line:
            cells = [clean_text(cell) for cell in line.split("|")]
            cells = [cell for cell in cells if cell]
            if len(cells) >= 2:
                out.append(" | ".join(cells))
                continue
        out.append(line)
    return "\n".join(out).strip()


def _is_page_furniture(label: str, layer: str) -> bool:
    if layer and layer != "body":
        return True
    return any(token in label for token in ("page_header", "page_footer"))


def _chunk_type_from_label(label: str) -> str:
    if "table" in label:
        return "table"
    return "text"


def _heading_from_font_level(font_level: str, text: str, chapter_title: str) -> tuple[str, str]:
    normalized = _normalize_heading_text(text)
    if not normalized or normalized == chapter_title:
        return "", ""
    if font_level == "topic":
        return normalized, ""
    if font_level == "subtopic":
        return "", normalized
    return "", ""


def _iterate_items(doc: Any):
    if doc is None:
        return
    iter_items = getattr(doc, "iterate_items", None)
    if callable(iter_items):
        for entry in iter_items():
            if isinstance(entry, tuple) and entry:
                yield entry[0]
            else:
                yield entry
        return
    items = getattr(doc, "items", None)
    if isinstance(items, list):
        for item in items:
            yield item


def _item_sort_key(item: Any) -> tuple[int, float, float]:
    page_from, _ = _extract_pages(item)
    prov = getattr(item, "prov", None)
    top = 0.0
    left = 0.0
    if isinstance(prov, list) and prov:
        first = prov[0]
        bbox = getattr(first, "bbox", None)
        if bbox is not None:
            top = float(getattr(bbox, "t", 0.0))
            left = float(getattr(bbox, "l", 0.0))
    return page_from, -top, left


def _parse_heading_state(state: str) -> tuple[str, str, str]:
    if not state:
        return "", "", ""
    parts = state.split("\n", 2)
    while len(parts) < 3:
        parts.append("")
    return parts[0], parts[1], parts[2]


def _encode_heading_state(chapter: str, topic: str, sub_topic: str) -> str:
    return "\n".join([chapter or "", topic or "", sub_topic or ""])


def build_chunks_from_doc(
    doc: Any,
    file_name: str,
    max_chars: int,
    overlap_paragraphs: int,
    previous_title: str = "",
    page_offset: int = 0,
    page_chapters: dict[int, str] | None = None,
    page_typography: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    provisional: list[dict[str, Any]] = []
    semantic_vectors: list[dict[str, float]] = []
    current_chapter, current_topic, current_subtopic = _parse_heading_state(previous_title)
    if not current_chapter:
        current_chapter = previous_title
    pending_chapter = False
    last_topic_by_chapter: dict[str, str] = {}
    if current_chapter and current_topic:
        last_topic_by_chapter[current_chapter] = current_topic
    ordered_items = sorted(list(_iterate_items(doc)), key=_item_sort_key)

    for item in ordered_items:
        label = _label_text(item)
        layer = _content_layer_text(item)

        if _is_page_furniture(label, layer):
            continue
        if _is_picture_label(label):
            continue

        raw_text = _extract_item_text(item, doc)
        if not clean_text(raw_text):
            continue
        raw_text = _normalize_heading_text(raw_text)

        page_from, page_to = _extract_pages(item)
        page_from += page_offset
        page_to += page_offset

        page_chapter = page_chapters.get(page_from, "") if page_chapters else ""
        if page_chapter:
            if page_chapter != current_chapter:
                current_topic = last_topic_by_chapter.get(page_chapter, "")
                current_subtopic = ""
            current_chapter = page_chapter

        font_size, font_level = resolve_text_font_metadata(raw_text, page_from, page_typography)
        is_heading = _is_heading_label(label) or (font_level in {"chapter", "topic", "subtopic"} and _looks_like_section_title(raw_text))

        if is_heading:
            if _is_chapter_marker(raw_text):
                pending_chapter = True
                continue
            if pending_chapter and raw_text:
                current_chapter = raw_text
                current_topic = last_topic_by_chapter.get(current_chapter, "")
                current_subtopic = ""
                pending_chapter = False
                continue
            if raw_text == current_chapter:
                current_topic = ""
                current_subtopic = ""
                continue
            topic_title, sub_topic_title = _heading_from_font_level(font_level, raw_text, current_chapter)
            if topic_title:
                current_topic = topic_title
                if current_chapter:
                    last_topic_by_chapter[current_chapter] = current_topic
                current_subtopic = ""
                continue
            if sub_topic_title:
                if not current_topic and current_chapter:
                    current_topic = last_topic_by_chapter.get(current_chapter, "")
                current_subtopic = sub_topic_title
                continue
            if _looks_like_section_title(raw_text) and current_topic and raw_text != current_topic:
                current_subtopic = raw_text
                continue
            if _looks_like_section_title(raw_text):
                current_topic = raw_text
                if current_chapter:
                    last_topic_by_chapter[current_chapter] = current_topic
                current_subtopic = ""
                continue

        if _is_code_label(label) or _looks_like_code_block(raw_text):
            continue

        chunk_type = _chunk_type_from_label(label)
        if chunk_type == "table":
            raw_text = _clean_table_text(raw_text)
        else:
            raw_text = _clean_ocr_text(raw_text)
        if not raw_text:
            continue

        provisional.append(
            {
                "text": raw_text,
                "chapter_title": current_chapter or "Document",
                "topic_title": current_topic or last_topic_by_chapter.get(current_chapter, ""),
                "sub_topic_title": current_subtopic,
                "type": chunk_type,
                "source": file_name,
                "page_from": page_from,
                "page_to": page_to,
            }
        )

    merged_items: list[dict[str, Any]] = []
    for item in provisional:
        text = clean_text(item.get("text", ""))
        if not text:
            continue
        if not merged_items:
            merged_items.append(dict(item))
            continue

        prev = merged_items[-1]
        can_merge = (
            prev.get("type") == item.get("type")
            and prev.get("chapter_title") == item.get("chapter_title")
            and prev.get("topic_title") == item.get("topic_title")
            and prev.get("sub_topic_title") == item.get("sub_topic_title")
            and int(item.get("page_from", 0)) <= int(prev.get("page_to", 0)) + 1
            and len(clean_text(prev.get("text", ""))) + len(text) <= int(max_chars * 1.8)
        )
        if can_merge:
            prev["text"] = clean_text(f"{prev.get('text', '')}\n\n{text}")
            prev["page_to"] = max(int(prev.get("page_to", 0)), int(item.get("page_to", 0)))
            continue
        merged_items.append(dict(item))

    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    strict_seen: set[str] = set()

    for item in merged_items:
        base_text = clean_text(item.get("text", ""))
        if not base_text:
            continue
        paragraphs = split_paragraphs(base_text)
        merged_texts = merge_paragraphs(paragraphs, max_chars, overlap_paragraphs)

        for chunk_text in merged_texts:
            normalized = _clean_ocr_text(chunk_text)
            if _is_noise_chunk(normalized):
                continue

            key = dedup_key(normalized)
            strict_key = strict_dedup_key(normalized)
            if strict_key in strict_seen or key in seen:
                continue

             # Semantic dedup for near-duplicate chunks.
            new_vector = _token_vector(normalized)
            is_semantic_duplicate = False
            for existing_vector in semantic_vectors:
                if _cosine_similarity(new_vector, existing_vector) > 0.92:
                    is_semantic_duplicate = True
                    break
            if is_semantic_duplicate:
                continue

            seen.add(key)
            strict_seen.add(strict_key)
            semantic_vectors.append(new_vector)

            page_from = int(item.get("page_from", 1))
            page_to = int(item.get("page_to", page_from))
            topic = item.get("topic_title", "")
            sub_topic = item.get("sub_topic_title", "")

            chunks.append(
                {
                    "index": len(chunks) + 1,
                    "chapter": item.get("chapter_title", "Document"),
                    "topic": topic,
                    "sub_topic": sub_topic,
                    "data": normalized,
                    "source": file_name,
                    "page_number": page_from,
                    "page_range": f"{page_from}-{page_to}",
                    "page_from": page_from,
                    "page_to": page_to,
                    "unique_hash": unique_hash(normalized),
                }
            )

    return chunks, _encode_heading_state(current_chapter, current_topic, current_subtopic)


def chunk_window_with_fallback(
    window: dict[str, Any],
    file_name: str,
    max_chars: int,
    overlap_paragraphs: int,
    previous_title: str = "",
    page_chapters: dict[int, str] | None = None,
    page_typography: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    try:
        doc = convert_bytes_to_doc(window["bytes"], ".pdf")
        offset = max(window["start_page"] - 1, 0)
        return build_chunks_from_doc(
            doc,
            file_name,
            max_chars,
            overlap_paragraphs,
            previous_title,
            page_offset=offset,
            page_chapters=page_chapters,
            page_typography=page_typography,
        )
    except Exception:
        return [], previous_title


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
        doc = convert_bytes_to_doc(file_bytes, Path(file_name).suffix or ".txt")
        chunks, _ = build_chunks_from_doc(doc, file_name, max_chars, overlap_paragraphs)
        chunks = reduce_chunk_noise(chunks)
        chunks = apply_chunk_overlap(chunks, max_chars)
        if progress_writer is not None:
            progress_writer.set_windowing(None)
            for c in chunks:
                progress_writer.add_chunk(c)
        return {
            "title": title,
            "file_name": file_name,
            "chunking_strategy": "docling_linear_page_chunks",
            "windowing": None,
            "total_chunks": len(chunks),
            "chunks": chunks,
        }

    windows = split_pdf_windows(file_bytes, 1, 0)
    page_chapters = extract_page_chapters(file_bytes)
    page_typography = extract_page_typography(file_bytes)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    strict_seen: set[str] = set()
    window_stats: list[dict[str, Any]] = []
    running_title = ""

    if progress_writer is not None:
        progress_writer.set_windowing(
            {
                "pages_per_batch": 1,
                "page_overlap": 0,
                "total_windows": len(windows),
                "windows": [],
            }
        )

    for idx, window in enumerate(windows, start=1):
        window_chunks, running_title = chunk_window_with_fallback(
            window,
            file_name,
            max_chars,
            overlap_paragraphs,
            running_title,
            page_chapters=page_chapters,
            page_typography=page_typography,
        )
        kept = 0
        for chunk in window_chunks:
            key = dedup_key(chunk["data"])
            strict_key = strict_dedup_key(chunk["data"])
            if strict_key in strict_seen or key in seen:
                continue
            seen.add(key)
            strict_seen.add(strict_key)
            chunk["index"] = len(merged) + 1
            if not chunk.get("unique_hash"):
                chunk["unique_hash"] = unique_hash(chunk["data"])
            merged.append(chunk)
            kept += 1
            if progress_writer is not None:
                progress_writer.add_chunk(chunk)

        window_stats.append(
            {
                "window": idx,
                "start_page": window["start_page"],
                "end_page": window["end_page"],
                "chunks_after_dedup": kept,
            }
        )
        if progress_writer is not None:
            progress_writer.set_windowing(
                {
                    "pages_per_batch": 1,
                    "page_overlap": 0,
                    "total_windows": len(windows),
                    "windows": window_stats,
                }
            )

    merged = reduce_chunk_noise(merged)
    merged = apply_chunk_overlap(merged, max_chars)

    return {
        "title": title,
        "file_name": file_name,
        "chunking_strategy": "docling_linear_page_chunks",
        "windowing": {
            "pages_per_batch": 1,
            "page_overlap": 0,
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
        doc = convert_bytes_to_doc(file_bytes, Path(file_name).suffix or ".txt")
        chunks, _ = build_chunks_from_doc(doc, file_name, max_chars, overlap_paragraphs)
        chunks = reduce_chunk_noise(chunks)
        chunks = apply_chunk_overlap(chunks, max_chars)
        for idx, chunk in enumerate(chunks, start=1):
            chunk["index"] = idx
            yield {"type": "chunk", "chunk": chunk}
        yield {"type": "done", "total_chunks": len(chunks)}
        return

    windows = split_pdf_windows(file_bytes, 1, 0)
    page_chapters = extract_page_chapters(file_bytes)
    page_typography = extract_page_typography(file_bytes)
    seen: set[str] = set()
    strict_seen: set[str] = set()
    running_title = ""
    total = 0
    window_stats: list[dict[str, Any]] = []

    yield {
        "type": "meta",
        "title": title,
        "file_name": file_name,
        "chunking_strategy": "docling_linear_page_chunks",
        "windowing": {
            "pages_per_batch": 1,
            "page_overlap": 0,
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
            page_chapters=page_chapters,
            page_typography=page_typography,
        )
        kept = 0
        for chunk in window_chunks:
            key = dedup_key(chunk["data"])
            strict_key = strict_dedup_key(chunk["data"])
            if strict_key in strict_seen or key in seen:
                continue
            seen.add(key)
            strict_seen.add(strict_key)
            total += 1
            kept += 1
            chunk["index"] = total
            if not chunk.get("unique_hash"):
                chunk["unique_hash"] = unique_hash(chunk["data"])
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
            "pages_per_batch": 1,
            "page_overlap": 0,
            "total_windows": len(windows),
            "windows": window_stats,
        },
    }
