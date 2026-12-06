"""
ingestion/chunking.py

Structure-aware chunking for parsed PDFs.

Two strategies are kept side by side so retrieval improvements can be
measured against the original behaviour (see evaluation/):

`chunk_document()` — current, page-accurate strategy:
    * Splits the document into sections at detected headings, cutting at
      the heading's actual position on its page (a page shared by two
      sections is split between them instead of being duplicated).
    * Packs whole lines into ~1,000-character chunks, preferring to end a
      chunk at a sentence boundary, with a small line-level overlap.
    * Records the exact first/last page of each chunk's own text, so a
      citation points at 1–2 pages rather than a whole section.
    * Tags every chunk with the report's fiscal year (from the file name),
      which enables year-aware retrieval.

`chunk_document_legacy()` — the original strategy: page-level section
grouping and fixed 1,800-character windows, every sub-chunk tagged with the
full section page range. Used only to rebuild the evaluation baseline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from utils.logger import get_logger
from utils.parser import ParsedDocument

logger = get_logger(__name__)

# --- current strategy -------------------------------------------------------
# bge-base-en-v1.5 has a 512-token context; ~1,000 characters (number-heavy
# table text can be ~1 token per 2.5 chars)
# plus the contextual header stays well inside it and keeps chunks focused
# on one topic/table.
_TARGET_CHUNK_CHARS = 1000
_MAX_CHUNK_CHARS = 1400
_OVERLAP_CHARS = 150

# --- legacy strategy ----------------------------------------------------------
_LEGACY_MAX_CHUNK_CHARS = 1800
_LEGACY_CHUNK_OVERLAP_CHARS = 200

_FISCAL_YEAR_IN_NAME = re.compile(r"(20\d{2})")
_PAGE_NUMBER_LINE = re.compile(r"^\d{1,3}$")
_SENTENCE_END = (".", ":", ";", "%", ")")


@dataclass
class DocumentChunk:
    """
    A single chunk of a parsed document.

    Attributes:
        chunk_id: Unique identifier, e.g. "NASDAQ_MSFT_2023::0003".
        text: The chunk's text content.
        section_title: Section heading the chunk belongs to ("Untitled"
            for content before the first heading, e.g. the cover page).
        source_document: File name of the originating PDF.
        start_page: First page (1-indexed) of the chunk's text.
        end_page: Last page (1-indexed) of the chunk's text.
        fiscal_year: Fiscal year of the report (parsed from the file name),
            or None if it can't be determined.
    """

    chunk_id: str
    text: str
    section_title: str
    source_document: str
    start_page: int
    end_page: int
    fiscal_year: int | None = None


def fiscal_year_from_filename(name: str) -> int | None:
    """Fiscal year encoded in a report file name, e.g. "NASDAQ_MSFT_2024.pdf" -> 2024."""
    match = _FISCAL_YEAR_IN_NAME.search(name)
    return int(match.group(1)) if match else None


def contextual_text(
    text: str, section_title: str, source_document: str, fiscal_year: int | None
) -> str:
    """Text used for embedding and keyword indexing: the chunk prefixed with a
    short header naming the report, fiscal year and section.

    Chunks of financial tables often don't mention the year or company at all
    ("Research and development $ 29,510 $ 27,195"); the header gives both
    dense and BM25 retrieval that missing context.
    """
    year = f"fiscal year {fiscal_year} " if fiscal_year else ""
    return f"Microsoft {year}annual report (10-K). Section: {section_title}.\n{text}"


# =============================================================================
# Current strategy
# =============================================================================
def chunk_document(parsed: ParsedDocument) -> list[DocumentChunk]:
    """Split a parsed document into page-accurate, section-aligned chunks.

    Args:
        parsed: The output of `utils.parser.parse_pdf`.

    Returns:
        DocumentChunk objects in document order.
    """
    doc_name = parsed.source_path.name
    fiscal_year = fiscal_year_from_filename(doc_name)
    sections = _split_into_page_segments(parsed)

    chunks: list[DocumentChunk] = []
    for section_title, segments in sections:
        lines = [
            (page, line.strip())
            for page, segment_text in segments
            for line in segment_text.splitlines()
            if line.strip() and not _PAGE_NUMBER_LINE.match(line.strip())
        ]
        for chunk_lines in _pack_lines(lines):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{parsed.source_path.stem}::{len(chunks) + 1:04d}",
                    text="\n".join(line for _, line in chunk_lines),
                    section_title=section_title,
                    source_document=doc_name,
                    start_page=chunk_lines[0][0],
                    end_page=chunk_lines[-1][0],
                    fiscal_year=fiscal_year,
                )
            )

    logger.info(
        "Chunked %s into %d chunks across %d sections (fiscal_year=%s).",
        doc_name,
        len(chunks),
        len(sections),
        fiscal_year,
    )
    return chunks


def _split_into_page_segments(parsed: ParsedDocument) -> list[tuple[str, list[tuple[int, str]]]]:
    """Group page text into sections, splitting pages at heading positions.

    Returns:
        [(section_title, [(page_number, text_on_that_page), ...]), ...]
    """
    pages = sorted(parsed.page_texts)
    headings_by_page: dict[int, list[str]] = {}
    for heading in parsed.headings:  # already in document order
        headings_by_page.setdefault(heading.page_number, []).append(heading.text)

    sections: list[tuple[str, list[tuple[int, str]]]] = []
    current_title = "Untitled"
    current_segments: list[tuple[int, str]] = []

    def close_section() -> None:
        if any(text.strip() for _, text in current_segments):
            sections.append((current_title, list(current_segments)))

    for page in pages:
        text = parsed.page_texts[page]
        cursor = 0
        for title in headings_by_page.get(page, []):
            position = text.find(title, cursor)
            if position < 0:
                continue  # heading text not found verbatim; keep current section
            current_segments.append((page, text[cursor:position]))
            close_section()
            current_title, current_segments = title, []
            cursor = position
        current_segments.append((page, text[cursor:]))
    close_section()
    return sections


def _pack_lines(lines: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Pack (page, line) pairs into chunks of ~_TARGET_CHUNK_CHARS.

    A chunk is closed once it reaches the target size at a line that ends a
    sentence (or unconditionally at _MAX_CHUNK_CHARS). The next chunk starts
    with the last ~_OVERLAP_CHARS of lines for continuity.
    """
    chunks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for page, line in lines:
        current.append((page, line))
        size += len(line) + 1
        at_boundary = line.endswith(_SENTENCE_END)
        if (size >= _TARGET_CHUNK_CHARS and at_boundary) or size >= _MAX_CHUNK_CHARS:
            chunks.append(current)
            overlap: list[tuple[int, str]] = []
            overlap_size = 0
            for item in reversed(current):
                if overlap_size + len(item[1]) > _OVERLAP_CHARS:
                    break
                overlap.insert(0, item)
                overlap_size += len(item[1]) + 1
            current, size = overlap, overlap_size
    # Keep the tail unless it is only overlap already contained in the previous chunk.
    if current and (not chunks or current != chunks[-1][-len(current):]):
        chunks.append(current)
    return chunks


# =============================================================================
# Legacy strategy (evaluation baseline only)
# =============================================================================
def chunk_document_legacy(parsed: ParsedDocument) -> list[DocumentChunk]:
    """The original chunker: page-level sections and fixed-size windows.

    Kept unchanged so the evaluation baseline can be rebuilt exactly.
    """
    doc_name = parsed.source_path.name
    sections = _legacy_split_into_sections(parsed)

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for section_title, start_page, end_page, section_text in sections:
        if not section_text.strip():
            continue
        for sub_text, sub_start, sub_end in _legacy_split_long_section(
            section_text, start_page, end_page
        ):
            chunk_index += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{parsed.source_path.stem}::{chunk_index:04d}",
                    text=sub_text.strip(),
                    section_title=section_title,
                    source_document=doc_name,
                    start_page=sub_start,
                    end_page=sub_end,
                )
            )
    return chunks


def _legacy_split_into_sections(parsed: ParsedDocument) -> list[tuple[str, int, int, str]]:
    if not parsed.headings:
        full_text = "\n".join(parsed.page_texts[p] for p in sorted(parsed.page_texts))
        first_page = min(parsed.page_texts) if parsed.page_texts else 1
        last_page = max(parsed.page_texts) if parsed.page_texts else 1
        return [("Untitled", first_page, last_page, full_text)]

    ordered_headings = sorted(parsed.headings, key=lambda h: h.page_number)
    sections: list[tuple[str, int, int, str]] = []
    all_pages = sorted(parsed.page_texts)
    first_heading_page = ordered_headings[0].page_number

    leading_pages = [p for p in all_pages if p < first_heading_page]
    if leading_pages:
        leading_text = "\n".join(parsed.page_texts[p] for p in leading_pages)
        sections.append(("Untitled", leading_pages[0], leading_pages[-1], leading_text))

    for i, heading in enumerate(ordered_headings):
        start_page = heading.page_number
        end_page = (
            ordered_headings[i + 1].page_number
            if i + 1 < len(ordered_headings)
            else (all_pages[-1] if all_pages else start_page)
        )
        section_pages = [p for p in all_pages if start_page <= p <= end_page]
        if not section_pages:
            continue
        section_text = "\n".join(parsed.page_texts[p] for p in section_pages)
        sections.append((heading.text, section_pages[0], section_pages[-1], section_text))
    return sections


def _legacy_split_long_section(
    text: str, start_page: int, end_page: int
) -> list[tuple[str, int, int]]:
    if len(text) <= _LEGACY_MAX_CHUNK_CHARS:
        return [(text, start_page, end_page)]
    sub_chunks: list[tuple[str, int, int]] = []
    position = 0
    while position < len(text):
        end = min(position + _LEGACY_MAX_CHUNK_CHARS, len(text))
        sub_chunks.append((text[position:end], start_page, end_page))
        if end == len(text):
            break
        position = end - _LEGACY_CHUNK_OVERLAP_CHARS
    return sub_chunks


if __name__ == "__main__":
    # Manual smoke test: python -m ingestion.chunking <path_to_pdf>
    import sys

    from utils.parser import parse_pdf

    if len(sys.argv) != 2:
        print("Usage: python -m ingestion.chunking <path_to_pdf>")
        sys.exit(1)

    parsed_doc = parse_pdf(sys.argv[1])
    doc_chunks = chunk_document(parsed_doc)
    print(f"Total chunks: {len(doc_chunks)}")
    for c in doc_chunks[:10]:
        preview = c.text[:80].replace("\n", " ")
        print(f"  [{c.chunk_id}] FY{c.fiscal_year} '{c.section_title}' p.{c.start_page}-{c.end_page}: {preview}...")
