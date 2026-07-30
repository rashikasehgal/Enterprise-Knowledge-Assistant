"""
ingestion/chunking.py

Structure-aware chunking for parsed PDFs.

Instead of splitting text into fixed-size windows (which can cut a
sentence or a table in half and loses the section a passage belongs to),
this module uses the headings detected by `utils.parser` to split each
document into chunks aligned with its actual section boundaries. Each
chunk carries its section title and page range, which becomes the basis
for citations later in the RAG Agent.

Very long sections are further split into sub-chunks (still tagged with
the same section title) so no single chunk exceeds the embedding model's
practical input size.
"""

from __future__ import annotations

from dataclasses import dataclass

from utils.logger import get_logger
from utils.parser import Heading, ParsedDocument

logger = get_logger(__name__)

# Soft cap on characters per chunk. bge-base-en-v1.5 has a 512-token
# context; ~1800 characters is a conservative proxy that leaves headroom
# without requiring a tokenizer at chunking time.
_MAX_CHUNK_CHARS = 1800
_CHUNK_OVERLAP_CHARS = 200


@dataclass
class DocumentChunk:
    """
    A single chunk of a parsed document, aligned to a section boundary.

    Attributes:
        chunk_id: Unique identifier within the document
            (e.g. "Microsoft_2023::003").
        text: The chunk's text content.
        section_title: Title of the section this chunk belongs to
            ("Untitled" if no heading precedes it, e.g. a cover page).
        source_document: File name of the originating PDF.
        start_page: First page (1-indexed) this chunk's text appears on.
        end_page: Last page (1-indexed) this chunk's text appears on.
    """

    chunk_id: str
    text: str
    section_title: str
    source_document: str
    start_page: int
    end_page: int


def chunk_document(parsed: ParsedDocument) -> list[DocumentChunk]:
    """
    Split a parsed document into structure-aware chunks.

    Args:
        parsed: The output of `utils.parser.parse_pdf`.

    Returns:
        A list of DocumentChunk objects in document order.
    """
    doc_name = parsed.source_path.name
    sections = _split_into_sections(parsed)

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for section_title, start_page, end_page, section_text in sections:
        if not section_text.strip():
            continue
        for sub_text, sub_start, sub_end in _split_long_section(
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

    logger.info(
        "Chunked %s into %d chunks across %d detected sections.",
        doc_name,
        len(chunks),
        len(sections),
    )
    return chunks


def _split_into_sections(
    parsed: ParsedDocument,
) -> list[tuple[str, int, int, str]]:
    """
    Group page text into (section_title, start_page, end_page, text)
    tuples based on detected heading page numbers.

    Text before the first heading (if any) is grouped under "Untitled"
    (e.g. cover page, table of contents).
    """
    if not parsed.headings:
        # No headings detected at all — treat the whole document as one
        # section. `_split_long_section` will still break it into
        # embedding-sized sub-chunks.
        full_text = "\n".join(parsed.page_texts[p] for p in sorted(parsed.page_texts))
        first_page = min(parsed.page_texts) if parsed.page_texts else 1
        last_page = max(parsed.page_texts) if parsed.page_texts else 1
        return [("Untitled", first_page, last_page, full_text)]

    # Sort headings by page number (document order); keep only top-level
    # boundaries for section grouping — sub-headings still appear inside
    # the section's text, which is fine since citations are page-based.
    ordered_headings = sorted(parsed.headings, key=lambda h: h.page_number)

    sections: list[tuple[str, int, int, str]] = []
    all_pages = sorted(parsed.page_texts)
    first_heading_page = ordered_headings[0].page_number

    # Leading, un-headed content (e.g. cover page) before the first heading.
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
        # end_page for the LAST heading's range should be inclusive of
        # the final page; for intermediate headings, the next heading's
        # page starts a new section, so we include up to (but not
        # excluding text on) that page since a heading can be mid-page.
        section_pages = [p for p in all_pages if start_page <= p <= end_page]
        if not section_pages:
            continue
        section_text = "\n".join(parsed.page_texts[p] for p in section_pages)
        sections.append((heading.text, section_pages[0], section_pages[-1], section_text))

    return sections


def _split_long_section(
    text: str, start_page: int, end_page: int
) -> list[tuple[str, int, int]]:
    """
    Split a section's text into sub-chunks no longer than
    `_MAX_CHUNK_CHARS`, with overlap for context continuity.

    Since we don't track exact character-to-page offsets within a
    section, every sub-chunk is conservatively tagged with the full
    section's page range — precise enough for citation purposes on
    typical section lengths.
    """
    if len(text) <= _MAX_CHUNK_CHARS:
        return [(text, start_page, end_page)]

    sub_chunks: list[tuple[str, int, int]] = []
    position = 0
    text_length = len(text)
    while position < text_length:
        end = min(position + _MAX_CHUNK_CHARS, text_length)
        sub_chunks.append((text[position:end], start_page, end_page))
        if end == text_length:
            break
        position = end - _CHUNK_OVERLAP_CHARS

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
        print(f"  [{c.chunk_id}] '{c.section_title}' p.{c.start_page}-{c.end_page}: {preview}...")
