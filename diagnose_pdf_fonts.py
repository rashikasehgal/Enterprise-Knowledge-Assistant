

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF


def inspect_pdf(pdf_path: Path, top_n_candidates: int = 30) -> None:
    """Print font-size histogram, TOC contents, and top bold-span candidates.

    Args:
        pdf_path: Path to the PDF to inspect.
        top_n_candidates: How many of the largest bold spans to print.
    """
    doc = fitz.open(pdf_path)

    print(f"=== {pdf_path.name} ===")
    print(f"Pages: {doc.page_count}")

    toc = doc.get_toc()
    print(f"\n--- Embedded TOC (doc.get_toc()) ---")
    if toc:
        for level, title, page in toc[:20]:
            print(f"  level={level} page={page} title={title!r}")
        if len(toc) > 20:
            print(f"  ... and {len(toc) - 20} more entries")
    else:
        print("  (empty — no embedded bookmarks)")

    size_counter: Counter[float] = Counter()
    bold_size_counter: Counter[float] = Counter()
    spans: list[tuple[float, bool, int, str]] = []  # (size, bold, page, text)

    for page_num, page in enumerate(doc, start=1):
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = round(span["size"], 1)
                    is_bold = bool(span["flags"] & 2**4) or "bold" in span["font"].lower()
                    text = span["text"].strip()
                    if not text:
                        continue
                    size_counter[size] += 1
                    if is_bold:
                        bold_size_counter[size] += 1
                    spans.append((size, is_bold, page_num, text))

    print(f"\n--- Font size histogram (all spans) ---")
    for size, count in sorted(size_counter.items(), key=lambda x: -x[1])[:15]:
        bold_count = bold_size_counter.get(size, 0)
        print(f"  size={size:>5} | count={count:>6} | bold_count={bold_count:>6}")

    most_common_size = size_counter.most_common(1)[0][0]
    print(f"\nEstimated body font size (most common overall): {most_common_size}")
    print(f"  Current heuristic threshold would be: max({most_common_size + 1.5}, 13.0) + bold")

    # Largest bold spans doc-wide, deduped by (size, text) and skipping long
    # spans (matches parser.py's >120-char skip to avoid bold paragraph text)
    bold_spans = [s for s in spans if s[1] and len(s[3]) <= 120]
    bold_spans.sort(key=lambda s: -s[0])
    seen: set[tuple[float, str]] = set()
    print(f"\n--- Top {top_n_candidates} largest bold spans (<=120 chars) ---")
    printed = 0
    for size, is_bold, page_num, text in bold_spans:
        key = (size, text)
        if key in seen:
            continue
        seen.add(key)
        print(f"  size={size:>5} | page={page_num:>3} | {text!r}")
        printed += 1
        if printed >= top_n_candidates:
            break

    if printed == 0:
        print("  (no bold spans <=120 chars found at all — headings may not be bold)")

    doc.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python diagnose_pdf_fonts.py <path_to_pdf>")
        sys.exit(1)

    inspect_pdf(Path(sys.argv[1]))
