"""Rebuild the selected developer-law passages from the official English PDF."""

import argparse
import json
import re
from pathlib import Path

from pypdf import PdfReader

CORPUS_DIR = Path(__file__).resolve().parents[1] / "src" / "dhaka_property_rag" / "data"
OFFICIAL_URL = (
    "https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/"
    "b/V2Ministry/o/office-legislativediv/2024/12/e9a5efff93b24a12bb294eb9486676b7.pdf"
)
SECTIONS = {
    5: "developer-registration", 6: "developer-prospectus", 8: "sale-terms",
    9: "transfer-handover", 14: "buyer-payment-default", 15: "developer-delay", 16: "mortgage-release",
    17: "buyer-withdrawal", 18: "handover-designs", 36: "real-estate-disputes",
}
HEADING = re.compile(r"(?m)^ *(\d{1,2})\. +[A-Za-z]")


def developer_passages(pdf):
    pages = PdfReader(pdf).pages
    parts = []
    offsets = []
    offset = 0
    for page_number in range(4, len(pages) + 1):
        page = pages[page_number - 1].extract_text()
        page = re.sub(r"^\s*\d+ *\n\s*", "", page)
        page = re.sub(r"(?m)^ *CH(?:A)?P(?:T)?ER [IVX]+ *\n[^\n]*\n", "", page)
        parts.append(page.rstrip() + "\n")
        offsets.append((offset, page_number))
        offset += len(parts[-1])

    document = "".join(parts)
    headings = list(HEADING.finditer(document))
    if [int(heading[1]) for heading in headings] != list(range(1, 40)):
        raise ValueError("Unexpected section sequence in the official PDF")
    for heading, next_heading in zip(headings, headings[1:]):
        number = int(heading[1])
        if number not in SECTIONS:
            continue
        page = max(page for start, page in offsets if start <= heading.start())
        raw = document[heading.start():next_heading.start()].rstrip()
        last_page = max(page for start, page in offsets if start <= heading.start() + len(raw) - 1)
        passage = " ".join(raw.split())
        if "\ufffd" in passage:
            raise ValueError(f"Broken characters in selected Section {number}")
        yield {
            "id": SECTIONS[number], "document": "real-estate-act-2010",
            "language": "en", "origin": "extracted from the official English PDF",
            "pdf_page": page, "pdf_end_page": last_page,
            "edition": "Real Estate Development and Management Act 2010 · official English edition",
            "url": f"{OFFICIAL_URL}#page={page}", "passage": passage,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Local copy of the linked official English edition")
    parser.add_argument("--output", type=Path, default=CORPUS_DIR / "statute-passages.jsonl")
    args = parser.parse_args()
    passages = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in developer_passages(args.pdf))
    args.output.write_text(passages, encoding="utf-8")
