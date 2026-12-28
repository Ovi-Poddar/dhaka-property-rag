"""Load the versioned corpus bundled with the package."""

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
PASSAGE_FILES = (
    "statute-passages.jsonl",
    "registration-passages.jsonl",
    "gazette-passages.jsonl",
    "property-passages.jsonl",
)


@dataclass(frozen=True)
class Chunk:
    file: str
    heading: str
    text: str
    url: str
    locator: str
    kind: str
    edition: str
    bangla: str
    passage: str
    passage_language: str
    document: str
    pdf_page: int | None

    def citation(self):
        return {
            "file": self.file, "section": self.heading, "locator": self.locator,
            "kind": self.kind, "edition": self.edition, "url": self.url,
            "document": self.document, "pdf_page": self.pdf_page,
        }


def read_jsonl(path):
    with path.open(encoding="utf-8") as records:
        return [json.loads(line) for line in records if line.strip()]


def load_corpus():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    catalog = {item["id"]: item for item in read_jsonl(DATA_DIR / "sources.jsonl")}
    chunks = []
    for filename in PASSAGE_FILES:
        for evidence in read_jsonl(DATA_DIR / filename):
            item = catalog[evidence["id"]]
            chunks.append(Chunk(
                file=item["id"], heading=item["title"], text=item["en"],
                url=evidence.get("url", item["url"]),
                locator=evidence.get("locator", item["locator"]),
                kind=item["kind"], edition=evidence.get("edition", item["edition"]),
                bangla=item["bn"], passage=evidence["passage"],
                passage_language=evidence["language"], document=evidence["document"],
                pdf_page=evidence.get("pdf_page"),
            ))
    ids = {chunk.file for chunk in chunks}
    if not chunks or len(ids) != len(chunks):
        raise ValueError("The corpus must contain uniquely identified source passages.")
    if any(step["source"] not in ids for step in manifest["rental_checklist"]):
        raise ValueError("A rental checklist item refers to an unavailable source passage.")
    return manifest, chunks
