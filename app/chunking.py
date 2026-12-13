"""Split the help-centre markdown documents into small passages ("chunks").

Each chunk is one section of a document (the text under a ## or ### heading).
The document title and the heading path are put at the start of the chunk text,
so a chunk like "- Costs 25 NIS." still says it is about
"Shipping Policy > Delivery inside Israel > Standard delivery".
"""

from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "documents"


@dataclass
class Chunk:
    document: str  # file name, e.g. "en_02_shipping_policy.md"
    heading: str   # heading path, e.g. "Shipping Policy > Delivery inside Israel > Standard delivery"
    text: str      # heading path + section body; this is what we embed and return as "passage"


def _is_disclaimer(line: str) -> bool:
    """Every document has the same italic note saying the company is fictional. It adds no facts."""
    stripped = line.strip()
    return stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**")


def chunk_document(path: Path) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()

    title = ""
    headings: dict[int, str] = {}  # heading level (2, 3) -> current heading text
    body: list[str] = []
    chunks: list[Chunk] = []

    def flush() -> None:
        """Save the lines collected so far as one chunk (if they contain any text)."""
        content = "\n".join(body).strip()
        body.clear()
        if not content:
            return
        path_parts = [title] + [headings[level] for level in sorted(headings)]
        heading_path = " > ".join(part for part in path_parts if part)
        chunks.append(Chunk(document=path.name, heading=heading_path, text=f"{heading_path}\n{content}"))

    for line in lines:
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line.lstrip("#").strip()
            flush()  # a new heading ends the previous section
            if level == 1:
                title = text
                headings.clear()
            else:
                # a new heading replaces headings at its own level and deeper
                headings = {lvl: h for lvl, h in headings.items() if lvl < level}
                headings[level] = text
        elif not _is_disclaimer(line):
            body.append(line)

    flush()  # the last section
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_document(path))
    return chunks


if __name__ == "__main__":
    # Quick check: python -m app.chunking
    all_chunks = load_chunks()
    print(f"{len(all_chunks)} chunks from {len({c.document for c in all_chunks})} documents\n")
    for chunk in all_chunks:
        print(f"--- {chunk.document} ({len(chunk.text.split())} words)")
        print(chunk.text)
        print()
