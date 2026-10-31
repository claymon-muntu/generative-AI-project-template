"""Chunking and a BM25 keyword index, stored as JSON.

BM25 needs no embedding provider or database, so the template runs anywhere. To add
vector or hybrid search, keep the search() signature and swap the implementation.
"""

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how in is it of on or that the "
    "their them they this to was what when where which who why will with you your".split()
)
_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def chunk_text(text: str, *, source: str, max_chars: int = 1200) -> list[Chunk]:
    """Split on paragraphs, starting a new chunk at each Markdown heading."""
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        starts_section = paragraph.startswith("#")
        if current and (starts_section or len(current) + len(paragraph) > max_chars):
            pieces.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return [Chunk(f"{source}#{number}", piece) for number, piece in enumerate(pieces, start=1)]


class BM25Index:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self._k1 = k1
        self._b = b
        self._counts = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average_length = sum(self._lengths) / len(chunks) if chunks else 0.0
        self._document_frequency = Counter(t for counts in self._counts for t in counts)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        """Return up to k chunks that share at least one term with the query."""
        results = []
        for chunk, counts, length in zip(self.chunks, self._counts, self._lengths, strict=True):
            score = sum(self._term_score(term, counts, length) for term in set(tokenize(query)))
            if score > 0:
                results.append(SearchResult(chunk, score))
        return sorted(results, key=lambda result: result.score, reverse=True)[:k]

    def _term_score(self, term: str, counts: Counter[str], length: int) -> float:
        frequency = counts[term]
        if not frequency:
            return 0.0
        df = self._document_frequency[term]
        idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
        normalizer = self._k1 * (1 - self._b + self._b * length / self._average_length)
        return idf * frequency * (self._k1 + 1) / (frequency + normalizer)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(chunk) for chunk in self.chunks]
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        if not path.exists():
            raise FileNotFoundError(f"No index at {path}. Run `genai ingest` first.")
        return cls([Chunk(**item) for item in json.loads(path.read_text(encoding="utf-8"))])


def build_index(raw_dir: Path) -> BM25Index:
    """Chunk every text file under raw_dir. Add parsers here for PDFs and other formats."""
    chunks: list[Chunk] = []
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _TEXT_SUFFIXES:
            source = path.relative_to(raw_dir).as_posix()
            chunks.extend(chunk_text(path.read_text(encoding="utf-8"), source=source))
    return BM25Index(chunks)
