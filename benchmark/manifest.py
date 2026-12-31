"""
Corpus manifest pinning for reproducible FinSight benchmarks.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.models import Chunk


DEFAULT_MANIFEST_PATH = Path("benchmark/corpus_manifest.json")


class CompanyCorpusPin(BaseModel):
    """Pinned filing metadata and chunk counts for one company."""

    model_config = ConfigDict(frozen=True)

    company_ticker: str
    company_name: str
    filing_year: int
    filing_type: str
    chunk_count: int
    sections: list[str] = Field(default_factory=list)


class CorpusManifest(BaseModel):
    """Deterministic fingerprint of the indexed FinSight 10-K corpus."""

    model_config = ConfigDict(frozen=True)

    total_chunks: int
    corpus_sha256: str
    companies: dict[str, CompanyCorpusPin] = Field(default_factory=dict)


def build_corpus_manifest(chunks: list[Chunk]) -> CorpusManifest:
    """Compute a deterministic CorpusManifest from canonical Chunk objects."""
    ordered = sorted(chunks, key=lambda c: c.id)
    hasher = hashlib.sha256()

    grouped: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in ordered:
        hasher.update(chunk.id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(chunk.text.encode("utf-8"))
        hasher.update(b"\n")
        grouped[chunk.company_ticker].append(chunk)

    companies: dict[str, CompanyCorpusPin] = {}
    for ticker in sorted(grouped):
        items = grouped[ticker]
        sample = items[0]
        companies[ticker] = CompanyCorpusPin(
            company_ticker=ticker,
            company_name=sample.company_name,
            filing_year=sample.filing_year,
            filing_type=sample.filing_type,
            chunk_count=len(items),
            sections=sorted({item.section_id.value for item in items}),
        )

    return CorpusManifest(
        total_chunks=len(ordered),
        corpus_sha256=hasher.hexdigest(),
        companies=companies,
    )


def save_corpus_manifest(
    manifest: CorpusManifest,
    path: Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_corpus_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> CorpusManifest:
    if not path.exists():
        raise FileNotFoundError(f"Corpus manifest not found at '{path}'.")
    return CorpusManifest.model_validate_json(path.read_text(encoding="utf-8"))


def verify_corpus_manifest(
    chunks: list[Chunk],
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> CorpusManifest:
    """Verify that the active chunk corpus matches the pinned manifest."""
    expected = load_corpus_manifest(manifest_path)
    actual = build_corpus_manifest(chunks)
    if actual.corpus_sha256 != expected.corpus_sha256:
        raise ValueError(
            "Active corpus does not match pinned benchmark manifest "
            f"(expected sha256={expected.corpus_sha256[:12]}..., "
            f"actual={actual.corpus_sha256[:12]}..., "
            f"expected chunks={expected.total_chunks}, actual={actual.total_chunks})."
        )
    return actual
