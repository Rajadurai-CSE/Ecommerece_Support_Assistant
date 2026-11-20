"""Small evidence-retrieval boundary; generation and support actions live elsewhere.

The first implementation uses PostgreSQL's indexed English full-text search. The public
search_documents interface does not expose that implementation choice to the assistant,
so an embedding retriever can be evaluated later without changing its tool contract.
"""

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session

from ecommerce_api.knowledge.models import PolicyChunk, PolicyDocument

POLICY_DIRECTORY = Path(__file__).resolve().parents[4] / "data" / "policies"
POLICY_SOURCES = (
    ("shipping.md", "shipping"),
    ("refunds.md", "refunds"),
    ("returns.md", "returns"),
    ("sellers.md", "seller"),
    ("support.md", "general"),
    ("payments.md", "general"),
)
TOPICS = {"shipping", "refunds", "returns", "seller", "general"}
# PostgreSQL removes English stop words. These additional generic request terms should
# not make an unrelated passage match just because its title contains the word policy.
GENERIC_QUERY_TERMS = {
    "policy",
    "policies",
    "please",
    "tell",
    "explain",
    "information",
    "details",
    "question",
    "know",
    "understand",
    "product",
    "products",
    "store",
}


def split_sections(content: str) -> list[str]:
    """Keep authored Markdown sections intact and retain their document title for context."""
    lines = content.strip().splitlines()
    if not lines:
        return []
    title = lines[0] if lines[0].startswith("# ") else ""
    sections = re.split(r"(?m)(?=^## )", "\n".join(lines[1:] if title else lines))
    return [f"{title}\n\n{section.strip()}".strip() for section in sections if section.strip()]


def ingest_document(
    session: Session,
    *,
    document_key: str,
    title: str,
    topic: str,
    source_path: str,
    content: str,
    seller_id: UUID | None = None,
    effective_at: datetime | None = None,
) -> PolicyDocument:
    """Append a source version, preserving old chunks and citation IDs. Caller commits."""
    content = content.strip()
    if not content or topic not in TOPICS or not title.strip() or not document_key.strip():
        raise ValueError("A policy source needs a key, title, valid topic, and nonempty content")
    effective_at = effective_at or datetime.now(UTC)
    if effective_at.tzinfo is None:
        raise ValueError("Policy effective times must include a timezone")
    lock_key = int.from_bytes(
        hashlib.sha256(document_key.encode()).digest()[:8], "big", signed=True
    )
    session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key})
    current = session.scalar(
        select(PolicyDocument)
        .where(PolicyDocument.document_key == document_key, PolicyDocument.effective_to.is_(None))
        .with_for_update()
    )
    digest = hashlib.sha256(content.encode()).hexdigest()
    if current is not None:
        if current.seller_id != seller_id:
            raise ValueError("A document key cannot change seller scope")
        if (
            current.content_hash == digest
            and current.title == title
            and current.topic == topic
            and current.source_path == source_path
        ):
            return current
        if effective_at <= current.effective_from:
            raise ValueError("A new policy version must begin after its previous version")
        version = current.version + 1
        current.effective_to = effective_at
        session.flush()
    else:
        version = 1
    document_id = uuid5(NAMESPACE_URL, f"ecommerce-rag-ai:policy:{document_key}:{version}")
    document = PolicyDocument(
        id=document_id,
        document_key=document_key,
        title=title,
        topic=topic,
        seller_id=seller_id,
        source_path=source_path,
        version=version,
        content_hash=digest,
        effective_from=effective_at,
        effective_to=None,
        content=content,
    )
    session.add(document)
    session.flush()
    for index, passage in enumerate(split_sections(content)):
        session.add(
            PolicyChunk(
                id=uuid5(document_id, str(index)),
                document_id=document.id,
                chunk_index=index,
                content=passage,
            )
        )
    session.flush()
    return document


def seed_knowledge(session: Session) -> dict[str, int]:
    """Ingest local authored sources idempotently, never resetting source history."""
    for filename, topic in POLICY_SOURCES:
        content = (POLICY_DIRECTORY / filename).read_text(encoding="utf-8")
        first_line = content.splitlines()[0]
        title = first_line.removeprefix("# ").strip()
        ingest_document(
            session,
            document_key=f"global:{Path(filename).stem}",
            title=title,
            topic=topic,
            source_path=f"policies/{filename}",
            content=content,
        )
    return {
        "policy_documents": session.scalar(select(func.count()).select_from(PolicyDocument)) or 0,
        "policy_chunks": session.scalar(select(func.count()).select_from(PolicyChunk)) or 0,
    }


def search_documents(
    session: Session,
    query: str,
    *,
    topic: str | None = None,
    seller_id: UUID | None = None,
    limit: int = 3,
) -> list[dict]:
    """Return current applicable evidence; score is raw FTS rank, not model confidence."""
    terms = [
        word.lower()
        for word in re.findall(r"[A-Za-z0-9]+", query[:2000])
        if word.lower() not in GENERIC_QUERY_TERMS
    ]
    if not terms or (topic is not None and topic not in TOPICS):
        return []
    search_query = func.websearch_to_tsquery("english", " OR ".join(terms))
    rank = func.ts_rank_cd(PolicyChunk.search_vector, search_query).label("score")
    now = datetime.now(UTC)
    scope = PolicyDocument.seller_id.is_(None)
    if seller_id is not None:
        scope = or_(scope, PolicyDocument.seller_id == seller_id)
    statement = (
        select(PolicyDocument, PolicyChunk, rank)
        .join(PolicyChunk, PolicyChunk.document_id == PolicyDocument.id)
        .where(
            PolicyDocument.effective_from <= now,
            or_(PolicyDocument.effective_to.is_(None), PolicyDocument.effective_to > now),
            scope,
            PolicyChunk.search_vector.op("@@")(search_query),
        )
    )
    if topic is not None:
        statement = statement.where(PolicyDocument.topic == topic)
    rows = session.execute(
        statement.order_by(rank.desc(), PolicyDocument.document_key, PolicyChunk.chunk_index).limit(
            max(1, min(limit, 10))
        )
    )
    result = []
    for document, chunk, score in rows:
        section = next(
            (line[3:] for line in chunk.content.splitlines() if line.startswith("## ")),
            document.title,
        )
        result.append(
            {
                "document_id": str(document.id),
                "chunk_id": str(chunk.id),
                "title": document.title,
                "content": chunk.content,
                "reference": f"{document.source_path} — {section}",
                "score": float(score),
            }
        )
    return result
