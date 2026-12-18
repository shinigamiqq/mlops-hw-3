"""Durable, owner-scoped user memory with PostgreSQL as source of truth.

Qdrant is only a semantic-search index. Every hit is revalidated against the
current PostgreSQL row (owner, key, version and deleted flag), so stale vectors
cannot resurrect edited or deleted facts.
"""
from __future__ import annotations

import uuid
import re
from typing import Any

from qdrant_client.http import models as qm
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import Memory
from app.rag import encode_texts, get_qdrant_client, get_embedding_model

_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(password|passwd|пароль|api[_ -]?key|secret|секрет|bearer|access token|refresh token)\b\s*[:=]"),
    re.compile(r"\bsk-[A-Za-z0-9]{12,}\b"),
)


def validate_memory_value(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("memory value must not be empty")
    if any(pattern.search(cleaned) for pattern in _SECRET_PATTERNS):
        raise ValueError("credentials and secrets must not be stored in user memory")
    return cleaned


async def ensure_memory_collection() -> None:
    client = get_qdrant_client()
    names = (await client.get_collections()).collections
    if not any(x.name == settings.qdrant_memory_collection for x in names):
        await client.create_collection(
            collection_name=settings.qdrant_memory_collection,
            vectors_config=qm.VectorParams(
                size=get_embedding_model().get_sentence_embedding_dimension(),
                distance=qm.Distance.COSINE,
            ),
        )


async def _index_memory(row: Memory) -> None:
    try:
        await ensure_memory_collection()
        vector = (await encode_texts([f"{row.memory_key}: {row.value}"]))[0]
        client = get_qdrant_client()
        await client.delete(
            collection_name=settings.qdrant_memory_collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[
                    qm.FieldCondition(key="user_id", match=qm.MatchValue(value=row.user_id)),
                    qm.FieldCondition(key="memory_key", match=qm.MatchValue(value=row.memory_key)),
                ])
            ),
        )
        await client.upsert(
            collection_name=settings.qdrant_memory_collection,
            points=[qm.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{row.user_id}:{row.memory_key}:{row.version}")),
                vector=vector,
                payload={"user_id": row.user_id, "memory_key": row.memory_key,
                         "memory_id": row.memory_id, "version": row.version},
            )],
            wait=True,
        )
    except Exception:
        # PostgreSQL remains authoritative; semantic indexing can be rebuilt.
        return


async def save_memory(db: AsyncSession, user_id: str, memory_key: str, value: str) -> Memory:
    key = memory_key.strip()
    value = validate_memory_value(value)
    if not key:
        raise ValueError("memory_key must not be empty")
    result = await db.execute(select(Memory).where(Memory.user_id == user_id, Memory.memory_key == key))
    row = result.scalar_one_or_none()
    if row is None:
        row = Memory(user_id=user_id, memory_key=key, value=value, version=1, deleted=False)
        db.add(row)
    else:
        row.value = value
        row.version += 1
        row.deleted = False
    await db.commit()
    await db.refresh(row)
    await _index_memory(row)
    return row


async def update_memory(db: AsyncSession, user_id: str, memory_key: str, value: str) -> Memory | None:
    result = await db.execute(select(Memory).where(Memory.user_id == user_id, Memory.memory_key == memory_key, Memory.deleted.is_(False)))
    row = result.scalar_one_or_none()
    if row is None:
        return None
    row.value = validate_memory_value(value)
    row.version += 1
    await db.commit()
    await db.refresh(row)
    await _index_memory(row)
    return row


async def delete_memory(db: AsyncSession, user_id: str, memory_key: str) -> bool:
    result = await db.execute(select(Memory).where(Memory.user_id == user_id, Memory.memory_key == memory_key, Memory.deleted.is_(False)))
    row = result.scalar_one_or_none()
    if row is None:
        return False
    row.deleted = True
    row.version += 1
    await db.commit()
    # Best-effort physical cleanup. PostgreSQL check prevents stale retrieval.
    try:
        client = get_qdrant_client()
        await client.delete(collection_name=settings.qdrant_memory_collection,
            points_selector=qm.FilterSelector(filter=qm.Filter(must=[
                qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)),
                qm.FieldCondition(key="memory_key", match=qm.MatchValue(value=memory_key)),
            ])), wait=True)
    except Exception:
        pass
    return True


async def list_memories(db: AsyncSession, user_id: str) -> list[Memory]:
    result = await db.execute(select(Memory).where(Memory.user_id == user_id, Memory.deleted.is_(False)).order_by(Memory.updated_at.desc()))
    return list(result.scalars().all())


async def search_memories(db: AsyncSession, user_id: str, query: str, limit: int = 8) -> list[Memory]:
    if not query.strip():
        return []
    # Avoid loading the embedding model for users with no saved memories.
    existing_rows = await list_memories(db, user_id)
    if not existing_rows:
        return []
    try:
        await ensure_memory_collection()
        vector = (await encode_texts([query]))[0]
        client = get_qdrant_client()
        hits = await client.search(collection_name=settings.qdrant_memory_collection,
            query_vector=vector, query_filter=qm.Filter(must=[
                qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id))
            ]), limit=limit, with_payload=True)
        keys = [h.payload.get("memory_key") for h in hits if h.payload]
        if keys:
            result = await db.execute(select(Memory).where(Memory.user_id == user_id, Memory.memory_key.in_(keys), Memory.deleted.is_(False)))
            rows = {r.memory_key: r for r in result.scalars().all()}
            # Keep Qdrant relevance order, but use only current DB values.
            current_hits = [
                rows[k] for h in hits
                if h.payload
                for k in [h.payload.get("memory_key")]
                if k in rows and h.payload.get("version") == rows[k].version
                and h.payload.get("memory_id") == rows[k].memory_id
            ]
            if current_hits:
                return current_hits
    except Exception:
        pass
    # Safe fallback when Qdrant is unavailable; bounded and owner-scoped.
    rows = await list_memories(db, user_id)
    return rows[:limit]


async def rebuild_memory_index(db: AsyncSession) -> int:
    await ensure_memory_collection()
    client = get_qdrant_client()
    await client.delete_collection(settings.qdrant_memory_collection)
    await ensure_memory_collection()
    result = await db.execute(select(Memory).where(Memory.deleted.is_(False)))
    rows = list(result.scalars().all())
    for row in rows:
        await _index_memory(row)
    return len(rows)
