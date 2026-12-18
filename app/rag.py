
import asyncio
import uuid
from typing import Any

from sentence_transformers import SentenceTransformer

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import KnowledgeDocument


_embedding_model = None
_qdrant_client = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            settings.embedding_model
        )

    return _embedding_model


def get_qdrant_client() -> AsyncQdrantClient:
    global _qdrant_client

    if _qdrant_client is None:
        _qdrant_client = AsyncQdrantClient(
            url=settings.qdrant_url
        )

    return _qdrant_client


async def encode_texts(texts: list[str]) -> list[list[float]]:
    """
    Создаёт нормализованные эмбеддинги.
    Вычисление переносится в отдельный поток, чтобы не блокировать event loop.
    """
    if not texts:
        return []

    model = get_embedding_model()

    embeddings = await asyncio.to_thread(
        model.encode,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embeddings.tolist()


def split_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    Разбивает текст на фрагменты с перекрытием.

    chunk_size и overlap измеряются в символах.
    """
    chunk_size = chunk_size or settings.rag_chunk_size
    overlap = (
        settings.rag_chunk_overlap
        if overlap is None
        else overlap
    )

    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть больше нуля")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap должен быть >= 0 и меньше chunk_size"
        )

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


async def ensure_collection() -> None:
    """
    Создаёт коллекцию знаний, если её ещё нет.
    Проверяет размерность векторов существующей коллекции.
    """
    client = get_qdrant_client()
    model = get_embedding_model()

    vector_size = model.get_sentence_embedding_dimension()

    collections = await client.get_collections()

    collection_exists = any(
        item.name == settings.qdrant_collection
        for item in collections.collections
    )

    if not collection_exists:
        await client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )
        return

    info = await client.get_collection(
        settings.qdrant_collection
    )

    existing_size = info.config.params.vectors.size

    if existing_size != vector_size:
        raise RuntimeError(
            "Размерность Qdrant не совпадает с моделью эмбеддингов: "
            f"{existing_size} != {vector_size}. "
            "Нужно пересоздать коллекцию."
        )


async def rebuild_knowledge_index(
    db: AsyncSession,
) -> dict[str, int]:
    """
    Полностью перестраивает индекс знаний на основании PostgreSQL.

    Повторный запуск не создаёт дубликатов.
    Устаревшие версии в индекс не попадают.

    Пересоздаётся только коллекция knowledge.
    Коллекция пользовательской памяти не затрагивается.
    """
    client = get_qdrant_client()

    model = get_embedding_model()
    vector_size = model.get_sentence_embedding_dimension()

    collections = await client.get_collections()

    collection_exists = any(
        item.name == settings.qdrant_collection
        for item in collections.collections
    )

    if collection_exists:
        await client.delete_collection(
            collection_name=settings.qdrant_collection
        )

    await client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
        ),
    )

    result = await db.execute(
        select(KnowledgeDocument).order_by(
            KnowledgeDocument.document_id,
            KnowledgeDocument.version,
        )
    )

    documents = result.scalars().all()

    grouped: dict[str, list[KnowledgeDocument]] = {}

    for document in documents:
        grouped.setdefault(
            document.document_id, []
        ).append(document)

    points = []
    indexed_documents = 0
    indexed_chunks = 0

    for document_id, versions in grouped.items():

        current_versions = [
            doc for doc in versions
            if doc.status == "current"
        ]

        if not current_versions:
            continue

        document = max(
            current_versions,
            key=lambda doc: doc.version,
        )

        chunks = split_text(document.text)

        if not chunks:
            continue

        vectors = await encode_texts(chunks)

        for chunk_index, (chunk, vector) in enumerate(
            zip(chunks, vectors)
        ):
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    (
                        f"nimbus-knowledge:"
                        f"{document.document_id}:"
                        f"{document.version}:"
                        f"{chunk_index}"
                    ),
                )
            )

            payload = {
                "document_id": document.document_id,
                "version": document.version,
                "chunk_id": chunk_index,
                "title": document.title,
                "text": chunk,
                "scope": document.scope,
                "tenant_id": document.tenant_id,
                "status": document.status,
                "source_kind": document.source_kind,
            }

            points.append(
                qmodels.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        indexed_documents += 1
        indexed_chunks += len(chunks)

    batch_size = 100

    for start in range(0, len(points), batch_size):
        await client.upsert(
            collection_name=settings.qdrant_collection,
            points=points[start:start + batch_size],
            wait=True,
        )

    return {
        "documents": indexed_documents,
        "chunks": indexed_chunks,
    }


def build_access_filter(
    tenant_id: str,
    role: str,
) -> qmodels.Filter:
    """
    Фильтрация выполняется непосредственно в Qdrant.

    Доступ:
    - public: всем;
    - tenant: только пользователям своей организации;
    - operator: только операторам своей организации.
    """
    should_conditions = [
        qmodels.FieldCondition(
            key="scope",
            match=qmodels.MatchValue(value="public"),
        ),
        qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="scope",
                    match=qmodels.MatchValue(value="tenant"),
                ),
                qmodels.FieldCondition(
                    key="tenant_id",
                    match=qmodels.MatchValue(value=tenant_id),
                ),
            ]
        ),
    ]

    if role == "operator":
        should_conditions.append(
            qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="scope",
                        match=qmodels.MatchValue(value="operator"),
                    ),
                    qmodels.FieldCondition(
                        key="tenant_id",
                        match=qmodels.MatchValue(value=tenant_id),
                    ),
                ]
            )
        )

    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(
                key="status",
                match=qmodels.MatchValue(value="current"),
            )
        ],
        should=should_conditions,
    )


def document_is_accessible(
    document: KnowledgeDocument,
    tenant_id: str,
    role: str,
) -> bool:
    """
    Повторная проверка прав по данным PostgreSQL.
    """
    if document.status != "current":
        return False

    if document.scope == "public":
        return True

    if document.scope == "tenant":
        return document.tenant_id == tenant_id

    if document.scope == "operator":
        return (
            role == "operator"
            and document.tenant_id == tenant_id
        )

    return False


async def search_knowledge(
    db: AsyncSession,
    query: str,
    user: Any,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Семантический поиск по доступным и актуальным документам.

    user должен содержать:
        user.user_id
        user.tenant_id
        user.role

    Возвращает список фрагментов с оценками и метаданными.
    """
    query = query.strip()

    if not query:
        return []

    await ensure_collection()

    client = get_qdrant_client()

    query_vector = (await encode_texts([query]))[0]

    limit = top_k or settings.rag_top_k

    access_filter = build_access_filter(
        tenant_id=user.tenant_id,
        role=user.role,
    )

    response = await client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        query_filter=access_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    points = response.points

    if not points:
        return []

    document_ids = list({
        point.payload["document_id"]
        for point in points
        if point.payload
    })

    db_result = await db.execute(
        select(KnowledgeDocument).where(
            KnowledgeDocument.document_id.in_(document_ids),
            KnowledgeDocument.status == "current",
        )
    )

    db_documents = db_result.scalars().all()

    current_documents = {}

    for document in db_documents:
        existing = current_documents.get(document.document_id)

        if (
            existing is None
            or document.version > existing.version
        ):
            current_documents[document.document_id] = document

    results = []

    for point in points:
        payload = point.payload or {}

        document_id = payload.get("document_id")
        document = current_documents.get(document_id)

        if document is None:
            continue

        if payload.get("version") != document.version:
            continue

        if not document_is_accessible(
            document,
            tenant_id=user.tenant_id,
            role=user.role,
        ):
            continue

        score = float(point.score)

        if score < settings.rag_score_threshold:
            continue

        results.append({
            "document_id": document.document_id,
            "version": document.version,
            "chunk_id": payload.get("chunk_id"),
            "title": document.title,
            "text": payload.get("text", ""),
            "scope": document.scope,
            "tenant_id": document.tenant_id,
            "source_kind": document.source_kind,
            "score": score,
        })

    return results
