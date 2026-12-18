import asyncio
import hashlib
import json
import time
import uuid

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
)
from fastapi.responses import StreamingResponse
import httpx

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db, init_db, close_db
from app.auth import get_current_user
from app.config import settings
from app.models import (
    Identity,
    Conversation,
    Message,
    Proposal,
)
from app.models import Memory
from app.memory import save_memory, update_memory, delete_memory, list_memories
from app.schemas import (
    ChatRequest,
    TicketProposalRequest,
    TicketConfirmRequest,
    MemoryCreate,
    MemoryUpdate,
)
from app.agent import stream_agent
from app.llm import check_deepseek_connection
from app.tracing import record_event, init_tracing, shutdown_tracing
from app.tools import execute_tool


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield
    shutdown_tracing()
    await close_db()


# In-process admission control and per-session serialization. PostgreSQL remains
# the durable source of truth; deployments with multiple workers should move
# these locks to a DB advisory-lock implementation.
_request_semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
_session_locks: dict[str, asyncio.Lock] = {}

app = FastAPI(
    title="NimbusDesk LLM Support Agent",
    description="LLM support agent with RAG and tools",
    version="1.0.0",
    lifespan=lifespan,
)


def make_sse_event(event_type: str, payload: dict) -> str:
    return (
        f"event: {event_type}\n"
        f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
    )


def calculate_proposal_revision(
    *,
    subject: str,
    description: str,
    service_id: str,
    priority: str,
) -> str:
    canonical = json.dumps(
        {
            "subject": subject,
            "description": description,
            "service_id": service_id,
            "priority": priority,
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@app.get("/")
async def root():
    return {
        "name": "NimbusDesk Agent",
        "version": settings.app_version,
        "docs": "/docs",
    }


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    database_status = "ok"

    try:
        await db.execute(select(Identity).limit(1))
    except Exception:
        database_status = "unavailable"

    llm_status = "configured" if await check_deepseek_connection() else "not_configured"
    qdrant_status = "unavailable"
    nimbus_status = "unavailable"
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            q = await client.get(settings.qdrant_url.rstrip("/") + "/readyz")
            qdrant_status = "ok" if q.status_code < 400 else "unavailable"
        except httpx.HTTPError:
            qdrant_status = "unavailable"
        try:
            n = await client.get(settings.nimbus_api_url.rstrip("/") + "/health")
            nimbus_status = "ok" if n.status_code < 400 else "unavailable"
        except httpx.HTTPError:
            nimbus_status = "unavailable"

    dependencies_ok = database_status == "ok" and qdrant_status == "ok" and nimbus_status == "ok"
    agent_status = "ready" if dependencies_ok and llm_status == "configured" else "degraded"
    overall_status = "ok" if dependencies_ok and llm_status == "configured" else "degraded"

    return {
        "status": overall_status,
        "database": database_status,
        "qdrant": qdrant_status,
        "nimbus_service": nimbus_status,
        "llm": llm_status,
        "agent": agent_status,
        "version": settings.app_version,
    }


@app.get("/me")
async def me(user: Identity = Depends(get_current_user)):
    return {
        "user_id": user.user_id,
        "tenant_id": user.tenant_id,
        "role": user.role,
    }


@app.post("/chat")
async def chat(
    body: ChatRequest,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Потоковый чат через Server-Sent Events.

    События:
    - start
    - status
    - token
    - done
    - error
    """
    result = await db.execute(
        select(Conversation).where(
            Conversation.session_id == body.session_id
        )
    )

    conversation = result.scalar_one_or_none()

    if conversation is None:
        conversation = Conversation(
            session_id=body.session_id,
            user_id=user.user_id,
            tenant_id=user.tenant_id,
        )
        db.add(conversation)

    elif (
        conversation.user_id != user.user_id
        or conversation.tenant_id != user.tenant_id
    ):
        raise HTTPException(404, "Conversation not found")

    request_id = str(uuid.uuid4())
    session_lock = _session_locks.setdefault(body.session_id, asyncio.Lock())
    if session_lock.locked():
        raise HTTPException(409, "Another request is already processing this conversation")
    await session_lock.acquire()

    db.add(
        Message(
            session_id=body.session_id,
            user_id=user.user_id,
            role="user",
            content=body.message,
        )
    )

    try:
        await db.commit()
    except Exception:
        if session_lock.locked():
            session_lock.release()
        _session_locks.pop(body.session_id, None)
        raise

    async def event_generator():
        completed = False
        started_at = time.perf_counter()

        try:
            yield make_sse_event(
                "start",
                {
                    "request_id": request_id,
                    "session_id": body.session_id,
                    "status": "processing",
                },
            )
            async with asyncio.timeout(settings.max_request_seconds):
                async with _request_semaphore:
                    async for event in stream_agent(
                        db=db,
                        user=user,
                        session_id=body.session_id,
                        request_id=request_id,
                    ):
                        event_type = event.get("type", "status")
    
                        if event_type == "done":
                            completed = True
                            answer = event.get("answer", "")
    
                            # Сохраняем итоговый ответ ассистента.
                            db.add(
                                Message(
                                    session_id=body.session_id,
                                    user_id=user.user_id,
                                    role="assistant",
                                    content=answer,
                                )
                            )
    
                            await record_event(
                                db,
                                user_id=user.user_id,
                                session_id=body.session_id,
                                request_id=request_id,
                                event="request_completed",
                                details={
                                    "answer_length": len(answer),
                                    "sources": event.get("sources", []),
                                },
                                duration_ms=(
                                    time.perf_counter() - started_at
                                ) * 1000,
                            )
    
                            await db.commit()
    
                        elif event_type == "error":
                            await record_event(
                                db,
                                user_id=user.user_id,
                                session_id=body.session_id,
                                request_id=request_id,
                                event="request_failed",
                                details={
                                    "error_type": event.get("error_type"),
                                },
                            )
                            await db.commit()
    
                        yield make_sse_event(event_type, event)
        except asyncio.TimeoutError:
            await db.rollback()

            await record_event(
                db,
                user_id=user.user_id,
                session_id=body.session_id,
                request_id=request_id,
                event="request_timeout",
                details={
                    "timeout_seconds": settings.max_request_seconds,
                },
            )
            await db.commit()

            yield make_sse_event(
                "error",
                {
                    "request_id": request_id,
                    "error": "Превышено время обработки запроса.",
                    "error_type": "RequestTimeout",
                },
            )

        except asyncio.CancelledError:
            await db.rollback()

            await record_event(
                db,
                user_id=user.user_id,
                session_id=body.session_id,
                request_id=request_id,
                event="request_cancelled",
            )
            await db.commit()
            raise

        except Exception as exc:
            await db.rollback()

            await record_event(
                db,
                user_id=user.user_id,
                session_id=body.session_id,
                request_id=request_id,
                event="request_failed",
                details={
                    "error_type": type(exc).__name__,
                    "error_type": type(exc).__name__,
                },
            )
            await db.commit()

            yield make_sse_event(
                "error",
                {
                    "request_id": request_id,
                    "error": "Внутренняя ошибка при обработке запроса.",
                    "error_type": type(exc).__name__,
                },
            )

        finally:
            if not completed:
                # Незавершённый ответ не записывается в историю как assistant.
                pass
            if session_lock.locked():
                session_lock.release()
            if not session_lock.locked():
                _session_locks.pop(body.session_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/conversations/{session_id}")
async def get_conversation(
    session_id: str,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Conversation).where(
            Conversation.session_id == session_id,
            Conversation.user_id == user.user_id,
            Conversation.tenant_id == user.tenant_id,
        )
    )

    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(404, "Conversation not found")

    result = await db.execute(
        select(Message)
        .where(
            Message.session_id == session_id,
            Message.user_id == user.user_id,
        )
        .order_by(Message.created_at)
    )

    messages = result.scalars().all()

    return {
        "session_id": session_id,
        "messages": [
            {
                "role": item.role,
                "content": item.content,
                "created_at": item.created_at,
            }
            for item in messages
        ],
    }


@app.get("/memories")
async def get_memories(
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = await list_memories(db, user.user_id)
    return {"items": [
        {"memory_id": r.memory_id, "memory_key": r.memory_key,
         "value": r.value, "version": r.version, "updated_at": r.updated_at}
        for r in rows
    ]}


@app.post("/memories")
async def create_memory(
    body: MemoryCreate,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        row = await save_memory(db, user.user_id, body.memory_key, body.value)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {"memory_id": row.memory_id, "memory_key": row.memory_key,
            "value": row.value, "version": row.version, "status": "saved"}


@app.put("/memories/{memory_key}")
async def put_memory(
    memory_key: str,
    body: MemoryUpdate,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        row = await update_memory(db, user.user_id, memory_key, body.value)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if row is None:
        raise HTTPException(404, "Memory not found")
    return {"memory_id": row.memory_id, "memory_key": row.memory_key,
            "value": row.value, "version": row.version, "status": "updated"}


@app.delete("/memories/{memory_key}")
async def remove_memory(
    memory_key: str,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    removed = await delete_memory(db, user.user_id, memory_key)
    if not removed:
        raise HTTPException(404, "Memory not found")
    return {"memory_key": memory_key, "status": "deleted"}


@app.get("/tickets/proposals")
async def list_ticket_proposals(
    session_id: str,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Proposal).where(
        Proposal.session_id == session_id, Proposal.user_id == user.user_id
    ).order_by(Proposal.created_at.desc()))
    return {"items": [
        {"proposal_id": p.proposal_id, "revision": p.revision,
         "subject": p.subject, "description": p.description,
         "service_id": p.service_id, "priority": p.priority,
         "confirmed": p.confirmed, "ticket_id": p.ticket_id}
        for p in result.scalars().all()
    ]}


@app.post("/tickets/proposals/{proposal_id}/create")
async def create_ticket_from_confirmed_proposal(
    proposal_id: str,
    body: TicketConfirmRequest,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Proposal).where(
        Proposal.proposal_id == proposal_id, Proposal.user_id == user.user_id
    ).with_for_update())
    proposal = result.scalar_one_or_none()
    if proposal is None:
        raise HTTPException(404, "Proposal not found")
    if proposal.ticket_id:
        return {"ticket_id": proposal.ticket_id, "status": "already_created", "replayed": True}
    if not proposal.confirmed:
        raise HTTPException(409, "Explicit confirmation is required")
    if proposal.revision != body.revision:
        raise HTTPException(409, "Proposal revision changed; confirm the latest version")
    stable_key = hashlib.sha256(
        f"nimbus-ticket:{user.user_id}:{proposal_id}".encode("utf-8")
    ).hexdigest()
    result = await execute_tool(
        "create_ticket",
        {"proposal_id": proposal_id, "idempotency_key": stable_key},
        db=db, user=user,
    )
    if not result.get("ok"):
        code = result.get("error", {}).get("code", "TICKET_CREATION_FAILED")
        raise HTTPException(409, {"code": code, "message": result.get("error", {}).get("message", "Ticket creation failed")})
    return result


@app.post("/tickets/proposals")
async def create_ticket_proposal(
    body: TicketProposalRequest,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Создаёт предложение тикета.
    Сам тикет здесь НЕ создаётся.
    """
    result = await db.execute(
        select(Conversation).where(
            Conversation.session_id == body.session_id,
            Conversation.user_id == user.user_id,
            Conversation.tenant_id == user.tenant_id,
        )
    )

    conversation = result.scalar_one_or_none()

    if conversation is None:
        raise HTTPException(404, "Conversation not found")

    revision = calculate_proposal_revision(
        subject=body.subject,
        description=body.description,
        service_id=body.service_id,
        priority=body.priority,
    )

    proposal = Proposal(
        user_id=user.user_id,
        session_id=body.session_id,
        subject=body.subject,
        description=body.description,
        service_id=body.service_id,
        priority=body.priority,
        revision=revision,
        confirmed=False,
    )

    db.add(proposal)
    await db.commit()
    await db.refresh(proposal)

    return {
        "proposal_id": proposal.proposal_id,
        "revision": proposal.revision,
        "subject": proposal.subject,
        "description": proposal.description,
        "service_id": proposal.service_id,
        "priority": proposal.priority,
        "confirmed": proposal.confirmed,
        "message": (
            "Предложение создано. Проверьте его и отдельно подтвердите "
            "создание тикета."
        ),
    }


@app.put("/tickets/proposals/{proposal_id}")
async def update_ticket_proposal(
    proposal_id: str,
    body: TicketProposalRequest,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Редактирует предложение.
    После редактирования старое подтверждение аннулируется.
    """
    result = await db.execute(
        select(Proposal).where(
            Proposal.proposal_id == proposal_id,
            Proposal.user_id == user.user_id,
        ).with_for_update()
    )

    proposal = result.scalar_one_or_none()

    if proposal is None:
        raise HTTPException(404, "Proposal not found")

    if proposal.ticket_id:
        raise HTTPException(
            409,
            "Proposal already has a created ticket",
        )

    if proposal.session_id != body.session_id:
        raise HTTPException(400, "Session does not match proposal")

    result = await db.execute(
        select(Conversation).where(
            Conversation.session_id == body.session_id,
            Conversation.user_id == user.user_id,
            Conversation.tenant_id == user.tenant_id,
        )
    )

    if result.scalar_one_or_none() is None:
        raise HTTPException(404, "Conversation not found")

    revision = calculate_proposal_revision(
        subject=body.subject,
        description=body.description,
        service_id=body.service_id,
        priority=body.priority,
    )

    proposal.subject = body.subject
    proposal.description = body.description
    proposal.service_id = body.service_id
    proposal.priority = body.priority
    proposal.revision = revision
    proposal.confirmed = False

    await db.commit()

    return {
        "proposal_id": proposal.proposal_id,
        "revision": proposal.revision,
        "confirmed": False,
        "message": (
            "Предложение изменено. Для создания тикета "
            "необходимо подтвердить новую версию."
        ),
    }


@app.post("/tickets/proposals/{proposal_id}/confirm")
async def confirm_ticket_proposal(
    proposal_id: str,
    body: TicketConfirmRequest,
    user: Identity = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Подтверждает конкретную версию предложения.
    """
    result = await db.execute(
        select(Proposal).where(
            Proposal.proposal_id == proposal_id,
            Proposal.user_id == user.user_id,
        ).with_for_update()
    )

    proposal = result.scalar_one_or_none()

    if proposal is None:
        raise HTTPException(404, "Proposal not found")

    if proposal.ticket_id:
        return {
            "proposal_id": proposal.proposal_id,
            "ticket_id": proposal.ticket_id,
            "status": "already_created",
        }

    if proposal.revision != body.revision:
        raise HTTPException(
            409,
            "Proposal has changed. Review and confirm the latest revision.",
        )

    proposal.confirmed = True
    await db.commit()

    return {
        "proposal_id": proposal.proposal_id,
        "revision": proposal.revision,
        "confirmed": True,
        "message": "Proposal confirmed. Ticket creation is now allowed.",
    }
