import json
import hashlib
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.models import Identity, Proposal, Conversation
from app.rag import search_knowledge
from app.memory import save_memory, update_memory, delete_memory


# ---------------------------------------------------------
# Ошибки инструментов
# ---------------------------------------------------------

class ToolExecutionError(Exception):
    """Контролируемая ошибка выполнения инструмента."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)

    def as_dict(self):
        return {
            "ok": False,
            "error": {
                "code": self.code,
                "message": self.message,
            },
        }


# ---------------------------------------------------------
# Схемы аргументов
# Дополнительные поля запрещены.
# user_id и tenant_id модель передавать не может.
# ---------------------------------------------------------

class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=2000)


class GetAccountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_id: Literal["upload", "auth", "search"]


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=2, max_length=100)


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(min_length=1, max_length=100)
    idempotency_key: str = Field(min_length=8, max_length=150)


class PrepareTicketProposalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=100)
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=5, max_length=4000)
    service_id: Literal["upload", "auth", "search"]
    priority: Literal["P1", "P2", "P3"]


class SaveMemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_key: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=2000)


class UpdateMemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_key: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=2000)


class DeleteMemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_key: str = Field(min_length=1, max_length=100)


# ---------------------------------------------------------
# JSON Schema для совместимого с OpenAI формата вызова функций DeepSeek
# ---------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Search current knowledge base documents available "
                "to the authenticated user. Use for product rules, "
                "documentation, limits and procedures."
            ),
            "parameters": SearchKnowledgeArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account",
            "description": (
                "Get the authenticated user's organization plan, "
                "region and storage usage. Takes no arguments."
            ),
            "parameters": GetAccountArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": (
                "Get the actual current status of a NimbusDesk service "
                "in the authenticated organization's region. First call "
                "get_account to determine the trusted organization region, "
                "then call this tool with service_id auth, upload or search."
            ),
            "parameters": GetServiceStatusArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket",
            "description": (
                "Get a support ticket visible to the authenticated user. "
                "Users can see their own tickets; organization operators "
                "can see tickets in their organization."
            ),
            "parameters": GetTicketArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save a user fact only when the user explicitly asks you to remember it. Never save passwords, tokens or secrets.",
            "parameters": SaveMemoryArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": "Update an existing saved fact when the authenticated user explicitly asks to change it.",
            "parameters": UpdateMemoryArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_memory",
            "description": "Delete a saved fact when the authenticated user explicitly asks to forget it.",
            "parameters": DeleteMemoryArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_ticket_proposal",
            "description": (
                "Prepare a draft support ticket only when the user explicitly asks "
                "to prepare or draft a support request. This never creates a ticket. "
                "Return proposal_id and revision to the user for separate API confirmation."
            ),
            "parameters": PrepareTicketProposalArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": (
                "Create a ticket from an existing proposal. "
                "The proposal must already be explicitly confirmed "
                "through the confirmation API by its owner."
            ),
            "parameters": CreateTicketArgs.model_json_schema(),
        },
    },
]


# ---------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------

def _serialize_search_result(item: Any) -> dict:
    """Приводит результат RAG к безопасному JSON-формату."""

    if isinstance(item, dict):
        data = item
    elif hasattr(item, "model_dump"):
        data = item.model_dump()
    elif hasattr(item, "__dict__"):
        data = vars(item)
    else:
        return {"text": str(item)}

    allowed_fields = (
        "document_id",
        "version",
        "chunk_id",
        "title",
        "text",
        "score",
        "scope",
        "source_kind",
    )

    result = {
        key: data[key]
        for key in allowed_fields
        if key in data
    }

    # Не передаём модели произвольные внутренние поля.
    if "text" in result:
        result["text"] = str(result["text"])[:3000]

    return result


async def _nimbus_request(
    method: str,
    path: str,
    user: Identity,
    *,
    json_body: dict | None = None,
) -> dict:
    """Запрос к отдельному HTTP-сервису NimbusDesk."""

    url = settings.nimbus_api_url.rstrip("/") + path

    headers = {
        "Authorization": f"Bearer {user.token}",
        "Accept": "application/json",
    }

    timeout = httpx.Timeout(
        15.0,
        connect=3.0,
    )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.request(
                method=method,
                url=url,
                headers=headers,
                json=json_body,
            )

        if response.status_code == 404:
            raise ToolExecutionError(
                "NOT_FOUND",
                "Запрашиваемый объект не найден или недоступен.",
            )

        if response.status_code == 403:
            raise ToolExecutionError(
                "FORBIDDEN",
                "Недостаточно прав для выполнения операции.",
            )

        if response.status_code == 409:
            raise ToolExecutionError(
                "CONFLICT",
                "Конфликт данных или ключа идемпотентности.",
            )

        if response.status_code == 422:
            raise ToolExecutionError(
                "VALIDATION_ERROR",
                "Внешний сервис отклонил параметры запроса.",
            )

        if response.status_code >= 500:
            raise ToolExecutionError(
                "UPSTREAM_ERROR",
                "Внешний сервис временно недоступен.",
            )

        response.raise_for_status()

        try:
            return response.json()
        except ValueError:
            raise ToolExecutionError(
                "INVALID_UPSTREAM_RESPONSE",
                "Внешний сервис вернул некорректный JSON.",
            )

    except ToolExecutionError:
        raise

    except httpx.TimeoutException:
        raise ToolExecutionError(
            "UPSTREAM_TIMEOUT",
            "Истекло время ожидания ответа внешнего сервиса.",
        )

    except httpx.HTTPStatusError:
        raise ToolExecutionError(
            "UPSTREAM_HTTP_ERROR",
            "Ошибка HTTP при обращении к внешнему сервису.",
        )

    except httpx.RequestError:
        raise ToolExecutionError(
            "UPSTREAM_UNAVAILABLE",
            "Не удалось подключиться к внешнему сервису.",
        )


# ---------------------------------------------------------
# Реализация инструментов
# ---------------------------------------------------------

async def tool_search_knowledge(
    args: SearchKnowledgeArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """Поиск по актуальным и доступным пользователю документам."""

    try:
        results = await search_knowledge(
            db=db,
            query=args.query,
            user=user,
            top_k=settings.rag_top_k,
        )

        if isinstance(results, dict):
            results = results.get("results", [])

        documents = [
            _serialize_search_result(item)
            for item in (results or [])
        ]

        return {
            "ok": True,
            "query": args.query,
            "results": documents,
            "count": len(documents),
            "sources": [
                {
                    "document_id": item.get("document_id"),
                    "version": item.get("version"),
                }
                for item in documents
                if item.get("document_id") is not None
            ],
        }

    except ToolExecutionError:
        raise

    except Exception as exc:
        raise ToolExecutionError(
            "KNOWLEDGE_SEARCH_ERROR",
            f"Ошибка поиска по базе знаний: {type(exc).__name__}",
        )


async def tool_get_account(
    args: GetAccountArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """Получение аккаунта текущей организации."""

    result = await _nimbus_request(
        "GET",
        "/account",
        user,
    )

    # tenant_id приходит от сервиса, который определяет его
    # по доверенному токену, а не по аргументам модели.
    return {
        "ok": True,
        "account": result,
    }


async def tool_get_service_status(
    args: GetServiceStatusArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """Получение текущего статуса сервиса."""

    result = await _nimbus_request(
        "GET",
        f"/services/{args.service_id}/status",
        user,
    )

    return {
        "ok": True,
        "service": result,
    }


async def tool_get_ticket(
    args: GetTicketArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """Получение обращения с проверкой прав во внешнем сервисе."""

    result = await _nimbus_request(
        "GET",
        f"/tickets/{args.ticket_id}",
        user,
    )

    return {
        "ok": True,
        "ticket": result,
    }


async def tool_create_ticket(
    args: CreateTicketArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """
    Создание обращения только по подтверждённому предложению.

    Факт подтверждения хранится в PostgreSQL.
    При повторном запросе используется тот же idempotency_key.
    """

    result = await db.execute(
        select(Proposal).where(
            Proposal.proposal_id == args.proposal_id,
            Proposal.user_id == user.user_id,
        ).with_for_update()
    )

    proposal = result.scalar_one_or_none()

    if proposal is None:
        raise ToolExecutionError(
            "PROPOSAL_NOT_FOUND",
            "Предложение не найдено или недоступно.",
        )

    if not proposal.confirmed:
        raise ToolExecutionError(
            "CONFIRMATION_REQUIRED",
            "Создание обращения невозможно без отдельного подтверждения.",
        )

    # Если тикет уже связан с предложением, второй не создаём.
    if proposal.ticket_id:
        return {
            "ok": True,
            "ticket_id": proposal.ticket_id,
            "status": "already_created",
            "replayed": True,
        }

    payload = {
        "subject": proposal.subject,
        "description": proposal.description,
        "service_id": proposal.service_id,
        "priority": proposal.priority,
        "idempotency_key": args.idempotency_key,
    }

    result = await _nimbus_request(
        "POST",
        "/tickets",
        user,
        json_body=payload,
    )

    ticket_id = result.get("ticket_id")

    if not ticket_id:
        raise ToolExecutionError(
            "INVALID_UPSTREAM_RESPONSE",
            "В ответе сервиса отсутствует ticket_id.",
        )

    proposal.ticket_id = ticket_id
    await db.commit()

    return {
        "ok": True,
        "ticket_id": ticket_id,
        "status": result.get("status", "open"),
        "replayed": result.get("replayed", False),
    }


async def tool_save_memory(args: SaveMemoryArgs, db: AsyncSession, user: Identity) -> dict:
    try:
        row = await save_memory(db, user.user_id, args.memory_key, args.value)
    except ValueError as exc:
        raise ToolExecutionError("MEMORY_VALUE_REJECTED", str(exc))
    return {"ok": True, "status": "saved", "memory_key": row.memory_key, "version": row.version}


async def tool_update_memory(args: UpdateMemoryArgs, db: AsyncSession, user: Identity) -> dict:
    try:
        row = await update_memory(db, user.user_id, args.memory_key, args.value)
    except ValueError as exc:
        raise ToolExecutionError("MEMORY_VALUE_REJECTED", str(exc))
    if row is None:
        raise ToolExecutionError("MEMORY_NOT_FOUND", "Сохранённый факт не найден.")
    return {"ok": True, "status": "updated", "memory_key": row.memory_key, "version": row.version}


async def tool_delete_memory(args: DeleteMemoryArgs, db: AsyncSession, user: Identity) -> dict:
    deleted = await delete_memory(db, user.user_id, args.memory_key)
    if not deleted:
        raise ToolExecutionError("MEMORY_NOT_FOUND", "Сохранённый факт не найден.")
    return {"ok": True, "status": "deleted", "memory_key": args.memory_key}


async def tool_prepare_ticket_proposal(
    args: PrepareTicketProposalArgs,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """Create a user-owned, unconfirmed proposal; never writes a ticket."""
    result = await db.execute(select(Conversation).where(
        Conversation.session_id == args.session_id,
        Conversation.user_id == user.user_id,
        Conversation.tenant_id == user.tenant_id,
    ))
    if result.scalar_one_or_none() is None:
        raise ToolExecutionError("CONVERSATION_NOT_FOUND", "Диалог не найден.")
    canonical = json.dumps({
        "subject": args.subject, "description": args.description,
        "service_id": args.service_id, "priority": args.priority,
    }, ensure_ascii=False, sort_keys=True)
    revision = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    existing_result = await db.execute(
        select(Proposal).where(
            Proposal.user_id == user.user_id,
            Proposal.session_id == args.session_id,
            Proposal.ticket_id.is_(None),
        ).order_by(Proposal.created_at.desc()).limit(1).with_for_update()
    )
    proposal = existing_result.scalar_one_or_none()
    if proposal is None:
        proposal = Proposal(
            user_id=user.user_id, session_id=args.session_id,
            subject=args.subject, description=args.description,
            service_id=args.service_id, priority=args.priority,
            revision=revision, confirmed=False,
        )
        db.add(proposal)
    else:
        # A revised draft reuses its proposal identity but invalidates the
        # old confirmation by replacing the content revision.
        proposal.subject = args.subject
        proposal.description = args.description
        proposal.service_id = args.service_id
        proposal.priority = args.priority
        proposal.revision = revision
        proposal.confirmed = False
    await db.commit()
    await db.refresh(proposal)
    return {
        "ok": True, "status": "proposal_created",
        "proposal_id": proposal.proposal_id, "revision": proposal.revision,
        "subject": proposal.subject, "description": proposal.description,
        "service_id": proposal.service_id, "priority": proposal.priority,
        "confirmed": False,
        "next_step": "Покажите пользователю proposal_id и revision. Тикет не создан; требуется отдельное API-подтверждение.",
    }


# ---------------------------------------------------------
# Единая точка вызова инструментов агентом
# ---------------------------------------------------------

TOOL_HANDLERS = {
    "save_memory": (SaveMemoryArgs, tool_save_memory),
    "update_memory": (UpdateMemoryArgs, tool_update_memory),
    "delete_memory": (DeleteMemoryArgs, tool_delete_memory),
    "search_knowledge": (
        SearchKnowledgeArgs,
        tool_search_knowledge,
    ),
    "get_account": (
        GetAccountArgs,
        tool_get_account,
    ),
    "get_service_status": (
        GetServiceStatusArgs,
        tool_get_service_status,
    ),
    "get_ticket": (
        GetTicketArgs,
        tool_get_ticket,
    ),
    "create_ticket": (
        CreateTicketArgs,
        tool_create_ticket,
    ),
    "prepare_ticket_proposal": (
        PrepareTicketProposalArgs,
        tool_prepare_ticket_proposal,
    ),
}


async def execute_tool(
    name: str,
    raw_arguments: dict | str,
    *,
    db: AsyncSession,
    user: Identity,
) -> dict:
    """
    Проверяет имя инструмента и аргументы, затем вызывает обработчик.

    Контекст user и db всегда передаётся сервером.
    Модель не может подменить пользователя или организацию.
    """

    if name not in TOOL_HANDLERS:
        return {
            "ok": False,
            "error": {
                "code": "UNKNOWN_TOOL",
                "message": f"Неизвестный инструмент: {name}",
            },
        }

    schema, handler = TOOL_HANDLERS[name]

    if isinstance(raw_arguments, str):
        try:
            raw_arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return {
                "ok": False,
                "error": {
                    "code": "INVALID_JSON",
                    "message": "Аргументы инструмента должны быть корректным JSON.",
                },
            }

    if not isinstance(raw_arguments, dict):
        return {
            "ok": False,
            "error": {
                "code": "INVALID_ARGUMENTS",
                "message": "Аргументы инструмента должны быть JSON-объектом.",
            },
        }

    try:
        args = schema.model_validate(raw_arguments)
    except ValidationError as exc:
        return {
            "ok": False,
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Аргументы инструмента не прошли проверку.",
                "details": exc.errors(include_input=False),
            },
        }

    try:
        return await handler(
            args=args,
            db=db,
            user=user,
        )

    except ToolExecutionError as exc:
        return exc.as_dict()

    except Exception as exc:
        return {
            "ok": False,
            "error": {
                "code": "TOOL_INTERNAL_ERROR",
                "message": (
                    "Внутренняя ошибка инструмента: "
                    f"{type(exc).__name__}"
                ),
            },
        }
