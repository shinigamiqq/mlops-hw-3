from fastapi import FastAPI, Depends, HTTPException, Header
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import IntegrityError
from typing import Literal
import hashlib
import json
import uuid

from app.database import get_db, init_db
from app.models import (
    Identity,
    Account,
    ServiceStatus,
    Ticket,
    IdempotencyRecord,
)

app = FastAPI(
    title="NimbusDesk External Service",
    version="1.0.0",
)


@app.on_event("startup")
async def startup():
    await init_db()


async def current_user(
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Bearer token required")

    token = authorization.removeprefix("Bearer ").strip()

    result = await db.execute(
        select(Identity).where(Identity.token == token)
    )

    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(401, "Invalid token")

    return user


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    await db.execute(select(Identity).limit(1))
    return {
        "status": "ok",
        "database": "ok",
        "service": "nimbus-domain-api",
    }


@app.get("/account")
async def get_account(
    user: Identity = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Account).where(Account.tenant_id == user.tenant_id)
    )

    account = result.scalar_one_or_none()

    if account is None:
        raise HTTPException(404, "Account not found")

    return {
        "tenant_id": account.tenant_id,
        "name": account.name,
        "plan": account.plan,
        "region": account.region,
        "storage_used_gib": account.storage_used_gib,
        "storage_limit_gib": account.storage_limit_gib,
    }


@app.get("/services/{service_id}/status")
async def get_service_status(
    service_id: str,
    user: Identity = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    if service_id not in {"upload", "auth", "search"}:
        raise HTTPException(422, "Unsupported service_id")

    account_result = await db.execute(
        select(Account).where(Account.tenant_id == user.tenant_id)
    )
    account = account_result.scalar_one_or_none()

    if account is None:
        raise HTTPException(404, "Account not found")

    result = await db.execute(
        select(ServiceStatus).where(
            ServiceStatus.service_id == service_id,
            ServiceStatus.region == account.region,
        )
    )

    status = result.scalar_one_or_none()

    if status is None:
        raise HTTPException(404, "Service status not found")

    return {
        "service_id": status.service_id,
        "region": status.region,
        "status": status.status,
        "incident_id": status.incident_id,
        "description": status.description,
    }


@app.get("/tickets/{ticket_id}")
async def get_ticket(
    ticket_id: str,
    user: Identity = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Ticket).where(Ticket.ticket_id == ticket_id)
    )

    ticket = result.scalar_one_or_none()

    if ticket is None:
        raise HTTPException(404, "Ticket not found")

    if ticket.tenant_id != user.tenant_id:
        raise HTTPException(404, "Ticket not found")

    if user.role != "operator" and ticket.user_id != user.user_id:
        raise HTTPException(404, "Ticket not found")

    return {
        "ticket_id": ticket.ticket_id,
        "user_id": ticket.user_id,
        "tenant_id": ticket.tenant_id,
        "service_id": ticket.service_id,
        "subject": ticket.subject,
        "description": ticket.description,
        "priority": ticket.priority,
        "status": ticket.status,
    }


class CreateTicketRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=5, max_length=4000)
    service_id: Literal["upload", "auth", "search"]
    priority: Literal["P1", "P2", "P3"]
    idempotency_key: str = Field(min_length=8, max_length=150)


@app.post("/tickets")
async def create_ticket(
    body: CreateTicketRequest,
    user: Identity = Depends(current_user),
    db: AsyncSession = Depends(get_db),
):
    payload = {
        "subject": body.subject,
        "description": body.description,
        "service_id": body.service_id,
        "priority": body.priority,
    }

    payload_hash = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    result = await db.execute(
        select(IdempotencyRecord).where(
            IdempotencyRecord.user_id == user.user_id,
            IdempotencyRecord.idempotency_key == body.idempotency_key,
        )
    )

    existing = result.scalar_one_or_none()

    if existing:
        if existing.payload_hash != payload_hash:
            raise HTTPException(
                409,
                "Idempotency key reused with different payload",
            )

        return {
            "ticket_id": existing.ticket_id,
            "status": "open",
            "replayed": True,
        }

    ticket_id = "T" + uuid.uuid4().hex[:8].upper()

    ticket = Ticket(
        ticket_id=ticket_id,
        user_id=user.user_id,
        tenant_id=user.tenant_id,
        service_id=body.service_id,
        subject=body.subject,
        description=body.description,
        priority=body.priority,
        status="open",
    )

    record = IdempotencyRecord(
        user_id=user.user_id,
        idempotency_key=body.idempotency_key,
        payload_hash=payload_hash,
        ticket_id=ticket_id,
    )

    db.add(ticket)
    db.add(record)

    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()

        result = await db.execute(
            select(IdempotencyRecord).where(
                IdempotencyRecord.user_id == user.user_id,
                IdempotencyRecord.idempotency_key == body.idempotency_key,
            )
        )
        existing = result.scalar_one_or_none()

        if existing and existing.payload_hash == payload_hash:
            return {
                "ticket_id": existing.ticket_id,
                "status": "open",
                "replayed": True,
            }

        raise HTTPException(409, "Idempotency conflict")

    return {
        "ticket_id": ticket_id,
        "status": "open",
        "replayed": False,
    }
