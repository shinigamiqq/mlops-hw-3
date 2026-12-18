from pydantic import BaseModel, Field
from typing import Literal


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=12000)
    idempotency_key: str | None = Field(default=None, max_length=150)


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    status: str = "completed"


class MemoryCreate(BaseModel):
    memory_key: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=2000)


class MemoryUpdate(BaseModel):
    value: str = Field(min_length=1, max_length=2000)


class TicketProposalRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=5, max_length=4000)
    service_id: Literal["upload", "auth", "search"]
    priority: Literal["P1", "P2", "P3"]


class TicketConfirmRequest(BaseModel):
    revision: str = Field(min_length=64, max_length=64)


class TicketResponse(BaseModel):
    ticket_id: str
    status: str
