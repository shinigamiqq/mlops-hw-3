
import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import TraceEvent
from app.config import settings
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

_tracer_provider = None


def init_tracing(app=None) -> None:
    """Configure OTLP export to Jaeger and automatic FastAPI spans."""
    global _tracer_provider
    if _tracer_provider is None:
        provider = TracerProvider(resource=Resource.create({
            "service.name": "nimbusdesk-agent",
            "service.version": settings.app_version,
            "deployment.environment": settings.app_env,
        }))
        exporter = OTLPSpanExporter(
            endpoint=settings.otel_exporter_otlp_endpoint,
            insecure=settings.otel_exporter_otlp_endpoint.startswith("http://"),
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _tracer_provider = provider
    if app is not None:
        try:
            FastAPIInstrumentor.instrument_app(app)
        except Exception:
            # Instrumentation must never prevent the API from starting.
            pass


def shutdown_tracing() -> None:
    if _tracer_provider is not None:
        _tracer_provider.force_flush(timeout_millis=2000)
        _tracer_provider.shutdown()


def _serialize_details(details: dict[str, Any] | None) -> str:
    try:
        return json.dumps(
            details or {},
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        return "{}"


async def record_event(
    db: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    request_id: str,
    event: str,
    details: dict[str, Any] | None = None,
    duration_ms: float | None = None,
) -> None:
    """
    Добавляет событие в trace_events.

    Commit выполняет вызывающий код, чтобы запись трассировки
    и результат обработки запроса сохранялись согласованно.
    """
    tracer = trace.get_tracer("nimbusdesk.events")
    with tracer.start_as_current_span(f"nimbus.{event}") as span:
        span.set_attribute("enduser.id", user_id)
        span.set_attribute("nimbus.session_id", session_id)
        span.set_attribute("nimbus.request_id", request_id)
        span.set_attribute("nimbus.event", event)
        if duration_ms is not None:
            span.set_attribute("nimbus.duration_ms", float(duration_ms))
        db.add(
            TraceEvent(
                user_id=user_id,
                session_id=session_id,
                request_id=request_id,
                event=event,
                details=_serialize_details(details),
                duration_ms=duration_ms,
                created_at=datetime.now(timezone.utc),
            )
        )


async def record_error(
    db: AsyncSession,
    *,
    user_id: str,
    session_id: str,
    request_id: str,
    error: Exception,
    stage: str,
) -> None:
    await record_event(
        db,
        user_id=user_id,
        session_id=session_id,
        request_id=request_id,
        event="error",
        details={
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error)[:1000],
        },
    )
