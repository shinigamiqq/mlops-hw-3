
from collections.abc import AsyncIterator
from typing import Any

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from app.config import settings


_client: AsyncOpenAI | None = None


def get_deepseek_client() -> AsyncOpenAI:
    """Создаёт DeepSeek-клиент через OpenAI-compatible API при первом обращении."""
    global _client

    if not settings.deepseek_api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is empty. Set it in the local .env file."
        )

    if _client is None:
        _client = AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=settings.deepseek_timeout,
            max_retries=0,
        )

    return _client


def reset_deepseek_client() -> None:
    """Сбрасывает клиент, например, в тестах."""
    global _client
    _client = None


_RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


@retry(
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    wait=wait_random_exponential(min=1, max=8),
    stop=stop_after_attempt(settings.deepseek_max_retries + 1),
    reraise=True,
)
async def create_chat_completion(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = settings.deepseek_temperature,
) -> Any:
    """Обычный запрос к Chat Completions API."""
    client = get_deepseek_client()

    kwargs: dict[str, Any] = {
        "model": settings.deepseek_model,
        "messages": messages,
        "temperature": temperature,
        "extra_body": {"thinking": {"type": "disabled"}},
    }

    kwargs["max_tokens"] = settings.max_output_tokens
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    return await client.chat.completions.create(**kwargs)


@retry(
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    wait=wait_random_exponential(min=1, max=8),
    stop=stop_after_attempt(settings.deepseek_max_retries + 1),
    reraise=True,
)
async def _open_stream(kwargs: dict[str, Any]):
    """Retries only stream establishment; never replays a partially emitted answer."""
    return await get_deepseek_client().chat.completions.create(**kwargs)


async def stream_chat_completion(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    temperature: float = settings.deepseek_temperature,
) -> AsyncIterator[Any]:
    """
    Потоковый запрос к DeepSeek Chat Completions API.

    Возвращает исходные chunks, чтобы агент мог одновременно:
    - передавать текст пользователю;
    - собирать аргументы вызовов инструментов.
    """
    client = get_deepseek_client()

    kwargs: dict[str, Any] = {
        "model": settings.deepseek_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": settings.max_output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": {"thinking": {"type": "disabled"}},
    }

    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    stream = await _open_stream(kwargs)

    async for chunk in stream:
        yield chunk


async def check_deepseek_connection() -> bool:
    """Проверяет, настроен ли ключ. Не расходует токены на тестовый запрос."""
    return bool(settings.deepseek_api_key)
