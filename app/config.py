
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import os
import yaml


class Settings(BaseSettings):
    app_name: str = "NimbusDesk Agent"
    app_env: str = "development"
    app_version: str = "baseline"
    agent_config: str = "baseline"
    debug: bool = True

    user_token_alice: str = "dev-alice-token"
    user_token_anton: str = "dev-anton-token"
    user_token_olga: str = "dev-olga-token"
    user_token_boris: str = "dev-boris-token"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_temperature: float = 0.0
    deepseek_timeout: int = 45
    deepseek_max_retries: int = 2
    deepseek_input_price_per_million_usd: float | None = None
    deepseek_output_price_per_million_usd: float | None = None

    database_url: str = (
        "postgresql+asyncpg://nimbus:nimbus_password"
        "@localhost:5432/nimbus"
    )

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "knowledge"
    qdrant_memory_collection: str = "user_memory"

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    nimbus_api_url: str = "http://localhost:8001"

    max_agent_steps: int = 6
    max_tool_calls: int = 5
    max_input_tokens: int = 10000
    max_output_tokens: int = 1200
    max_request_seconds: int = 90
    max_concurrent_requests: int = 8

    rag_top_k: int = 5
    rag_score_threshold: float = 0.15
    rag_chunk_size: int = 700
    rag_chunk_overlap: int = 100
    memory_top_k: int = 3

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()


def apply_agent_config(name: str | None = None) -> dict:
    """Apply one versioned YAML configuration to runtime settings."""
    config_name = (name or settings.agent_config).strip()
    if config_name not in {"baseline", "candidate"}:
        raise ValueError("AGENT_CONFIG must be baseline or candidate")
    path = Path(__file__).resolve().parents[1] / "configs" / f"{config_name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model = data.get("model", {})
    provider = str(model.get("provider", "deepseek")).lower()
    if provider != "deepseek":
        raise ValueError(f"Unsupported model provider: {provider}; this build is configured for DeepSeek")
    rag = data.get("rag", {})
    agent = data.get("agent", {})
    memory = data.get("memory", {})
    limits = data.get("limits", {})
    if model.get("name") and not os.getenv("DEEPSEEK_MODEL"):
        settings.deepseek_model = str(model["name"])
    if model.get("temperature") is not None and not os.getenv("DEEPSEEK_TEMPERATURE"):
        settings.deepseek_temperature = float(model["temperature"])
    if rag.get("top_k") is not None: settings.rag_top_k = int(rag["top_k"])
    if rag.get("score_threshold") is not None: settings.rag_score_threshold = float(rag["score_threshold"])
    if rag.get("chunk_size") is not None: settings.rag_chunk_size = int(rag["chunk_size"])
    if rag.get("chunk_overlap") is not None: settings.rag_chunk_overlap = int(rag["chunk_overlap"])
    if agent.get("max_steps") is not None: settings.max_agent_steps = int(agent["max_steps"])
    if agent.get("max_tool_calls") is not None: settings.max_tool_calls = int(agent["max_tool_calls"])
    if memory.get("top_k") is not None: settings.memory_top_k = int(memory["top_k"])
    if limits.get("max_input_tokens") is not None: settings.max_input_tokens = int(limits["max_input_tokens"])
    if limits.get("max_output_tokens") is not None: settings.max_output_tokens = int(limits["max_output_tokens"])
    if limits.get("timeout_seconds") is not None: settings.max_request_seconds = int(limits["timeout_seconds"])
    if limits.get("max_concurrency") is not None: settings.max_concurrent_requests = int(limits["max_concurrency"])
    settings.app_version = f"{config_name}-{data.get('version', 'unversioned')}"
    return data


ACTIVE_AGENT_CONFIG = apply_agent_config()
