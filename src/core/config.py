"""
Core application configuration and environment variables.
"""
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Server settings
    PROXY_HOST: str = "0.0.0.0"
    PROXY_PORT: int = 5950
    LOG_LEVEL: str = "info"

    # Tier 1 (System-One Fast Loop: Laya Typed-Decisions ONNX)
    TIER1_URL: str = "http://localhost:5818"
    TIER1_ENDPOINT: str = "/v1/system_one"
    TIER1_TIMEOUT_MS: int = 500
    TIER1_MOCK_MODE: bool = False

    # Tier 2 (System-Two Deep Loop: Llama-Guard-3-1B)
    TIER2_URL: str = "http://localhost:5817"
    TIER2_ENDPOINT: str = "/v1/chat/completions"
    TIER2_TIMEOUT_MS: int = 5000
    TIER2_MOCK_MODE: bool = False
    TIER2_MODEL_NAME: str = "Llama-Guard-3-1B"

    # Upstream Target LLM (for forwarding safe requests)
    UPSTREAM_LLM_URL: str = "http://localhost:5814"
    UPSTREAM_LLM_MOCK: bool = True

    # Router Confidence Thresholds
    ROUTER_TAU_SAFE: float = 0.85
    ROUTER_TAU_UNSAFE: float = 0.85

    # Evaluation
    BENCHMARK_BATCH_SIZE: int = 20
    BENCHMARK_RANDOM_SEED: int = 42


settings = Settings()
