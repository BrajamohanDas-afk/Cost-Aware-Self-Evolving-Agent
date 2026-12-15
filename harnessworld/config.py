from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://harnessworld:harnessworld@localhost:5433/harnessworld"
    openrouter_api_key: str | None = None
    cheap_model: str = "deepseek/deepseek-v4-flash"
    strong_model: str = "deepseek/deepseek-v4-flash"
    ollama_base_url: str = "http://localhost:11434/v1"
    local_model: str = "gemma2:2b"
    budget_usd: float = 3.0
    rounds: int = 10
    k: int = 4
    depth: int = 2
    dry_run: bool = False
    reasoning_max_tokens: int = 300


settings = Settings()

PRICES: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v4-flash": (0.09, 0.18),
    "qwen/qwen4-35b-a3b": (0.024, 0.144),
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "deepseek/deepseek-v4.1-flash": (0.14, 0.42),
    "z-ai/glm-5.3-flash": (0.042, 0.184),
}

REASONING_MODELS = {"z-ai/glm-5.3-flash"}
