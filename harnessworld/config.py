from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = (
        "postgresql+psycopg://harnessworld:harnessworld@localhost:5433/harnessworld"
    )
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


settings = Settings()
