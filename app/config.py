import os
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    groq_api_key: str | None = Field(default=None, validation_alias="GROQ_API_KEY")
    regolo_api_key: str | None = Field(default=None, validation_alias="REGOLO_API_KEY")

    # LangSmith / LangChain Tracing
    langchain_tracing_v2: str | None = Field(default="false", validation_alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str | None = Field(default=None, validation_alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="poc-langgraph", validation_alias="LANGCHAIN_PROJECT")

    # Provider Default Models configuration
    # (Easily configurable from env or custom defaults)
    openai_default_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_DEFAULT_MODEL")
    groq_default_model: str = Field(default="llama-3.1-8b-instant", validation_alias="GROQ_DEFAULT_MODEL")
    regolo_default_model: str = Field(default="meta-llama/Llama-3-70b-chat-hf", validation_alias="REGOLO_DEFAULT_MODEL")

    # Provider API Base URLs
    groq_api_url: str = Field(
        default="https://api.groq.com/openai/v1",
        validation_alias="GROQ_API_URL"
    )
    regolo_api_url: str = Field(
        default="https://api.regolo.ai/v1",
        validation_alias="REGOLO_API_URL"
    )

    def setup_langsmith(self) -> None:
        """Sets LangSmith environment variables so LiteLLM & LangChain trace natively."""
        if self.langchain_tracing_v2 and self.langchain_tracing_v2.lower() == "true":
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            if self.langchain_api_key:
                os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
            os.environ["LANGCHAIN_PROJECT"] = self.langchain_project

# Global settings instance
settings = Settings()
settings.setup_langsmith()
