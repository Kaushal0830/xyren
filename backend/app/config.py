"""Environment-driven settings for the FastAPI backend."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "auto"  # auto | openai | gemini | anthropic | template
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"
    llm_timeout_seconds: float = 12.0

    artifacts_dir: str = "artifacts"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Email alerting: Resend HTTPS API (works on Railway Free/Hobby) or direct SMTP (local/VPS/Pro)
    resend_api_key: str = ""
    resend_from_email: str = "Xyren NDR <onboarding@resend.dev>"

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from_email: str = ""
    smtp_use_tls: bool = True
    smtp_use_ssl: bool = False

    alert_email_to: str = ""
    alert_email_lock_recipient: bool = False
    alert_email_cooldown_seconds: int = 60
    alert_email_min_confidence: float = 0.75

    @property
    def resend_configured(self) -> bool:
        return bool(self.resend_api_key.strip())

    @property
    def smtp_configured(self) -> bool:
        host = self.smtp_host.strip()
        if not host:
            return False
        if host in ("localhost", "127.0.0.1"):
            return True
        return bool(self.smtp_password.strip())

    @property
    def effective_from_email(self) -> str:
        if self.resend_configured:
            return self.resend_from_email.strip()
        return (self.smtp_from_email or self.smtp_user or "alerts@xyren.local").strip()

    @property
    def artifacts_path(self) -> Path:
        p = Path(self.artifacts_dir)
        if not p.is_absolute():
            repo_root = Path(__file__).resolve().parents[2]
            p = repo_root / p
        return p

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def resolved_llm_provider(self) -> str:
        """Resolve effective provider based on config and available keys."""
        pref = self.llm_provider.strip().lower()
        if pref == "template":
            return "template"
        if pref == "openai" and self.openai_api_key:
            return "openai"
        if pref == "gemini" and self.gemini_api_key:
            return "gemini"
        if pref == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        if pref == "auto":
            if self.openai_api_key:
                return "openai"
            if self.gemini_api_key:
                return "gemini"
            if self.anthropic_api_key:
                return "anthropic"
        return "template"


settings = Settings()
