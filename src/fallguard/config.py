"""環境設定載入。

langchain-google-genai 以 GOOGLE_API_KEY 為主；.env 只有 GEMINI_API_KEY 時，
為了相容舊設定會自動補上 GOOGLE_API_KEY。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(REPO_ROOT / ".env")

if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, str(default)).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} 設定無效，請填 true 或 false。")


@dataclass(frozen=True)
class Settings:
    gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    openai_model: str = os.environ.get("OPENAI_MODEL", "gpt-5-mini")
    pose_model: str = os.environ.get("POSE_MODEL", "yolo26m-pose.pt")
    fall_confirm_seconds: float = float(os.environ.get("FALL_CONFIRM_SECONDS", "10"))
    alert_cooldown_seconds: float = float(os.environ.get("ALERT_COOLDOWN_SECONDS", "120"))
    local_only: bool = _bool("LOCAL_ONLY", False)
    send_image: bool = _bool("SEND_IMAGE", True)
    discord_webhook_url: str | None = os.environ.get("DISCORD_WEBHOOK_URL") or None
    hf_token: str | None = os.environ.get("HF_TOKEN") or None

    data_dir: Path = REPO_ROOT / "data"
    models_dir: Path = REPO_ROOT / "models"
    events_dir: Path = REPO_ROOT / "events"


settings = Settings()
