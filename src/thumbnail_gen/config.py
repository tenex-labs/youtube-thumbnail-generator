from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    gemini_api_key: str
    style_dir: str = os.getenv("STYLE_DIR", "data/styles")
    cache_dir: str = os.getenv("CACHE_DIR", "data/cache")
    generated_dir: str = os.getenv("GENERATED_DIR", "data/generated")
    vision_model: str = "gpt-4.1-mini"
    image_model_openai: str = "gpt-image-1"
    image_model_gemini: str = "gemini-3-pro-image-preview"


def _normalize_key(value: str) -> str:
    return (value or "").strip()


def _is_placeholder(value: str) -> bool:
    invalid_markers = ("your_openai_api_key", "your_gemini_api_key", "your_", "sk-test")
    return not value or any(marker in value for marker in invalid_markers)


def get_settings() -> Settings:
    openai_key = _normalize_key(os.getenv("OPENAI_API_KEY", ""))
    gemini_key = _normalize_key(os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", ""))

    if _is_placeholder(openai_key):
        openai_key = ""
    if _is_placeholder(gemini_key):
        gemini_key = ""

    return Settings(openai_api_key=openai_key, gemini_api_key=gemini_key)
