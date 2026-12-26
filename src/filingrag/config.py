"""Settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    # Detection transformers
    layout_model: str = _env("FILINGRAG_LAYOUT_MODEL", "Aryn/deformable-detr-DocLayNet")
    structure_model: str = _env(
        "FILINGRAG_STRUCTURE_MODEL", "microsoft/table-transformer-structure-recognition-v1.1-fin"
    )
    # Retrieval
    embed_model: str = _env("FILINGRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    # Answer generation: "auto" uses OpenAI when OPENAI_API_KEY is set, otherwise Ollama
    llm: str = _env("FILINGRAG_LLM", "auto")
    ollama_url: str = _env("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = _env("FILINGRAG_OLLAMA_MODEL", "qwen3:4b-instruct")
    openai_url: str = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openai_model: str = _env("FILINGRAG_OPENAI_MODEL", "gpt-6-luna")
    # Page rendering resolution for detection, structure recognition and OCR
    dpi: int = 150


settings = Settings()
