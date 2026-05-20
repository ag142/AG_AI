# ============================================================
# config.py — Central configuration for the platform
# Loads environment variables and exposes typed settings.
# ============================================================

import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class Settings(BaseModel):
    """All platform settings, loaded once at startup."""

    # --- LLM ---
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    primary_model: str = Field(default_factory=lambda: os.getenv("PRIMARY_MODEL", "llama-3.3-70b-versatile"))
    fallback_model: str = Field(default_factory=lambda: os.getenv("FALLBACK_MODEL", "qwen/qwen3-32b"))

    # --- Tavily (optional) ---
    tavily_api_key: str = Field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))

    # --- Embeddings ---
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))

    # --- ChromaDB ---
    chroma_persist_dir: str = Field(default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))

    # --- Interview constraints ---
    max_total_questions: int = Field(default_factory=lambda: int(os.getenv("MAX_TOTAL_QUESTIONS", "10")))
    max_followups_per_topic: int = Field(default_factory=lambda: int(os.getenv("MAX_FOLLOWUPS_PER_TOPIC", "2")))

    # --- Ranking weights ---
    weight_resume: float = Field(default_factory=lambda: float(os.getenv("WEIGHT_RESUME", "0.30")))
    weight_interview: float = Field(default_factory=lambda: float(os.getenv("WEIGHT_INTERVIEW", "0.40")))
    weight_reasoning: float = Field(default_factory=lambda: float(os.getenv("WEIGHT_REASONING", "0.15")))
    weight_communication: float = Field(default_factory=lambda: float(os.getenv("WEIGHT_COMMUNICATION", "0.10")))
    weight_confidence: float = Field(default_factory=lambda: float(os.getenv("WEIGHT_CONFIDENCE", "0.05")))

    # --- Logging ---
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def MAX_TOTAL_QUESTIONS(self) -> int:
        return self.max_total_questions

    @property
    def CHROMA_PERSIST_DIR(self) -> str:
        return self.chroma_persist_dir

    @property
    def MAX_FOLLOWUPS_PER_TOPIC(self) -> int:
        return self.max_followups_per_topic

    @property
    def WEIGHT_RESUME(self) -> float:
        return self.weight_resume

    @property
    def WEIGHT_INTERVIEW(self) -> float:
        return self.weight_interview

    @property
    def WEIGHT_REASONING(self) -> float:
        return self.weight_reasoning

    @property
    def WEIGHT_COMMUNICATION(self) -> float:
        return self.weight_communication

    @property
    def WEIGHT_CONFIDENCE(self) -> float:
        return self.weight_confidence


# Singleton instance — import this everywhere
settings = Settings()
