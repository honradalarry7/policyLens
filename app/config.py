import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    data_dir: Path = Path("data")
    # "st" = SentenceTransformers, "hash" = dependency-free hashing embedder (tests / CI)
    embed_backend: str = "st"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # empty string disables cross-encoder reranking
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "llama3.1"
    # "ollama" (local) or "groq" (hosted, OpenAI-compatible API)
    llm_provider: str = "ollama"
    llm_api_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    chunk_words: int = 180
    chunk_overlap: int = 40
    candidates: int = 30
    max_agent_steps: int = 4


def load_settings() -> Settings:
    env = os.getenv
    api_key = env("GROQ_API_KEY", "")
    provider = env("POLICYLENS_LLM_PROVIDER", "groq" if api_key else "ollama").lower()
    default_model = "openai/gpt-oss-120b" if provider == "groq" else Settings.llm_model
    return Settings(
        llm_provider=provider,
        llm_api_url=env("POLICYLENS_LLM_API_URL", Settings.llm_api_url).rstrip("/"),
        llm_api_key=api_key,
        data_dir=Path(env("POLICYLENS_DATA_DIR", "data")),
        embed_backend=env("POLICYLENS_EMBED_BACKEND", "st"),
        embed_model=env("POLICYLENS_EMBED_MODEL", Settings.embed_model),
        rerank_model=env("POLICYLENS_RERANK_MODEL", Settings.rerank_model),
        ollama_url=env("OLLAMA_URL", Settings.ollama_url).rstrip("/"),
        llm_model=env("POLICYLENS_LLM_MODEL", default_model),
        chunk_words=int(env("POLICYLENS_CHUNK_WORDS", Settings.chunk_words)),
        chunk_overlap=int(env("POLICYLENS_CHUNK_OVERLAP", Settings.chunk_overlap)),
        candidates=int(env("POLICYLENS_CANDIDATES", Settings.candidates)),
        max_agent_steps=int(env("POLICYLENS_MAX_AGENT_STEPS", Settings.max_agent_steps)),
    )
