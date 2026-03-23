"""Application-wide settings loaded from environment / .env file."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # HuggingFace
    hf_embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dim: int = 768

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 9092
    milvus_collection: str = "rag_documents"

    # Retrieval
    top_k: int = 10

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 60

    # Data
    data_dir: str = "data"

    # Relational DB
    database_url: str = "sqlite:///./rag_stateful.db"


settings = Settings()

