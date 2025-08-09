import os
from typing import Optional

class Config:
    """Configuration settings for the application"""
    
    # API Configuration - supports both OpenAI and Google AI
    OPENAI_API_KEY: Optional[str] = os.getenv('OPENAI_API_KEY')
    GOOGLE_API_KEY: Optional[str] = os.getenv('GOOGLE_API_KEY')
    
    # Model Configuration
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Fast and efficient
    LLM_PROVIDER: str = "google"  # Options: "openai", "google"
    LLM_MODEL: str = "gemini-2.0-flash-exp"  # Fast and cost-effective
    
    # Chunking Configuration
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    
    # Retrieval Configuration
    TOP_K_CHUNKS: int = 5
    MIN_SIMILARITY_THRESHOLD: float = 0.3
    
    # Processing Configuration
    MAX_WORKERS: int = 4
    REQUEST_TIMEOUT: int = 30
    
    # Document Processing
    MAX_DOCUMENT_SIZE: int = 10 * 1024 * 1024  # 10MB
    SUPPORTED_FORMATS = {'.pdf', '.docx', '.txt'}

config = Config()