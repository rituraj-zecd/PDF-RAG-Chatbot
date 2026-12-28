
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Gemini models
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

# Project directories
DOCUMENTS_DIR = BASE_DIR / "documents"
IMAGES_DIR = BASE_DIR / "images"
QDRANT_DIR = BASE_DIR / "qdrant_storage"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [
    DOCUMENTS_DIR,
    IMAGES_DIR,
    QDRANT_DIR,
    CHECKPOINT_DIR,
    LOGS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)



def get_api_key():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found.")

    return api_key

