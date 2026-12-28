
import os
from pathlib import Path

from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parent


# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")


# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"


# Storage directories
DOCUMENTS_DIR = BASE_DIR / "documents"
IMAGES_DIR = BASE_DIR / "images"
QDRANT_DIR = BASE_DIR / "qdrant_storage"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOGS_DIR = BASE_DIR / "logs"


# Create required directories
for directory in [
    DOCUMENTS_DIR,
    IMAGES_DIR,
    QDRANT_DIR,
    CHECKPOINT_DIR,
    LOGS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# Create a separate PDF directory for each session
def get_session_documents_dir(session_id):

    session_dir = DOCUMENTS_DIR / session_id

    session_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return session_dir


# Get Gemini API key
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
