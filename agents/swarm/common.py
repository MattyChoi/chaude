import os

BACKEND = os.environ.get("LLM_BACKEND", "openai").lower()
BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("MODEL_ALIAS", "qwen3.6-27b")
THINKING = os.environ.get("ENABLE_THINKING", "false").lower() == "true"
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4"))
MAX_REVISIONS = int(os.environ.get("MAX_REVISIONS", "2"))
MAX_TOOL_STEPS = 6
