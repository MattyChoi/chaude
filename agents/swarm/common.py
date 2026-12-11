import os

BACKEND = os.environ.get("LLM_BACKEND", "openai").lower()
BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b")
THINKING = os.environ.get("ENABLE_THINKING", "false").lower() == "true"
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4"))
MAX_REVISIONS = int(os.environ.get("MAX_REVISIONS", "2"))
MAX_ROUNDS = int(os.environ.get("AGENT_MAX_ROUNDS", "2"))
MAX_TOOL_STEPS = int(os.environ.get("AGENT_MAX_TOOL_STEPS", "15"))
MAX_DELEGATIONS = int(os.environ.get("AGENT_MAX_DELEGATIONS", "6"))
