"""
Run configuration: model, server and data settings in one place.

The models are reached through ChatOpenAI, which works with any OpenAI-compatible server, so
switching from Ollama to the OpenAI API only changes LLM_BASE_URL, LLM_MODEL and LLM_API_KEY.
"""
import os

from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# .env holds the LangSmith settings (LANGSMITH_API_KEY, LANGSMITH_TRACING, LANGSMITH_PROJECT)
load_dotenv(dotenv_path=os.path.join(PROJECT_ROOT, ".env"), override=True)

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")   # Ollama
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")                        # Ollama ignores it
LLM_TEMPERATURE = 0
LLM_THINKING = True           # qwen3 reasoning trace on (slower; set False to turn off)

# Evaluation judge: a different model family from LLM_MODEL, so the system's answers are not
# graded by the model that wrote them. Served by the same OpenAI-compatible server.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma3:12b")

CHINOOK_SQL_URL = ("https://raw.githubusercontent.com/lerocha/chinook-database/master/"
                   "ChinookDatabase/DataSources/Chinook_Sqlite.sql")
