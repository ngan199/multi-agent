"""Step 0: the chat model used by every agent."""
from langchain_openai import ChatOpenAI

from common.config import (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TEMPERATURE,
                           LLM_THINKING)


def get_llm() -> ChatOpenAI:
    extra = {} if LLM_THINKING else {"reasoning_effort": "none"}   # Ollama: no qwen3 thinking
    return ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY,
                      temperature=LLM_TEMPERATURE, extra_body=extra)


llm = get_llm()
