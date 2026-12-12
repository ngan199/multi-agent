"""Chat models: the model used by every agent, and the separate judge model for evaluations."""
from langchain_openai import ChatOpenAI

from common.config import (JUDGE_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL,
                           LLM_TEMPERATURE, LLM_THINKING)


def get_llm() -> ChatOpenAI:
    """Create the chat model used by every agent, with the settings from common.config."""
    extra = {} if LLM_THINKING else {"reasoning_effort": "none"}   # Ollama: no qwen3 thinking
    return ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY,
                      temperature=LLM_TEMPERATURE, extra_body=extra)


def get_judge_llm() -> ChatOpenAI:
    """
    Create the judge model used by the LLM-as-judge evaluators.

    It is a different model from get_llm(), so the answers are not graded by the model that
    produced them. Temperature 0 keeps grading as repeatable as the server allows.
    """
    return ChatOpenAI(model=JUDGE_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY,
                      temperature=0)


llm = get_llm()
