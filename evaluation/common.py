"""
Shared helpers for the evaluations: the LangSmith client, dataset creation, and a fresh
customer support graph with its own memory for each evaluation run.
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langsmith import Client

from agents.verification import build_customer_support_graph
from common.config import LLM_MODEL

client = Client()

# Reply sent when the graph pauses to ask for an identifier, so runs finish without a person.
RESUME_REPLY = "My customer ID is 10"


def experiment_prefix(kind: str) -> str:
    """Name experiments after the model under test, e.g. "qwen3:8b-final-response"."""
    return f"{LLM_MODEL}-{kind}"


def ensure_dataset(name: str, inputs: list[dict], outputs: list[dict]) -> None:
    """
    Create the dataset in LangSmith with the given examples, unless it already exists.

    An existing dataset is left unchanged; edit it in LangSmith or delete it to recreate it
    from the examples in code.
    """
    if client.has_dataset(dataset_name=name):
        return
    dataset = client.create_dataset(dataset_name=name)
    client.create_examples(inputs=inputs, outputs=outputs, dataset_id=dataset.id)


def build_graph_for_evaluation():
    """
    Build the customer support graph with in-memory persistence.

    The checkpointer lets an interrupted run be resumed on the same thread; the store holds the
    long-term memory written during the evaluation, separate from any other process.
    """
    return build_customer_support_graph(checkpointer=MemorySaver(), store=InMemoryStore())
