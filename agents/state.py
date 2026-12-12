"""Graph state shared by every agent in the system."""
from typing import Annotated

from langgraph.graph.message import AnyMessage, add_messages
from langgraph.managed.is_last_step import RemainingSteps
from typing_extensions import TypedDict


class State(TypedDict):
    """Graph state of the custom agents built with StateGraph."""
    customer_id: str                                       # verified customer (set by verification)
    messages: Annotated[list[AnyMessage], add_messages]    # each node appends its messages
    loaded_memory: str                                     # saved user preferences (long-term memory)
    remaining_steps: RemainingSteps                        # managed by LangGraph: stops endless loops


# State for agents built with LangChain's create_agent, which requires its AgentState base
# (messages and its own control fields). The shared fields are added on top.
from langchain.agents import AgentState
from typing_extensions import NotRequired


class SubAgentState(AgentState):
    """AgentState plus the fields shared across the system."""
    customer_id: NotRequired[str]
    loaded_memory: NotRequired[str]
