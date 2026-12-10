"""Graph state shared by every agent in the system."""
from typing import Annotated

from langgraph.graph.message import AnyMessage, add_messages
from langgraph.managed.is_last_step import RemainingSteps
from typing_extensions import TypedDict


class State(TypedDict):
    """Represents the state of our LangGraph agent."""
    customer_id: str                                       # who is asking (verified later)
    messages: Annotated[list[AnyMessage], add_messages]    # each node appends its messages
    loaded_memory: str                                     # saved user preferences (long-term memory)
    remaining_steps: RemainingSteps                        # managed by LangGraph: stops endless loops


# State for agents built with langchain's create_agent, which requires its AgentState base
# (messages + its own control fields). Our fields are added on top.
from langchain.agents import AgentState
from typing_extensions import NotRequired


class SubAgentState(AgentState):
    """AgentState + the fields our system shares."""
    customer_id: NotRequired[str]
    loaded_memory: NotRequired[str]
