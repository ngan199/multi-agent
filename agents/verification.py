"""
Customer support graph: identity verification, long-term memory and the supervisor.

Flow:
    START -> verify_info -> (verified) -> load_memory -> supervisor -> create_memory -> END
                         -> (not yet)  -> human_input -> verify_info

The customer gives a customer ID, email or phone number; an LLM extracts it from the message
and it is looked up in the Customer table. When it matches an existing customer, customer_id is
set in the state. Tools that return personal data read customer_id from the state only, never
from the conversation. Whenever the identifier is missing or not found, the graph pauses with
interrupt() and resumes with the customer's reply.

Note: this step identifies the customer but does not authenticate them (anyone who knows an
identifier can use it). A production system would authenticate first, e.g. take customer_id
from the logged-in session or confirm a one-time code sent to the customer.

Served in LangGraph Studio as "customer_support" (see langgraph.json).
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from sqlalchemy import text

from agents.memory import create_memory, load_memory
from agents.state import SubAgentState
from agents.supervisor import build_supervisor
from common.db import engine
from common.llm import llm
from common.memory import checkpointer, in_memory_store


# ---------- identification ----------
class UserInput(BaseModel):
    """Schema for parsing user-provided account information."""
    identifier: str = Field(description="Identifier, which can be a customer ID, email, or phone number.")


structured_llm = llm.with_structured_output(schema=UserInput, method="function_calling")

structured_system_prompt = """You are a customer service representative responsible for extracting the customer identifier.
Only extract the customer's account information from the message history.
If they haven't provided the information yet, return an empty string for the identifier."""

ask_identifier_prompt = """You are a music store agent, verifying the customer's identity as the first step of the customer support process.
Only after their account is verified can you help them resolve their request.
To verify their identity, the customer must provide one of: customer ID, email, or phone number.
If the customer has not provided this information yet, ask them for it.
If they provided an identifier that cannot be found, ask them to check and correct it."""


def _scalar(sql: str, **params):
    """Run a parameterized query and return the first column of the first row, or None."""
    with engine.connect() as conn:
        row = conn.execute(text(sql), params).first()
    return row[0] if row else None


def get_customer_id_from_identifier(identifier: str) -> int | None:
    """
    Find the CustomerId for a customer ID, email address or phone number.

    Returns None when the identifier is empty or matches no customer.
    """
    identifier = identifier.strip()
    if not identifier:
        return None
    if identifier.isdigit():
        return _scalar("SELECT CustomerId FROM Customer WHERE CustomerId = :v", v=int(identifier))
    if "@" in identifier:
        return _scalar("SELECT CustomerId FROM Customer WHERE lower(Email) = lower(:v)", v=identifier)
    if identifier.startswith("+"):
        return _scalar("SELECT CustomerId FROM Customer WHERE Phone = :v", v=identifier)
    return None


# ---------- nodes ----------
def verify_info(state: SubAgentState) -> dict:
    """Identify the customer from their latest message, or ask for an identifier."""
    if state.get("customer_id"):
        return {}                                   # already verified

    parsed = structured_llm.invoke([SystemMessage(content=structured_system_prompt),
                                    state["messages"][-1]])
    # The model may answer in plain text instead of filling the schema when the message holds
    # no identifier; the parser then returns None, which counts as "no identifier yet".
    identifier = parsed.identifier if parsed is not None else ""
    customer_id = get_customer_id_from_identifier(identifier)
    if customer_id is not None:
        return {"customer_id": str(customer_id),
                "messages": [AIMessage(content=(
                    f"Thank you for providing your information! I was able to verify your "
                    f"account with customer id {customer_id}."))]}

    # no identifier yet, or not found: ask for it
    response = llm.invoke([SystemMessage(content=ask_identifier_prompt)] + state["messages"])
    return {"messages": [response]}


def human_input(state: SubAgentState) -> dict:
    """Pause the graph until the customer replies; the reply becomes the next message."""
    reply = interrupt(state["messages"][-1].content)
    return {"messages": [HumanMessage(content=reply)]}


def should_interrupt(state: SubAgentState) -> str:
    """Verified customers continue (memory, then supervisor); everyone else is asked for input."""
    return "continue" if state.get("customer_id") else "interrupt"


# ---------- graph ----------
def build_customer_support_graph(checkpointer=None, store=None):
    """
    Create the customer support graph (verification + long-term memory + supervisor).

    Args:
        checkpointer: short-term memory (conversation state per thread). Required for
            interrupt() to pause and resume. Leave as None when the graph is served by
            LangGraph Server / Studio, which supplies its own.
        store: long-term memory (data shared across threads). Same rule as checkpointer.
    """
    workflow = StateGraph(SubAgentState)
    workflow.add_node("verify_info", verify_info)
    workflow.add_node("human_input", human_input)
    workflow.add_node("load_memory", load_memory)
    workflow.add_node("supervisor", build_supervisor())
    workflow.add_node("create_memory", create_memory)
    workflow.add_edge(START, "verify_info")
    workflow.add_conditional_edges("verify_info", should_interrupt,
                                   {"continue": "load_memory", "interrupt": "human_input"})
    workflow.add_edge("human_input", "verify_info")
    workflow.add_edge("load_memory", "supervisor")
    workflow.add_edge("supervisor", "create_memory")
    workflow.add_edge("create_memory", END)
    return workflow.compile(name="customer_support", checkpointer=checkpointer, store=store)


customer_support = build_customer_support_graph(checkpointer=checkpointer, store=in_memory_store)
