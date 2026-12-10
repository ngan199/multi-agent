"""
Supervisor agent that routes customer requests to specialised sub-agents.

Each sub-agent is exposed to the supervisor as a tool: the supervisor sends it a
self-contained request and receives its final answer, then composes the reply to the customer.
"""
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage

from agents.catalog_agent import music_workflow
from agents.invoice_agent import build_invoice_agent
from agents.state import SubAgentState
from common.llm import llm
from common.memory import checkpointer, in_memory_store

# Sub-agents without their own memory: the supervisor (the graph the customer talks to) holds it.
music_catalog_subagent = music_workflow.compile(name="music_catalog_subagent")
invoice_information_subagent = build_invoice_agent()


def _ask(agent, request: str, runtime: ToolRuntime) -> str:
    """Run a sub-agent on one request; return its final answer."""
    result = agent.invoke({
        "messages": [HumanMessage(content=request)],
        "customer_id": runtime.state.get("customer_id"),                # verified customer
        "loaded_memory": runtime.state.get("loaded_memory") or "None",   # saved preferences
    })
    return result["messages"][-1].content


# ---------- sub-agents as tools ----------
@tool("music_catalog_subagent")
def ask_music_catalog_subagent(request: str, runtime: ToolRuntime) -> str:
    """
    Delegate a music question to the music catalog sub-agent: songs, albums, artists, genres
    and recommendations from the store's catalog. It also knows the customer's saved music
    preferences.

    Args:
        request: the music part of the customer's message, rewritten as a complete,
            self-contained question (the sub-agent does not see the conversation).
    """
    return _ask(music_catalog_subagent, request, runtime)


@tool("invoice_information_subagent")
def ask_invoice_information_subagent(request: str, runtime: ToolRuntime) -> str:
    """
    Delegate a billing question to the invoice sub-agent: the customer's past purchases,
    invoices, amounts, dates and the employee who handled an invoice.

    Args:
        request: the invoice part of the customer's message, rewritten as a complete,
            self-contained question (the sub-agent does not see the conversation). The
            verified customer's identity is passed automatically; do not include a customer ID.
    """
    return _ask(invoice_information_subagent, request, runtime)


# ---------- supervisor ----------
supervisor_prompt = """You are an expert customer support assistant for a digital music store.
You are dedicated to providing exceptional service and ensuring customer queries are answered thoroughly.
You have a team of subagents that you can use to help answer queries from customers.
Your primary role is to serve as a supervisor/planner for this multi-agent team that helps answer queries from customers.

Your team is composed of two subagents that you can use to help answer the customer's request:
1. music_catalog_subagent: this subagent has access to user's saved music preferences. It can also retrieve information about the digital music store's music
catalog (albums, tracks, songs, etc.) from the database.
2. invoice_information_subagent: this subagent is able to retrieve information about a customer's past purchases or invoices
from the database.

Based on the existing steps that have been taken in the messages, decide which subagent needs to be called next.
This could be one step in an inquiry that needs multiple sub-agent calls.

FINAL ANSWER:
The customer cannot see the subagents' results; they only see your reply.
After the subagents have returned everything needed, reply to the customer with the complete answer:
- Include all the information the subagents returned that answers the customer's request.
- Do not change numbers, dates, names or titles; copy them exactly as returned.
- If a subagent could not find something, say so.
- Answer every part of the customer's request in one reply."""

supervisor_tools = [ask_music_catalog_subagent, ask_invoice_information_subagent]


def build_supervisor(checkpointer=None, store=None):
    """
    Create the supervisor agent.

    Args:
        checkpointer: short-term memory (conversation state per thread). Leave as None when
            the graph is served by LangGraph Server / Studio, which supplies its own.
        store: long-term memory (data shared across threads). Same rule as checkpointer.
    """
    return create_agent(
        llm,
        tools=supervisor_tools,
        name="supervisor",
        system_prompt=supervisor_prompt,
        state_schema=SubAgentState,
        checkpointer=checkpointer,
        store=store,
    )


supervisor = build_supervisor(checkpointer=checkpointer, store=in_memory_store)
