"""
Graphs exposed to LangGraph Studio (`langgraph dev`).

Studio provides its own short-term and long-term memory, so each graph is compiled here
without our checkpointer/store. The agent code is unchanged.
"""
from agents.catalog_agent import music_workflow
from agents.invoice_agent import build_invoice_agent

catalog_agent = music_workflow.compile(name="catalog_agent")
invoice_agent = build_invoice_agent()

from agents.supervisor import build_supervisor  # noqa: E402

supervisor = build_supervisor()

from agents.verification import build_customer_support_graph  # noqa: E402

customer_support = build_customer_support_graph()
