"""
Graphs exposed to LangGraph Studio (`langgraph dev`).

Studio provides its own short-term and long-term memory, so each workflow is compiled here
without our checkpointer/store. The agent code is unchanged.
"""
from agents.catalog_agent import music_workflow

catalog_agent = music_workflow.compile(name="catalog_agent")
