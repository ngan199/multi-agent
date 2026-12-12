"""
Single-step evaluation: does the supervisor send each request to the right sub-agent first?

Only the supervisor runs. It is paused before its tool node, i.e. after it has chosen a
sub-agent but before that sub-agent runs, and the name of the first tool it called is
compared with the expected sub-agent (exact match).

Run:
    python -m evaluation.single_step
Results: LangSmith -> Datasets & Experiments -> the dataset named below.
"""
import asyncio
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from agents.supervisor import build_supervisor
from evaluation.common import client, ensure_dataset, experiment_prefix

DATASET_NAME = "Multi-Agent: Single-Step"

examples = [
    {
        "messages": "My customer ID is 1. What's my most recent purchase? and What albums does the catalog have by U2?",
        "route": "invoice_information_subagent",
    },
    {
        "messages": "What songs do you have by U2?",
        "route": "music_catalog_subagent",
    },
    {
        "messages": "My name is Aaron Mitchell. My number associated with my account is +1 (204) 452-6452. I am trying to find the invoice number for my most recent song purchase. Could you help me with it?",
        "route": "invoice_information_subagent",
    },
    {
        "messages": "Who recorded Wish You Were Here again? What other albums by them do you have?",
        "route": "music_catalog_subagent",
    },
]

# A checkpointer is required to pause the graph with interrupt_before.
supervisor = build_supervisor(checkpointer=MemorySaver())


# ---------- target ----------
async def run_supervisor_routing(inputs: dict) -> dict:
    """
    Run the supervisor up to its first routing decision and return the chosen sub-agent.

    Each sub-agent is a tool of the supervisor, so the decision is the first tool call in the
    supervisor's last message. An empty route means it answered without calling a sub-agent.
    """
    result = await supervisor.ainvoke(
        {"messages": [HumanMessage(content=inputs["messages"])]},
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
        interrupt_before=["tools"],
    )
    tool_calls = getattr(result["messages"][-1], "tool_calls", None) or []
    return {"route": tool_calls[0]["name"] if tool_calls else ""}


# ---------- evaluator ----------
def correct(outputs: dict, reference_outputs: dict) -> bool:
    """Check that the supervisor chose the expected sub-agent."""
    return outputs["route"] == reference_outputs["route"]


# ---------- run ----------
async def main() -> None:
    ensure_dataset(DATASET_NAME,
                   inputs=[{"messages": ex["messages"]} for ex in examples],
                   outputs=[{"route": ex["route"]} for ex in examples])
    await client.aevaluate(
        run_supervisor_routing,
        data=DATASET_NAME,
        evaluators=[correct],
        experiment_prefix=experiment_prefix("single-step"),
        # One at a time: a local Ollama server batches concurrent requests, which changes the
        # model output and makes results differ from single runs (e.g. in Studio).
        max_concurrency=1,
    )


if __name__ == "__main__":
    asyncio.run(main())
