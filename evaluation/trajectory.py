"""
Trajectory evaluation: does the graph pass through the expected nodes, in order?

The full customer support graph runs on each question while its debug stream is read; every
"task_result" event marks a node finishing, and the node names form the trajectory. When the
graph pauses for an identifier, it is resumed with a fixed reply and the names keep being
recorded. The paused run of human_input is not counted, so the node appears once.
Two evaluators compare it with the expected trajectory:
- exact_match: the trajectories are identical.
- unmatched_steps: the number of steps that do not follow the expected sequence (0 is best).

Run:
    python -m evaluation.trajectory
Results: LangSmith -> Datasets & Experiments -> the dataset named below.
"""
import asyncio
import uuid

from langgraph.types import Command

from evaluation.common import (RESUME_REPLY, build_graph_for_evaluation, client,
                               ensure_dataset, experiment_prefix)

DATASET_NAME = "Multi-Agent: Trajectory"

examples = [
    {
        "question": "My customer ID is 1. What's my most recent purchase? and What albums does the catalog have by U2?",
        "trajectory": ["verify_info", "load_memory", "supervisor", "create_memory"],
    },
    {
        "question": "What songs do you have by U2?",
        "trajectory": ["verify_info", "human_input", "verify_info", "load_memory", "supervisor", "create_memory"],
    },
    {
        "question": "My name is Aaron Mitchell. My number associated with my account is +1 (204) 452-6452. I am trying to find the invoice number for my most recent song purchase. Could you help me with it?",
        "trajectory": ["verify_info", "load_memory", "supervisor", "create_memory"],
    },
    {
        "question": "Who recorded Wish You Were Here again? What other albums by them do you have?",
        "trajectory": ["verify_info", "human_input", "verify_info", "load_memory", "supervisor", "create_memory"],
    },
]

graph = build_graph_for_evaluation()


# ---------- target ----------
def _finished_step(chunk: dict) -> bool:
    """
    Tell whether a debug-stream chunk reports a node that finished normally.

    Every node that ends sends a "task_result" chunk. A node that paused with interrupt() also
    sends one, with its interrupts listed; on resume the node runs again from the start and sends
    a second result with no interrupts. Counting only results without interrupts records each
    node once.
    """
    return chunk["type"] == "task_result" and not chunk["payload"]["interrupts"]


async def run_graph(inputs: dict) -> dict:
    """
    Run the full graph on one question and return the names of the nodes it executed.

    If the graph paused for an identifier, the second stream resumes it with RESUME_REPLY and
    the remaining nodes are appended; if it did not pause, the second stream runs no nodes.
    """
    trajectory = []
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    async for chunk in graph.astream({"messages": [{"role": "user", "content": inputs["question"]}]},
                                     config=config, stream_mode="debug"):
        if _finished_step(chunk):
            trajectory.append(chunk["payload"]["name"])

    async for chunk in graph.astream(Command(resume=RESUME_REPLY), config=config, stream_mode="debug"):
        if _finished_step(chunk):
            trajectory.append(chunk["payload"]["name"])

    return {"trajectory": trajectory}


# ---------- evaluators ----------
def evaluate_exact_match(outputs: dict, reference_outputs: dict) -> dict:
    """Score 1 when the trajectory is identical to the expected one."""
    return {"key": "exact_match",
            "score": outputs["trajectory"] == reference_outputs["trajectory"]}


def evaluate_extra_steps(outputs: dict, reference_outputs: dict) -> dict:
    """
    Count the steps in the trajectory that do not follow the expected sequence.

    The trajectory is walked in order against the expected steps: a step that matches the next
    expected one advances the expected pointer, any other step is counted as unmatched, and
    steps left after the expected sequence is complete are counted as unmatched too.
    """
    expected, actual = reference_outputs["trajectory"], outputs["trajectory"]
    i = j = 0
    unmatched_steps = 0
    while i < len(expected) and j < len(actual):
        if expected[i] == actual[j]:
            i += 1
        else:
            unmatched_steps += 1
        j += 1
    unmatched_steps += len(actual) - j
    return {"key": "unmatched_steps", "score": unmatched_steps}


# ---------- run ----------
async def main() -> None:
    ensure_dataset(DATASET_NAME,
                   inputs=[{"question": ex["question"]} for ex in examples],
                   outputs=[{"trajectory": ex["trajectory"]} for ex in examples])
    await client.aevaluate(
        run_graph,
        data=DATASET_NAME,
        evaluators=[evaluate_extra_steps, evaluate_exact_match],
        experiment_prefix=experiment_prefix("trajectory"),
        num_repetitions=1,
        # One at a time: a local Ollama server batches concurrent requests, which changes the
        # model output and makes results differ from single runs (e.g. in Studio).
        max_concurrency=1,
    )


if __name__ == "__main__":
    asyncio.run(main())
