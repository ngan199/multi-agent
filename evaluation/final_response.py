"""
Final response evaluation: is the customer's final answer correct?

The whole customer support graph runs on each question as a black box. When it pauses to ask
for an identifier, it is resumed with a fixed reply. The last message is then graded against
the reference answer by an LLM judge:
- final_answer_correct: grades factual accuracy relative to the reference answer only.

A second judge, correctness (the prebuilt openevals correctness rubric), is defined but not
run. With small local judge models (qwen3:8b, gemma3:12b) it graded inconsistently: it used its
own world knowledge instead of the reference answer, penalised accurate extra details, and
returned scores that contradicted its own reasoning. It is a valid method with a stronger
judge model; add it back to EVALUATORS to use it.

Run:
    python -m evaluation.final_response
Results: LangSmith -> Datasets & Experiments -> the dataset named below.
"""
import asyncio
import uuid
from typing import Annotated, TypedDict

from langgraph.types import Command
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

from common.llm import get_judge_llm
from evaluation.common import (RESUME_REPLY, build_graph_for_evaluation, client,
                               ensure_dataset, experiment_prefix)

DATASET_NAME = "Multi-Agent: Final Response"

examples = [
    {
        "question": "My name is Aaron Mitchell. My number associated with my account is +1 (204) 452-6452. I am trying to find the invoice number for my most recent song purchase. Could you help me with it?",
        "response": "The Invoice ID of your most recent purchase was 342.",
    },
    {
        "question": "I'd like a refund.",
        "response": "Your account is verified. To process your refund, please tell me which purchase you would like refunded, for example its invoice number or date.",
    },
    {
        "question": "Who recorded Wish You Were Here again?",
        "response": "Wish You Were Here is not in our catalog.",
    },
    {
        "question": "What albums do you have by Coldplay?",
        "response": "There are no Coldplay albums available in our catalog at the moment.",
    },
]

graph = build_graph_for_evaluation()


# ---------- target ----------
async def run_graph(inputs: dict) -> dict:
    """
    Run the full graph on one question and return the final reply.

    Each run uses a new thread. If the graph paused for an identifier, the second call resumes
    it with RESUME_REPLY; if it did not pause, the resume call returns the state unchanged.
    """
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    await graph.ainvoke({"messages": [{"role": "user", "content": inputs["question"]}]}, config=config)
    result = await graph.ainvoke(Command(resume=RESUME_REPLY), config=config)
    return {"response": result["messages"][-1].content}


# ---------- evaluators ----------
# The judges use a separate model, so answers are not graded by the model that wrote them.
judge_llm = get_judge_llm()

correctness_evaluator = create_llm_as_judge(
    prompt=CORRECTNESS_PROMPT,
    feedback_key="correctness",
    judge=judge_llm,
)

grader_instructions = """You are a teacher grading a quiz.

You will be given a QUESTION, the GROUND TRUTH (correct) RESPONSE, and the STUDENT RESPONSE.

Here is the grade criteria to follow:
(1) Grade the student responses based ONLY on their factual accuracy relative to the ground truth answer.
(2) Ensure that the student response does not contain any conflicting statements.
(3) It is OK if the student response contains more information than the ground truth response, as long as it is factually accurate relative to the ground truth response.

Correctness:
True means that the student's response meets all of the criteria.
False means that the student's response does not meet all of the criteria.

Explain your reasoning in a step-by-step manner to ensure your reasoning and conclusion are correct."""


class Grade(TypedDict):
    """Compare the expected and actual answers and grade the actual answer."""
    reasoning: Annotated[str, ..., "Explain your reasoning for whether the actual response is correct or not."]
    is_correct: Annotated[bool, ..., "True if the student response is mostly or exactly correct, otherwise False."]


grader_llm = judge_llm.with_structured_output(Grade, method="json_schema", strict=True)


async def final_answer_correct(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """Grade whether the final reply is factually consistent with the reference answer."""
    user = f"""QUESTION: {inputs['question']}
    GROUND TRUTH RESPONSE: {reference_outputs['response']}
    STUDENT RESPONSE: {outputs['response']}"""
    grade = await grader_llm.ainvoke([{"role": "system", "content": grader_instructions},
                                      {"role": "user", "content": user}])
    return grade["is_correct"]


# correctness_evaluator is disabled for small judge models; see the module docstring.
EVALUATORS = [final_answer_correct]


# ---------- run ----------
async def main() -> None:
    ensure_dataset(DATASET_NAME,
                   inputs=[{"question": ex["question"]} for ex in examples],
                   outputs=[{"response": ex["response"]} for ex in examples])
    await client.aevaluate(
        run_graph,
        data=DATASET_NAME,
        evaluators=EVALUATORS,
        experiment_prefix=experiment_prefix("final-response"),
        num_repetitions=1,
        # One at a time: a local Ollama server batches concurrent requests, which changes the
        # model output and makes results differ from single runs (e.g. in Studio).
        max_concurrency=1,
    )


if __name__ == "__main__":
    asyncio.run(main())
