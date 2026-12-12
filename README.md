# Multi-Agent Customer Support System

A customer support assistant for a digital music store, built with **LangGraph**. A supervisor
agent splits each customer request between two specialised sub-agents: one for the music
catalog, one for invoices. Around it, the graph verifies the customer's identity with a
human-in-the-loop step and remembers each customer's music preferences across conversations.
The system is evaluated offline with **LangSmith**: final answers, routing decisions and the
full path through the graph.

Everything runs locally: the agents use **qwen3:8b** and the evaluation judge uses
**gemma3:12b**, both served by **Ollama** through an OpenAI-compatible API.

The project is based on the
[Multi-Agent AI System](https://github.com/FareedKhan-dev/Multi-Agent-AI-System) walkthrough,
rebuilt as a Python package on current LangGraph / LangChain APIs, with stricter data access
and the evaluation findings described below.

## Table of Contents
- [Architecture](#architecture)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [The Dataset: Chinook](#the-dataset-chinook)
- [Short-Term and Long-Term Memory](#short-term-and-long-term-memory)
- [Music Catalog Sub-agent](#music-catalog-sub-agent)
- [Invoice Sub-agent](#invoice-sub-agent)
- [Supervisor](#supervisor)
- [Human-in-the-Loop Verification](#human-in-the-loop-verification)
- [Long-Term Memory](#long-term-memory)
- [Evaluation](#evaluation)
- [Findings and Notes](#findings-and-notes)
- [Known Limitations](#known-limitations)
- [Next Steps](#next-steps)
- [Credits](#credits)

## Architecture

```mermaid
flowchart LR
    START([START]) --> verify_info
    verify_info -- "not verified" --> human_input
    human_input -- "customer replies" --> verify_info
    verify_info -- "verified" --> load_memory
    load_memory --> SUP
    SUP --> create_memory
    create_memory --> END([END])

    subgraph SUP [supervisor]
        direction TB
        S[supervisor LLM] <--> M[music_catalog_subagent]
        S <--> I[invoice_information_subagent]
    end
```

| Node | Role |
|---|---|
| `verify_info` | Extracts a customer ID, email or phone number from the message and looks it up in the database. |
| `human_input` | Pauses the graph (`interrupt()`) until the customer supplies an identifier. |
| `load_memory` | Loads the customer's saved music preferences into the state. |
| `supervisor` | Sends each part of the request to the right sub-agent, then writes the final reply. |
| `create_memory` | Reads the conversation and updates the customer's saved preferences. |

## Getting Started

**Requirements:** Python 3.12, [Ollama](https://ollama.com), a free
[LangSmith](https://smith.langchain.com) account, and network access (the database is
downloaded at start-up).

```bash
git clone https://github.com/ngan199/multi-agent.git
cd multi-agent
python3.12 -m venv venv
source venv/bin/activate
pip install langgraph langchain langchain-openai langchain-community langsmith openevals \
            python-dotenv requests sqlalchemy "langgraph-cli[inmem]"

ollama pull qwen3:8b      # model used by every agent
ollama pull gemma3:12b    # judge model used by the evaluations
```

Create a `.env` file in the project root:

```bash
LANGSMITH_API_KEY=<your key>
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=multi-agent
```

Optional overrides (defaults in `common/config.py`): `LLM_BASE_URL`, `LLM_MODEL`,
`LLM_API_KEY`, `JUDGE_MODEL`. Because the models are reached through `ChatOpenAI`, switching to
the OpenAI API only means changing these values.

**Check the setup** (model, database, memory, tool calling):

```bash
python -m common.setup_run       # ends with "Setup OK"
```

**Open the agents in LangGraph Studio:**

```bash
langgraph dev
```

Studio shows four graphs from `langgraph.json`: `catalog_agent`, `invoice_agent`,
`supervisor` and `customer_support` (the complete system).

## Project Structure

```
common/
  config.py          model, server and data settings
  llm.py             get_llm() for the agents, get_judge_llm() for the evaluations
  db.py              Chinook database, built in memory
  memory.py          checkpointer (short-term) and store (long-term)
  setup_run.py       setup check
agents/
  state.py           graph state shared by the agents
  catalog_agent.py   music catalog sub-agent (custom ReAct graph)
  invoice_agent.py   invoice sub-agent (create_agent)
  supervisor.py      supervisor with the sub-agents as tools
  verification.py    verification + memory + supervisor: the full customer_support graph
  memory.py          load_memory and create_memory nodes
evaluation/
  common.py          LangSmith client, dataset helper, graph built for evaluation
  final_response.py  final answer evaluation
  single_step.py     routing evaluation
  trajectory.py      trajectory evaluation
studio_graphs.py     graphs served to LangGraph Studio
langgraph.json       Studio configuration
```

## The Dataset: Chinook

[Chinook](https://github.com/lerocha/chinook-database) is a sample database of a digital music
store: 11 tables covering artists, albums, tracks, genres, customers, employees, invoices and
invoice lines (59 customers). `common/db.py` downloads the SQLite script and builds the
database in memory, so every run starts from the same data.

## Short-Term and Long-Term Memory

- **Short-term memory** (`MemorySaver` checkpointer): the state of one conversation thread,
  saved after every step. It also makes `interrupt()` possible: a paused graph is resumed from
  its checkpoint.
- **Long-term memory** (`InMemoryStore`): data shared across threads. Here it holds each
  customer's music preferences under the namespace `("memory_profile", customer_id)`.

When the graphs are served by LangGraph Studio, Studio supplies its own checkpointer and store,
so `studio_graphs.py` compiles the graphs without them.

## Music Catalog Sub-agent

A ReAct agent built by hand from two nodes: the assistant node calls the model, and when the
model requests a tool the tool node runs it and returns the result, until the model answers
without a tool call.

```mermaid
flowchart LR
    START([START]) --> music_assistant
    music_assistant -- "tool call" --> music_tool_node
    music_tool_node --> music_assistant
    music_assistant -- "answer" --> END([END])
```

Tools (SQL queries on Chinook):

| Tool | Purpose |
|---|---|
| `get_albums_by_artist` | Albums by an artist. |
| `get_tracks_by_artist` | Songs by an artist. |
| `get_songs_by_genre` | Up to 8 songs of a genre, one per artist. |
| `check_for_songs` | Whether a song title exists. |
| `search_genres` | Genre names; for a genre the catalog lacks (e.g. "indie"), it returns all genres so the model can recommend the closest ones. |

When a query finds nothing, the tool says so explicitly ("No albums found for artist ...")
instead of returning an empty string; see [Findings](#findings-and-notes).

The prompt also receives the customer's saved music preferences (`loaded_memory`), so
recommendations can be personalised.

## Invoice Sub-agent

Built with LangChain's prebuilt `create_agent` loop. Its three tools answer billing questions:

| Tool | Purpose |
|---|---|
| `get_invoices_by_customer_sorted_by_date` | The customer's invoices, newest first. |
| `get_invoices_sorted_by_unit_price` | The customer's invoice lines, most expensive first. |
| `get_employee_by_invoice_and_customer` | The support employee for one of the customer's invoices. |

**Data access rule:** the tools never take a customer ID from the model. They read the
verified `customer_id` from the graph state (through `ToolRuntime`), so a customer cannot see
another customer's invoices by typing a different ID. All invoice queries are parameterized.

## Supervisor

The supervisor is a `create_agent` agent whose tools are the two sub-agents. For each part of
the request it calls the right sub-agent with a self-contained question (the sub-agents do not
see the conversation), receives the sub-agent's final answer, and then composes one reply for
the customer.

The verified `customer_id` and the loaded preferences are passed from the supervisor's state
to each sub-agent. The prompt's FINAL ANSWER rules ask the supervisor to include everything
the sub-agents returned, copy numbers, dates and names exactly, and answer every part of the
request in one reply, because the customer only sees the supervisor's message.

## Human-in-the-Loop Verification

Before the supervisor runs, the customer must be identified:

1. `verify_info` asks the model (structured output) to extract an identifier from the latest
   message: a customer ID, an email, or a phone number.
2. The identifier is looked up in the `Customer` table with a parameterized query.
3. **Found:** `customer_id` is stored in the state and a confirmation `SystemMessage` is added.
   **Not found or missing:** the model asks for an identifier, and `human_input` pauses the
   graph with `interrupt()`.
4. The customer's reply resumes the graph (`Command(resume=...)`) and `verify_info` runs again.

This step *identifies* the customer but does not *authenticate* them: anyone who knows an
identifier can use it. A production system would take the customer from a logged-in session
or confirm a one-time code.

## Long-Term Memory

- `load_memory` runs after verification and puts the customer's saved preferences into the
  state as `loaded_memory`.
- `create_memory` runs after the supervisor: the model reads the conversation and the current
  profile and returns an updated `UserProfile` (`customer_id`, `music_preferences`), which is
  saved in the store. If the model fails to return a valid profile, the existing one is kept.

A customer who mentions liking a band in one conversation receives recommendations based on
it in the next one.

## Evaluation

Each evaluation has a **dataset** (inputs + expected outputs in LangSmith), a **target**
(the part of the system under test) and **evaluators** (functions that score the target's
output against the expected output). `client.aevaluate` runs the target on every example and
records the scores as a LangSmith experiment.

```mermaid
flowchart LR
    D[(LangSmith dataset)] -- question --> T[target: graph / supervisor]
    T -- output --> E[evaluators]
    D -- expected output --> E
    E -- scores --> X[LangSmith experiment]
```

When the full graph pauses to ask for an identifier, the evaluation resumes it with a fixed
reply, `"My customer ID is 10"`, so runs complete without a person.

| Evaluation | What it tests | Target | Evaluators | Command |
|---|---|---|---|---|
| Final response | Is the final answer correct? | full graph | `final_answer_correct` (LLM judge) | `python -m evaluation.final_response` |
| Single step | Does the supervisor pick the right sub-agent first? | supervisor, paused before its tool node | `correct` (exact match) | `python -m evaluation.single_step` |
| Trajectory | Does the graph visit the expected nodes in order? | full graph, debug stream | `exact_match`, `unmatched_steps` | `python -m evaluation.trajectory` |

Results: LangSmith → Datasets & Experiments. Experiments are named after the model under test,
e.g. `qwen3:8b-final-response`.

### Final response

The whole graph is treated as a black box. The last message is graded by an LLM judge,
`final_answer_correct`, which compares it with the reference answer for **factual accuracy
only**: extra information is allowed as long as it does not contradict the reference.

The judge is **gemma3:12b**, a different model family from the agents' qwen3:8b, so answers
are not graded by the model that wrote them (self-preference bias).

A second judge, the prebuilt openevals `correctness` rubric, is defined in the code but
**disabled**; see [Findings](#findings-and-notes).

### Single step

Only the supervisor runs, with `interrupt_before=["tools"]`: it stops right after deciding
which sub-agent to call. The name of its first tool call is compared with the expected
sub-agent.

### Trajectory

The full graph runs with `stream_mode="debug"`, and the name of every node that finishes is
recorded, e.g.

```
["verify_info", "human_input", "verify_info", "load_memory", "supervisor", "create_memory"]
```

- `exact_match`: 1 when the trajectory equals the expected one.
- `unmatched_steps`: the number of steps that do not follow the expected sequence (0 is best).

## Findings and Notes

Problems found while evaluating, each confirmed by replaying the exact calls before changing
anything.

**1. Concurrent evaluation changed the model's answers.**
With several examples running at once, the same question produced different answers than a
single run in Studio, even at temperature 0. Ollama batches concurrent requests, which changes
the numerical results and therefore the generated text; sequential runs were repeatable. All
evaluations run with `max_concurrency=1`.

**2. Message roles matter: an assistant message is continued, not answered.**
When the verification confirmation was added as an `AIMessage`, the model treated it as the
beginning of its own reply and continued it: qwen3's thinking leaked into the answer as
`</think>` and routing changed. The confirmation is a `SystemMessage`.

**3. An empty tool result led to invented data.**
`db.run` returns an empty string when a query finds no rows, and the model filled the gap with
made-up albums (e.g. for Coldplay, which is not in the catalog). The catalog tools now return
an explicit "No albums found for artist ..." message. SQL errors still raise, so real failures
remain visible.

**4. The judge must not be the model under test.**
With qwen3:8b grading its own answers, scores were unreliable. The judge is a separate model,
`JUDGE_MODEL` (gemma3:12b by default).

**5. The openevals `correctness` judge is disabled with small models.**
It is a valid method, but with small local judges (qwen3:8b and gemma3:12b) it graded
inconsistently: it used its own world knowledge instead of the reference answer, penalised
accurate details that were not in the reference, and returned scores that contradicted its
own reasoning. `final_answer_correct`, which checks only factual agreement with the reference,
gives consistent results. To use `correctness` with a stronger judge, add
`correctness_evaluator` to `EVALUATORS` in `evaluation/final_response.py`.

**6. Reference answers cannot verify every fact in a free-text answer.**
A reference such as "Coldplay is not in our catalog" cannot tell whether extra details in the
answer are true. Checking answers against the tool results in the trace (groundedness) would
cover this; it is a possible next step.

**7. A node that pauses runs twice.**
`interrupt()` stops a node midway; on resume, LangGraph runs that node again from the start.
Recording every node *start* therefore listed `human_input` twice. The trajectory records a
node only when it *finishes* without an interrupt, so it is counted once.

**8. Four examples per evaluation.**
The datasets are small and demonstrate the method rather than measure quality with
statistical confidence. A real evaluation would need many more examples per type of request.

## Known Limitations

- **Identification, not authentication** (see
  [Human-in-the-Loop Verification](#human-in-the-loop-verification)).
- **The supervisor can expose its instructions.** When a sub-agent's reply ends with a
  question (e.g. "Which purchase would you like refunded?"), the supervisor sometimes replies
  with text about its routing instructions instead of a customer answer.
- **The invoice sub-agent can invent policies.** Asked for a refund, it may describe a refund
  process that does not exist in the data.
- **Internal wording can reach the customer**, e.g. a reply mentioning a "subagent".
- **Catalog tools build SQL from strings.** The catalog queries insert the model's arguments
  into the SQL text; the invoice queries are parameterized.
- **In-memory data.** The database is rebuilt from the downloaded script at start-up, and
  memory is lost when the process stops.

## Next Steps

- Single agent with all tools vs the multi-agent system.
- Swarm architecture vs supervisor.
- Groundedness evaluation against the tool results in the trace.
- OpenAI API models with cost measurement.

## Credits

- Based on [Multi-Agent AI System](https://github.com/FareedKhan-dev/Multi-Agent-AI-System)
  by Fareed Khan.
- [Chinook database](https://github.com/lerocha/chinook-database) by Luis Rocha.
- Built with [LangGraph](https://github.com/langchain-ai/langgraph),
  [LangChain](https://github.com/langchain-ai/langchain),
  [LangSmith](https://smith.langchain.com) and
  [openevals](https://github.com/langchain-ai/openevals).
