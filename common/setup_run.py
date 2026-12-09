"""
Step 0: setup check.

Loads the model, the Chinook database and both memories, then proves the model can call a
tool. Run (from the project root):  python -m common.setup_run
"""
import os
import time

from langchain_core.tools import tool

from common.config import LLM_BASE_URL, LLM_MODEL, LLM_THINKING
from common.db import db
from common.llm import llm
from common.memory import checkpointer, in_memory_store

print(f"[llm] model={LLM_MODEL} endpoint={LLM_BASE_URL} thinking={LLM_THINKING}")
print(f"[langsmith] tracing={os.getenv('LANGSMITH_TRACING', 'false')} "
      f"project={os.getenv('LANGSMITH_PROJECT', '-')} key_set={bool(os.getenv('LANGSMITH_API_KEY'))}")

print(f"[db] dialect={db.dialect} tables={len(db.get_usable_table_names())}")
print(f"[db] {db.get_usable_table_names()}")
print(f"[db] sample: {db.run('SELECT Name FROM Artist LIMIT 3;')}")

print(f"[memory] short-term={type(checkpointer).__name__} long-term={type(in_memory_store).__name__}")


@tool
def get_albums_by_artist(artist: str) -> str:
    """Get albums by an artist."""
    return db.run(f"SELECT Album.Title FROM Album JOIN Artist ON Album.ArtistId = Artist.ArtistId "
                  f"WHERE Artist.Name LIKE '%{artist}%' LIMIT 3;")


t0 = time.time()
reply = llm.bind_tools([get_albums_by_artist]).invoke("Which albums does AC/DC have?")
print(f"[tool-call] {reply.tool_calls}  ({time.time() - t0:.1f}s)")
print(f"[tool-call] text={reply.content!r}")
print("Step 0 OK" if reply.tool_calls else "Step 0: model did not call the tool")
