"""Step 0: short-term memory (per conversation thread) and long-term memory (across threads)."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

in_memory_store = InMemoryStore()   # long-term: user preferences across conversations
checkpointer = MemorySaver()        # short-term: graph state after each step of a thread
