"""
Long-term memory: each customer's music preferences, kept across conversations.

- load_memory (after verification): reads the customer's profile from the store and puts it in
  the state as loaded_memory, which the music catalog agent receives in its prompt.
- create_memory (after the supervisor): an LLM reads the conversation and the current profile
  and returns the updated profile, which is saved to the store.

Profiles are stored under the namespace ("memory_profile", customer_id), key "user_memory".
"""
from typing import List

from langchain_core.messages import SystemMessage
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from agents.state import SubAgentState
from common.llm import llm

MEMORY_KEY = "user_memory"


def _namespace(customer_id) -> tuple[str, str]:
    """Return the store namespace that holds one customer's profile."""
    return ("memory_profile", str(customer_id))


class UserProfile(BaseModel):
    customer_id: str = Field(description="The customer ID of the customer")
    music_preferences: List[str] = Field(description="The music preferences of the customer")


def format_user_memory(user_data: dict) -> str:
    """Format a stored profile as text for the agents' prompts."""
    profile = user_data["memory"]
    result = ""
    if hasattr(profile, "music_preferences") and profile.music_preferences:
        result += f"Music Preferences: {', '.join(profile.music_preferences)}"
    return result.strip()


def load_memory(state: SubAgentState, store: BaseStore) -> dict:
    """Load the verified customer's saved music preferences into the state."""
    existing_memory = store.get(_namespace(state["customer_id"]), MEMORY_KEY)
    formatted_memory = ""
    if existing_memory and existing_memory.value:
        formatted_memory = format_user_memory(existing_memory.value)
    return {"loaded_memory": formatted_memory}


create_memory_prompt = """You are an expert analyst that is observing a conversation that has taken place between a customer and a customer support assistant. The customer support assistant works for a digital music store, and has utilized a multi-agent team to answer the customer's request.
You are tasked with analyzing the conversation that has taken place between the customer and the customer support assistant, and updating the memory profile associated with the customer. The memory profile may be empty. If it's empty, you should create a new memory profile for the customer.

You specifically care about saving any music interest the customer has shared about themselves, particularly their music preferences to their memory profile.

To help you with this task, I have attached the conversation that has taken place between the customer and the customer support assistant below, as well as the existing memory profile associated with the customer that you should either update or create.

The customer's memory profile should have the following fields:
- customer_id: the customer ID of the customer
- music_preferences: the music preferences of the customer

These are the fields you should keep track of and update in the memory profile. If there has been no new information shared by the customer, you should not update the memory profile. It is completely okay if you do not have new information to update the memory profile with. In that case, just leave the values as they are.

*IMPORTANT INFORMATION BELOW*

The conversation between the customer and the customer support assistant that you should analyze is as follows:
{conversation}

The existing memory profile associated with the customer that you should either update or create based on the conversation is as follows:
{memory_profile}

Ensure your response is an object that has the following fields:
- customer_id: the customer ID of the customer
- music_preferences: the music preferences of the customer

For each key in the object, if there is no new information, do not update the value, just keep the value that is already there. If there is new information, update the value.

Take a deep breath and think carefully before responding.
"""

# function_calling: the default structured-output mode returned malformed values with qwen3:8b.
profile_llm = llm.with_structured_output(UserProfile, method="function_calling")


def create_memory(state: SubAgentState, store: BaseStore) -> dict:
    """Update the customer's saved profile from the conversation."""
    namespace = _namespace(state["customer_id"])
    existing_memory = store.get(namespace, MEMORY_KEY)

    formatted_memory = ""
    if existing_memory and existing_memory.value:
        formatted_memory = (
            f"Music Preferences: {', '.join(existing_memory.value['memory'].music_preferences or [])}"
        )

    prompt = create_memory_prompt.format(conversation=state["messages"],
                                         memory_profile=formatted_memory)
    updated_memory = profile_llm.invoke([SystemMessage(content=prompt)])

    # The model may answer in plain text instead of filling the schema; the parser then returns
    # None. Keep the existing profile in that case rather than overwriting it.
    if updated_memory is None:
        return {}
    store.put(namespace, MEMORY_KEY, {"memory": updated_memory})
    return {}
