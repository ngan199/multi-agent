"""
Music catalog agent: a ReAct loop (model node <-> tool node) that answers questions about the
store's catalog using SQL tools.

The assistant node decides whether to call a tool or answer; the tool node runs the tool and
returns the result to the assistant, until no more tools are needed.

Run (from the project root):  python -m agents.catalog_agent
"""
import ast

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agents.state import State
from common.db import db
from common.llm import llm
from common.memory import checkpointer, in_memory_store


# ---------- tools ----------
@tool
def get_albums_by_artist(artist: str):
    """Get albums by an artist."""
    return db.run(
        f"""
        SELECT Album.Title, Artist.Name
        FROM Album
        JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_tracks_by_artist(artist: str):
    """Get songs by an artist (matches artist names containing the given text)."""
    return db.run(
        f"""
        SELECT Track.Name as SongName, Artist.Name as ArtistName
        FROM Album
        LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
        LEFT JOIN Track ON Track.AlbumId = Album.AlbumId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_songs_by_genre(genre: str):
    """
    Fetch songs from the database that match a specific genre.

    Args:
        genre (str): The genre of the songs to fetch.

    Returns:
        list[dict]: A list of songs that match the specified genre.
    """
    genre_ids = db.run(f"SELECT GenreId FROM Genre WHERE Name LIKE '%{genre}%'")
    if not genre_ids:
        return f"No songs found for the genre: {genre}"
    genre_ids = ast.literal_eval(genre_ids)
    genre_id_list = ", ".join(str(gid[0]) for gid in genre_ids)

    songs = db.run(
        f"""
        SELECT Track.Name as SongName, Artist.Name as ArtistName
        FROM Track
        LEFT JOIN Album ON Track.AlbumId = Album.AlbumId
        LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE Track.GenreId IN ({genre_id_list})
        GROUP BY Artist.Name
        LIMIT 8;
        """,
        include_columns=True,
    )
    if not songs:
        return f"No songs found for the genre: {genre}"
    return [{"Song": s["SongName"], "Artist": s["ArtistName"]} for s in ast.literal_eval(songs)]


@tool
def check_for_songs(song_title):
    """Check if a song exists by its name."""
    return db.run(f"SELECT * FROM Track WHERE Name LIKE '%{song_title}%';", include_columns=True)


@tool
def search_genres(keyword: str = ""):
    """
    Find music genres in the catalog.

    - keyword empty -> returns {"genres": [every genre name]}. Use for "give me all genres".
    - keyword = one genre word, e.g. "rock" -> returns {"matches": [genre names containing
      that word]}, e.g. ["Rock", "Rock And Roll"].
    - keyword contained in no genre name, e.g. "indie" -> returns {"matches": [], "all_genres":
      [every genre name]}. The catalog has no genre with that name. Recommend the genres from
      all_genres whose musical style is closest to the requested one (indie -> "Alternative",
      "Alternative & Punk", "Rock"), and tell the customer the requested genre itself is not
      in the catalog.
    """
    all_genres = [row[0] for row in ast.literal_eval(db.run("SELECT Name FROM Genre ORDER BY Name;"))]
    keyword = keyword.strip()
    if not keyword:
        return {"genres": all_genres}
    matches = [g for g in all_genres if keyword.lower() in g.lower()]
    if matches:
        return {"keyword": keyword, "matches": matches}
    return {"keyword": keyword, "matches": [],
            "note": (f"No genre name contains '{keyword}'. Recommend the genres from all_genres "
                     f"closest in musical style, and say '{keyword}' itself is not in the catalog."),
            "all_genres": all_genres}


music_tools = [get_albums_by_artist, get_tracks_by_artist, get_songs_by_genre, check_for_songs,
               search_genres]
llm_with_music_tools = llm.bind_tools(music_tools)
music_tool_node = ToolNode(music_tools)


# ---------- assistant node ----------
def generate_music_assistant_prompt(memory: str = "None") -> str:
    return f"""
    You are a member of the assistant team, your role is specifically focused on helping customers discover and learn about music in our digital catalog.
    If you are unable to find playlists, songs, or albums associated with an artist, it is okay.
    Just inform the customer that the catalog does not have any playlists, songs, or albums associated with that artist.
    You also have context on any saved user preferences, helping you to tailor your response.

    CORE RESPONSIBILITIES:
    - Search and provide accurate information about songs, albums, artists, and playlists
    - Offer relevant recommendations based on customer interests
    - Handle music-related queries with attention to detail
    - Help customers discover new music they might enjoy
    - You are routed only when there are questions related to music catalog; ignore other questions.

    SEARCH GUIDELINES:
    1. Always perform thorough searches before concluding something is unavailable
    2. If exact matches aren't found, try:
       - Checking for alternative spellings
       - Looking for similar artist names
       - Searching by partial matches
       - Checking different versions/remixes
    3. When providing song lists:
       - Include the artist name with each song
       - Mention the album when relevant
       - Note if it's part of any playlists
       - Indicate if there are multiple versions

    Additional context is provided below:

    Prior saved user preferences: {memory}

    Message history is also attached.
    """


def music_assistant(state: State, config: RunnableConfig):
    memory = state.get("loaded_memory") or "None"
    response = llm_with_music_tools.invoke(
        [SystemMessage(generate_music_assistant_prompt(memory))] + state["messages"])
    return {"messages": [response]}


# ---------- edges ----------
def should_continue(state: State, config: RunnableConfig):
    """Tool requested -> run it; otherwise the answer is final."""
    return "continue" if state["messages"][-1].tool_calls else "end"


music_workflow = StateGraph(State)
music_workflow.add_node("music_assistant", music_assistant)
music_workflow.add_node("music_tool_node", music_tool_node)
music_workflow.add_edge(START, "music_assistant")
music_workflow.add_conditional_edges("music_assistant", should_continue,
                                     {"continue": "music_tool_node", "end": END})
music_workflow.add_edge("music_tool_node", "music_assistant")

music_catalog_subagent = music_workflow.compile(name="music_catalog_subagent",
                                                checkpointer=checkpointer, store=in_memory_store)


if __name__ == "__main__":
    import time
    import uuid

    from langchain_core.messages import HumanMessage

    question = ("I don't know exactly my favorite genres of music, I just hear several familiar songs, so it can be bored at time,"
                "can you suggest some popular songs that I can try?")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    t0 = time.time()
    result = music_catalog_subagent.invoke({"messages": [HumanMessage(content=question)]},
                                           config=config)
    for message in result["messages"]:
        message.pretty_print()
    print(f"\n[catalog-agent] {len(result['messages'])} messages in {time.time() - t0:.1f}s")
