"""The Chinook sample database (a digital music store), built in memory from its SQL script."""
import sqlite3

import requests
from langchain_community.utilities.sql_database import SQLDatabase
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from common.config import CHINOOK_SQL_URL


def get_engine_for_chinook_db():
    """Pull the SQL file, populate an in-memory database, and create an engine."""
    sql_script = requests.get(CHINOOK_SQL_URL, timeout=60).text
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(sql_script)
    return create_engine("sqlite://", creator=lambda: connection, poolclass=StaticPool,
                         connect_args={"check_same_thread": False})


engine = get_engine_for_chinook_db()
db = SQLDatabase(engine)
