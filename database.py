"""SQLite storage for small, structured facts (not document chunks)."""

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DB_PATH = Path(os.getenv("FACTS_DB", "data/facts.db"))

# These are fictional demo facts. Replace them with facts for your own use case.
DEFAULT_FACTS = [
    ("company_name", "Zorvex Technologies", "organization", "Demo company name"),
    ("support_channel", "#it-helpdesk", "support", "Internal IT support channel"),
    ("office_hours", "Monday to Friday, 9:00 AM to 6:00 PM IST", "operations", "Demo office hours"),
    ("default_currency", "INR", "finance", "Default currency used in demo examples"),
    ("hr_portal", "https://hr.example.local", "hr", "Placeholder HR portal URL"),
]


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create the facts table and insert demo facts only when they are missing."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS company_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_key TEXT NOT NULL UNIQUE,
                fact_value TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT
            )
            """
        )

        connection.executemany(
            """
            INSERT OR IGNORE INTO company_facts
            (fact_key, fact_value, category, description)
            VALUES (?, ?, ?, ?)
            """,
            DEFAULT_FACTS,
        )


def list_facts():
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT fact_key, fact_value, category, description "
            "FROM company_facts ORDER BY category, fact_key"
        ).fetchall()

    return [dict(row) for row in rows]


def add_fact(fact_key, fact_value, category="general", description=""):
    """Add or update one structured fact."""
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO company_facts (fact_key, fact_value, category, description)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(fact_key) DO UPDATE SET
                fact_value = excluded.fact_value,
                category = excluded.category,
                description = excluded.description
            """,
            (fact_key.strip(), fact_value.strip(), category.strip(), description.strip()),
        )


def search_facts(query, top_k=5):
    """Simple token-overlap search over structured fact keys and values."""
    tokens = {
        token.lower()
        for token in query.replace("-", " ").replace("_", " ").split()
        if len(token) > 1
    }

    facts = list_facts()
    scored = []

    for fact in facts:
        searchable = " ".join(
            [fact["fact_key"], fact["fact_value"], fact["category"], fact["description"] or ""]
        ).lower().replace("_", " ")
        score = sum(1 for token in tokens if token in searchable)

        # An exact key match should rank above a loose token match.
        normalized_key = fact["fact_key"].replace("_", " ").lower()
        if normalized_key and normalized_key in query.lower():
            score += 5

        if score:
            scored.append((score, fact))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [fact for _, fact in scored[:top_k]]
