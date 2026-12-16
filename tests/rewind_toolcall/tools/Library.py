"""A tiny scenario tool server for tests, written in the same shape as the EnvFactory ones."""

from pydantic import BaseModel
from typing import Dict, List, Optional
from mcp.server.fastmcp import FastMCP


class Scenario(BaseModel):
    books: Dict[str, dict] = {}
    loans: List[str] = []
    notes: List[str] = []


class LibraryAPI:
    def __init__(self):
        self.books, self.loans, self.notes = {}, [], []

    def load_scenario(self, scenario: dict) -> None:
        data = Scenario(**scenario)
        self.books, self.loans, self.notes = data.books, data.loans, data.notes

    def save_scenario(self) -> dict:
        return {"books": self.books, "loans": self.loans, "notes": self.notes}


mcp = FastMCP(name="Library")
api = LibraryAPI()


@mcp.tool()
def load_scenario(scenario: dict) -> str:
    """Load state."""
    api.load_scenario(scenario)
    return "ok"


@mcp.tool()
def save_scenario() -> dict:
    """Save state."""
    return api.save_scenario()


@mcp.tool()
def search_books(title: str, limit: int = 5) -> dict:
    """Find books whose title contains the text.

    Args:
        title (str): Part of a title.
        limit (int): Maximum results. [Optional]
    """
    found = [book_id for book_id, book in api.books.items() if title.lower() in book["title"].lower()]
    return {"ids": found[:limit]}


@mcp.tool()
def get_book(book_id: str) -> dict:
    """Read one book record."""
    return api.books[book_id]


@mcp.tool()
def reserve_book(book_id: str) -> dict:
    """Reserve a book."""
    if book_id not in api.books:
        raise KeyError(book_id)
    api.loans.append(book_id)
    return {"reserved": book_id, "loan_count": len(api.loans)}


@mcp.tool()
def add_note(text: str, tag: Optional[str] = None) -> dict:
    """Save a note."""
    api.notes.append(text)
    return {"notes": len(api.notes)}
