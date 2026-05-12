from pydantic import BaseModel, Field
from typing import Literal
import uuid


class ConceptSource(BaseModel):
    """Source information for a concept."""
    message_id: str
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")  # YYYY-MM-DD
    author: str
    chunk_id: str


class Concept(BaseModel):
    """Concept (fact) extracted from text chunk."""
    concept_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: Literal["statement", "decision", "requirement", "question"]
    content: str = Field(min_length=1)  # One precise sentence
    entities: list[str] = Field(default_factory=list)
    supersedes_entity: list[str] = Field(default_factory=list)  # What this replaces
    source: ConceptSource