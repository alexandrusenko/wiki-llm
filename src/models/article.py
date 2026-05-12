from pydantic import BaseModel, Field
from typing import Optional
import uuid
from datetime import datetime


class CurrentState(BaseModel):
    """Current state of the article."""
    text: str = Field(min_length=1)
    valid_from: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")  # YYYY-MM-DD
    sources: list[str] = Field(default_factory=list)


class HistoryEntry(BaseModel):
    """Historical state entry."""
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    text: str
    supersedes: list[str] = Field(default_factory=list)


class CrossLink(BaseModel):
    """Cross-reference to another article."""
    slug: str
    title: str
    reason: str  # "semantic similarity" or explicit mention


class ArticleMetadata(BaseModel):
    """Metadata for article."""
    created_at: datetime
    updated_at: datetime
    embedding: list[float] | None = None


class Article(BaseModel):
    """Article (knowledge unit) in the Wiki."""
    article_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    current_state: CurrentState
    history: list[HistoryEntry] = Field(default_factory=list)
    cross_links: list[CrossLink] = Field(default_factory=list)
    metadata: ArticleMetadata