"""Pydantic models for database entities."""

from pydantic import BaseModel
from datetime import datetime


class SourceFile(BaseModel):
    """Source file metadata model."""
    id: int | None = None
    hash: str  # SHA-256
    original_name: str
    vault_path: str
    ingested_at: datetime
    status: str = "ingested"  # "ingested" or "processed"


class Message(BaseModel):
    """Message extracted from source file."""
    message_id: str
    source_file_id: int
    date: str  # YYYY-MM-DD
    author: str
    subject: str