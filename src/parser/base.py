"""Base parser interface for file parsing."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Message:
    """Represents a parsed message from a file."""
    message_id: str
    date: str  # YYYY-MM-DD format
    author: str
    subject: str
    body: str


class BaseParser(ABC):
    """Abstract base class for file parsers."""

    @abstractmethod
    def parse(self, file_path: Path) -> list[Message]:
        """Parse a file and return a list of messages.

        Args:
            file_path: Path to the file to parse.

        Returns:
            List of Message objects parsed from the file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed.
        """
        pass