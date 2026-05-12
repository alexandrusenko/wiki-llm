"""Parser module for extracting messages from various file formats."""

from pathlib import Path
from typing import Union

from .base import BaseParser, Message
from .txt_parser import TxtParser
from .eml_parser import EmlParser


# Supported file extensions and their parsers
_PARSERS = {
    ".txt": TxtParser(),
    ".md": TxtParser(),
    ".eml": EmlParser(),
}


def parse_file(file_path: Union[str, Path]) -> list[Message]:
    """Parse a file and return a list of messages.

    Automatically detects the file type based on extension and uses
    the appropriate parser.

    Args:
        file_path: Path to the file to parse.

    Returns:
        List of Message objects parsed from the file.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    extension = path.suffix.lower()

    parser = _PARSERS.get(extension)
    if parser is None:
        raise ValueError(f"Unsupported file type: {extension}")

    return parser.parse(path)


__all__ = [
    "parse_file",
    "TxtParser",
    "EmlParser",
    "Message",
    "BaseParser",
]