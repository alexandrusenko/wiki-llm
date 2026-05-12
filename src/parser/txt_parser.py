"""Parser for .txt and .md files."""

import hashlib
import re
from datetime import datetime
from pathlib import Path

from .base import BaseParser, Message


class TxtParser(BaseParser):
    """Parser for plain text and markdown files."""

    # Delimiter patterns that indicate multiple messages in a single file
    DELIMITER_PATTERNS = [
        r"^---$",           # Markdown horizontal rule
        r"\n\nДата:",       # Russian "Date:" prefix
        r"\nDate:",         # English "Date:" prefix
    ]

    # Date patterns to extract from content
    DATE_PATTERNS = [
        (r"(\d{4}-\d{2}-\d{2})", "%Y-%m-%d"),           # 2024-01-15
        (r"(\d{2}\.\d{2}\.\d{4})", "%d.%m.%Y"),         # 15.01.2024
        (r"(\d{4}/\d{2}/\d{2})", "%Y/%m/%d"),           # 2024/01/15
    ]

    def parse(self, file_path: Path) -> list[Message]:
        """Parse a .txt or .md file.

        Reads the entire file as text. If the file contains delimiters
        (---, "Дата:", or "Date:"), splits into multiple messages.
        Otherwise, treats the entire file as a single message.

        Args:
            file_path: Path to the .txt or .md file.

        Returns:
            List of Message objects.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        content = file_path.read_text(encoding="utf-8")

        # Try to split by delimiters
        message_blocks = self._split_by_delimiters(content)

        messages = []
        for index, block in enumerate(message_blocks):
            message = self._parse_block(block, index, file_path)
            messages.append(message)

        return messages

    def _split_by_delimiters(self, content: str) -> list[str]:
        """Split content into message blocks based on delimiters."""
        # Check if any delimiter pattern exists in content
        has_delimiter = False
        for pattern in self.DELIMITER_PATTERNS:
            if re.search(pattern, content, re.MULTILINE):
                has_delimiter = True
                break

        if not has_delimiter:
            return [content]

        # Split by delimiters
        # Use a pattern that matches any of the delimiters
        delimiter_pattern = "|".join(self.DELIMITER_PATTERNS)
        parts = re.split(delimiter_pattern, content, flags=re.MULTILINE)

        # Filter out empty blocks
        blocks = [block.strip() for block in parts if block.strip()]

        return blocks if blocks else [content]

    def _parse_block(self, block: str, index: int, file_path: Path) -> Message:
        """Parse a single message block."""
        lines = block.split("\n")

        # Extract date from first line if it matches a date pattern
        date_str = self._extract_date(lines, file_path)

        # Use first non-empty line as subject if present
        subject = ""
        body_start = 0
        for i, line in enumerate(lines):
            if line.strip():
                # Check if first line looks like a title/subject
                if i == 0 and not re.match(r"^\d{4}-\d{2}-\d{2}", line.strip()):
                    subject = line.strip()
                    body_start = i + 1
                    break

        # Body is everything from body_start onwards
        body = "\n".join(lines[body_start:]).strip()
        if not body:
            body = block  # Fallback to full block if no clear body

        # Generate message_id from content hash + index
        message_id = self._generate_message_id(block, index)

        return Message(
            message_id=message_id,
            date=date_str,
            author="",  # No author in txt/md files
            subject=subject or "Untitled",
            body=body,
        )

    def _extract_date(self, lines: list[str], file_path: Path) -> str:
        """Extract date from lines or fall back to file mtime."""
        if not lines:
            return self._get_file_mtime(file_path)

        first_line = lines[0].strip()

        for pattern, _fmt in self.DATE_PATTERNS:
            match = re.search(pattern, first_line)
            if match:
                date_str = match.group(1)
                try:
                    # Try to parse and reformat to YYYY-MM-DD
                    for _p, fmt in self.DATE_PATTERNS:
                        try:
                            parsed = datetime.strptime(date_str, fmt)
                            return parsed.strftime("%Y-%m-%d")
                        except ValueError:
                            continue
                    return date_str  # Return as-is if parsing fails
                except Exception:
                    continue

        # Fall back to file modification time
        return self._get_file_mtime(file_path)

    def _get_file_mtime(self, file_path: Path) -> str:
        """Get file modification time as YYYY-MM-DD."""
        mtime = file_path.stat().st_mtime
        dt = datetime.fromtimestamp(mtime)
        return dt.strftime("%Y-%m-%d")

    def _generate_message_id(self, content: str, index: int) -> str:
        """Generate a unique message ID from content hash and index."""
        hash_input = f"{content}{index}".encode("utf-8")
        hash_digest = hashlib.sha256(hash_input).hexdigest()
        return hash_digest[:16]