"""Parser for .eml (email) files."""

import hashlib
import email
from email.policy import default
from pathlib import Path
from datetime import datetime

from .base import BaseParser, Message


class EmlParser(BaseParser):
    """Parser for .eml (RFC 822) email files."""

    def parse(self, file_path: Path) -> list[Message]:
        """Parse a .eml file.

        Uses Python's email.parser to extract email headers and body.
        Extracts: From header (author), Date header, Subject.
        Gets body by walking email and finding text/plain part.

        Args:
            file_path: Path to the .eml file.

        Returns:
            List containing a single Message (one message per .eml file).

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed as an email.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            with open(file_path, "rb") as f:
                msg = email.message_from_binary_file(f, policy=default)
        except Exception as e:
            raise ValueError(f"Failed to parse email file: {e}")

        # Extract headers
        author = self._extract_author(msg)
        date_str = self._extract_date(msg)
        subject = self._extract_subject(msg)
        body = self._extract_body(msg)

        # Generate message_id from content hash
        message_id = self._generate_message_id(msg)

        message = Message(
            message_id=message_id,
            date=date_str,
            author=author,
            subject=subject,
            body=body,
        )

        return [message]

    def _extract_author(self, msg: email.message.Message) -> str:
        """Extract author (From header) from email."""
        from_header = msg.get("From", "")
        # Clean up the author string - remove extra whitespace and extract name/email
        author = from_header.strip()
        # If it's in format "Name <email>", extract just the name
        if "<" in author and ">" in author:
            name_part = author.split("<")[0].strip()
            if name_part:
                author = name_part
        return author

    def _extract_date(self, msg: email.message.Message) -> str:
        """Extract date from email and convert to YYYY-MM-DD format."""
        date_header = msg.get("Date", "")

        if not date_header:
            return self._get_current_date()

        try:
            # Try to parse the date header
            # email.utils.parsedate_to_datetime handles various formats
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(date_header)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            # Fallback: try manual parsing for common formats
            return self._parse_date_header(date_header)

    def _parse_date_header(self, date_header: str) -> str:
        """Manually parse common date header formats."""
        import re

        # Common patterns in email dates
        patterns = [
            (r"(\d{1,2})\s+(\w{3})\s+(\d{4})\s+(\d{2}):(\d{2}):(\d{2})", "%d %b %Y %H:%M:%S"),
            (r"(\d{4})-(\d{2})-(\d{2})", "%Y-%m-%d"),
            (r"(\d{2})/(\d{2})/(\d{4})", "%m/%d/%Y"),
        ]

        for pattern, _fmt in patterns:
            match = re.search(pattern, date_header)
            if match:
                try:
                    # Handle month names
                    if len(match.groups()) >= 2:
                        # Try to parse with known formats
                        month_map = {
                            "Jan": "01", "Feb": "02", "Mar": "03", "Apr": "04",
                            "May": "05", "Jun": "06", "Jul": "07", "Aug": "08",
                            "Sep": "09", "Oct": "10", "Nov": "11", "Dec": "12",
                        }
                        if match.group(2) in month_map:
                            day = match.group(1).zfill(2)
                            month = month_map[match.group(2)]
                            year = match.group(3)
                            return f"{year}-{month}-{day}"
                        elif match.group(2).isdigit():
                            if _fmt == "%Y-%m-%d":
                                year, month, day = match.group(1, 2, 3)
                            else:  # %m/%d/%Y: group(1)=month, group(2)=day, group(3)=year
                                month, day, year = match.group(1, 2, 3)
                            return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                except Exception:
                    continue

        return self._get_current_date()

    def _get_current_date(self) -> str:
        """Get current date as YYYY-MM-DD."""
        return datetime.now().strftime("%Y-%m-%d")

    def _extract_subject(self, msg: email.message.Message) -> str:
        """Extract subject from email."""
        subject = msg.get("Subject", "")
        return subject.strip() or "No Subject"

    def _extract_body(self, msg: email.message.Message) -> str:
        """Extract body text from email.

        Walks through email parts and returns text/plain content.
        """
        if msg.is_multipart():
            # Walk through multipart message
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    try:
                        body = part.get_content()
                        if isinstance(body, str):
                            return body.strip()
                    except Exception:
                        # Fallback to get_payload
                        try:
                            return part.get_payload(decode=True).decode("utf-8", errors="replace").strip()
                        except Exception:
                            continue
            # If no text/plain found, try text/html
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/html":
                    try:
                        body = part.get_content()
                        if isinstance(body, str):
                            return body.strip()
                    except Exception:
                        try:
                            return part.get_payload(decode=True).decode("utf-8", errors="replace").strip()
                        except Exception:
                            continue
        else:
            # Single part message
            try:
                body = msg.get_content()
                if isinstance(body, str):
                    return body.strip()
            except Exception:
                # Fallback
                try:
                    payload = msg.get_payload(decode=True)
                    if payload:
                        return payload.decode("utf-8", errors="replace").strip()
                except Exception:
                    pass

        return ""

    def _generate_message_id(self, msg: email.message.Message) -> str:
        """Generate a unique message ID from email content."""
        # Use Message-ID header if available, otherwise hash the content
        msg_id = msg.get("Message-ID", "")
        if msg_id:
            # Create hash from message ID
            hash_input = msg_id.encode("utf-8")
        else:
            # Hash the entire email content
            hash_input = msg.as_bytes()

        hash_digest = hashlib.sha256(hash_input).hexdigest()
        return hash_digest[:16]