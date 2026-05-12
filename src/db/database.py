"""SQLite database operations for metadata storage."""

import aiosqlite
from pathlib import Path
from datetime import datetime

from src.db.models import SourceFile, Message


class Database:
    """SQLite database manager for memory vault metadata."""

    def __init__(self, db_path: str | Path = "vault/memory.db") -> None:
        self.db_path = Path(db_path)
        self._connection: aiosqlite.Connection | None = None

    async def get_connection(self) -> aiosqlite.Connection:
        """Get or create database connection."""
        if self._connection is None:
            # Ensure parent directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = await aiosqlite.connect(self.db_path)
            await self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.row_factory = aiosqlite.Row
        return self._connection

    async def close(self) -> None:
        """Close the database connection."""
        if self._connection:
            await self._connection.close()
            self._connection = None

    async def create_tables(self) -> None:
        """Create source_files and messages tables if they don't exist."""
        conn = await self.get_connection()
        await conn.executescript("""
            CREATE TABLE IF NOT EXISTS source_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hash TEXT NOT NULL UNIQUE,
                original_name TEXT NOT NULL,
                vault_path TEXT NOT NULL,
                ingested_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ingested'
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                source_file_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                author TEXT NOT NULL,
                subject TEXT NOT NULL,
                FOREIGN KEY (source_file_id) REFERENCES source_files(id)
            );

            CREATE INDEX IF NOT EXISTS idx_source_files_hash ON source_files(hash);
            CREATE INDEX IF NOT EXISTS idx_messages_source_file_id ON messages(source_file_id);
        """)
        await conn.commit()

    async def insert_source_file(self, source_file: SourceFile) -> int:
        """Insert a new source file and return its ID."""
        conn = await self.get_connection()
        cursor = await conn.execute(
            """
            INSERT INTO source_files (hash, original_name, vault_path, ingested_at, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                source_file.hash,
                source_file.original_name,
                source_file.vault_path,
                source_file.ingested_at.isoformat(),
                source_file.status,
            ),
        )
        await conn.commit()
        return cursor.lastrowid  # type: ignore

    async def get_source_file_by_hash(self, file_hash: str) -> SourceFile | None:
        """Check if a source file with the given hash exists."""
        conn = await self.get_connection()
        cursor = await conn.execute(
            "SELECT * FROM source_files WHERE hash = ?",
            (file_hash,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return SourceFile(
            id=row["id"],
            hash=row["hash"],
            original_name=row["original_name"],
            vault_path=row["vault_path"],
            ingested_at=datetime.fromisoformat(row["ingested_at"]),
            status=row["status"],
        )

    async def insert_message(self, message: Message) -> None:
        """Insert an extracted message."""
        conn = await self.get_connection()
        await conn.execute(
            """
            INSERT OR IGNORE INTO messages (message_id, source_file_id, date, author, subject)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                message.message_id,
                message.source_file_id,
                message.date,
                message.author,
                message.subject,
            ),
        )
        await conn.commit()

    async def update_source_file_status(self, source_file_id: int, status: str) -> None:
        """Update the status of a source file."""
        conn = await self.get_connection()
        await conn.execute(
            "UPDATE source_files SET status = ? WHERE id = ?",
            (status, source_file_id),
        )
        await conn.commit()

    async def update_source_file_vault_path_and_status(
        self, source_file_id: int, vault_path: str, status: str
    ) -> None:
        """Update the vault path and status of a source file."""
        conn = await self.get_connection()
        await conn.execute(
            "UPDATE source_files SET vault_path = ?, status = ? WHERE id = ?",
            (vault_path, status, source_file_id),
        )
        await conn.commit()


# Module-level singleton instance
_database: Database | None = None


def get_database(db_path: str | Path = "vault/memory.db") -> Database:
    """Get or create the singleton Database instance."""
    global _database
    if _database is None:
        _database = Database(db_path)
    else:
        existing_path = _database.db_path
        requested_path = Path(db_path)
        if existing_path != requested_path:
            import warnings
            warnings.warn(
                f"get_database() called with different path: requested={requested_path}, "
                f"existing={existing_path}. Returning existing instance."
            )
    return _database