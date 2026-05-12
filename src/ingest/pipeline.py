"""Main ingest pipeline for processing source files."""

import asyncio
import logging
from pathlib import Path
from datetime import datetime

from src.config import get_config
from src.db import get_database, SourceFile
from src.ingest.file_handler import FileHandler

logger = logging.getLogger(__name__)


class IngestPipeline:
    """Ingest pipeline for scanning and processing source files."""

    def __init__(self, sources_dir: Path | None = None) -> None:
        """Initialize the ingest pipeline with configuration."""
        self._config = get_config()
        self._sources_dir = sources_dir or self._config.directories.sources
        self._database = get_database()
        self._vault_sources = self._config.directories.vault_sources
        self._allowed_extensions = self._config.ingest.allowed_extensions
        self._poll_interval = self._config.ingest.poll_interval_seconds

    async def scan_sources(self) -> list[Path]:
        """Find new files in the sources directory.

        Scans the sources directory for files with allowed extensions
        that are regular files (not directories).

        Returns:
            List of Path objects for discovered files.
        """
        if not self._sources_dir.exists():
            logger.warning(f"Sources directory does not exist: {self._sources_dir}")
            return []

        discovered_files: list[Path] = []
        for ext in self._allowed_extensions:
            discovered_files.extend(self._sources_dir.glob(f"*{ext}"))

        return [f for f in discovered_files if f.is_file()]

    async def process_file(self, file_path: Path) -> bool:
        """Process a single source file.

        Computes the SHA-256 hash of the file, checks for duplicates
        in the database, and either moves to vault (if new) or deletes
        (if duplicate).

        Args:
            file_path: Path to the file to process.

        Returns:
            True if the file was successfully ingested as new,
            False if it was a duplicate and removed from sources.
        """
        try:
            file_hash = FileHandler.compute_sha256(file_path)
            logger.debug(f"Computed hash for {file_path.name}: {file_hash}")

            existing = await self._database.get_source_file_by_hash(file_hash)
            if existing is not None:
                logger.info(f"Duplicate file detected: {file_path.name} (hash: {file_hash[:16]}...)")
                file_path.unlink()
                logger.debug(f"Removed duplicate from sources: {file_path}")
                return False

            # Step 1: Insert DB record with pending status and empty vault_path
            source_file = SourceFile(
                hash=file_hash,
                original_name=file_path.name,
                vault_path="",
                ingested_at=datetime.now(),
                status="pending",
            )
            source_file_id = await self._database.insert_source_file(source_file)
            logger.debug(f"Created pending DB record for {file_path.name}")

            # Step 2: Move file to vault
            vault_path = FileHandler.move_to_vault(
                source_path=file_path,
                vault_root=self._vault_sources,
                original_name=file_path.name,
            )
            logger.debug(f"Moved file to vault: {vault_path}")

            # Step 3: Update DB record with real vault_path and status="ingested"
            await self._database.update_source_file_vault_path_and_status(
                source_file_id=source_file_id,
                vault_path=str(vault_path),
                status="ingested",
            )
            logger.info(f"Successfully ingested: {file_path.name}")
            return True

        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            return False

    async def run(self) -> None:
        """Run the main ingest loop.

        Continuously scans the sources directory for new files and processes
        them at intervals defined by the poll configuration.
        """
        logger.info("Starting ingest pipeline")
        await self._database.create_tables()

        while True:
            try:
                files = await self.scan_sources()
                if files:
                    logger.info(f"Found {len(files)} files to process")
                    for file_path in files:
                        await self.process_file(file_path)
                else:
                    logger.debug("No new files found in sources")

            except Exception as e:
                logger.error(f"Error in ingest loop: {e}")

            await asyncio.sleep(self._poll_interval)