"""File operations for the ingest pipeline."""

import hashlib
import shutil
from pathlib import Path
from datetime import datetime


class FileHandler:
    """Handler for file operations in the ingest pipeline."""

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute SHA-256 hash of a file.

        Args:
            file_path: Path to the file to hash.

        Returns:
            Hexadecimal string representation of the SHA-256 hash.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()

    @staticmethod
    def move_to_vault(source_path: Path, vault_root: Path, original_name: str) -> Path:
        """Move a file to the vault sources directory organized by year/month.

        Creates the destination directory if it doesn't exist and moves the file
        preserving its original name.

        Args:
            source_path: Path to the source file to move.
            vault_root: Root directory of the vault (e.g., vault/sources).
            original_name: Original filename to use in the destination.

        Returns:
            Path to the moved file in the vault.

        Raises:
            FileNotFoundError: If the source file does not exist.
        """
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        now = datetime.now()
        year_folder = now.strftime("%Y")
        month_folder = now.strftime("%m")

        destination_dir = vault_root / year_folder / month_folder
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination_path = destination_dir / original_name
        shutil.move(str(source_path), str(destination_path))
        return destination_path