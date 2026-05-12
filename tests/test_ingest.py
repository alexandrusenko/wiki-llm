"""Tests for the ingest pipeline."""

import tempfile
from pathlib import Path

import pytest

from src.ingest.file_handler import FileHandler


class TestComputeSHA256:
    """Test suite for compute_sha256 method."""

    def test_compute_sha256_returns_hex_string(self, tmp_path: Path) -> None:
        """Test that hash is returned as hexadecimal string."""
        test_file = tmp_path / "test.txt"
        test_file.write_bytes(b"hello world")

        result = FileHandler.compute_sha256(test_file)

        assert isinstance(result, str)
        assert len(result) == 64  # SHA-256 produces 64 hex characters
        assert all(c in "0123456789abcdef" for c in result)

    def test_compute_sha256_same_content_same_hash(self, tmp_path: Path) -> None:
        """Test that identical content produces identical hashes."""
        test_file = tmp_path / "test.txt"
        test_file.write_bytes(b"identical content")

        hash1 = FileHandler.compute_sha256(test_file)
        hash2 = FileHandler.compute_sha256(test_file)

        assert hash1 == hash2

    def test_compute_sha256_different_content_different_hash(self, tmp_path: Path) -> None:
        """Test that different content produces different hashes."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_bytes(b"content one")
        file2.write_bytes(b"content two")

        hash1 = FileHandler.compute_sha256(file1)
        hash2 = FileHandler.compute_sha256(file2)

        assert hash1 != hash2

    def test_compute_sha256_empty_file(self, tmp_path: Path) -> None:
        """Test SHA-256 of empty file."""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_bytes(b"")

        result = FileHandler.compute_sha256(empty_file)

        # SHA-256 of empty string is well-known
        expected = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        assert result == expected

    def test_compute_sha256_nonexistent_file_raises(self) -> None:
        """Test that FileNotFoundError is raised for missing file."""
        nonexistent = Path("nonexistent_file_12345.txt")

        with pytest.raises(FileNotFoundError) as exc_info:
            FileHandler.compute_sha256(nonexistent)

        assert "not found" in str(exc_info.value).lower()


class TestMoveToVault:
    """Test suite for move_to_vault method."""

    def test_move_to_vault_creates_year_month_structure(self, tmp_path: Path) -> None:
        """Test that file is moved to vault/sources/YYYY/MM/ structure."""
        vault_root = tmp_path / "vault" / "sources"
        source_dir = tmp_path / "incoming"
        source_dir.mkdir()
        source_file = source_dir / "document.txt"
        source_file.write_text("test content")

        result = FileHandler.move_to_vault(source_file, vault_root, "document.txt")

        assert result.parent.name in [str(i).zfill(2) for i in range(1, 13)]  # month
        assert result.parent.parent.name.isdigit()
        assert len(result.parent.parent.name) == 4  # year
        assert result.name == "document.txt"
        assert not source_file.exists()  # file was moved

    def test_move_to_vault_preserves_filename(self, tmp_path: Path) -> None:
        """Test that original filename is preserved in vault."""
        vault_root = tmp_path / "vault" / "sources"
        source_dir = tmp_path / "incoming"
        source_dir.mkdir()
        source_file = source_dir / "my_report.pdf"
        source_file.write_bytes(b"pdf content")

        result = FileHandler.move_to_vault(source_file, vault_root, "my_report.pdf")

        assert result.name == "my_report.pdf"

    def test_move_to_vault_raises_if_source_missing(self, tmp_path: Path) -> None:
        """Test that FileNotFoundError is raised if source file doesn't exist."""
        vault_root = tmp_path / "vault"
        nonexistent = tmp_path / "missing.txt"

        with pytest.raises(FileNotFoundError) as exc_info:
            FileHandler.move_to_vault(nonexistent, vault_root, "missing.txt")

        assert "Source file not found" in str(exc_info.value)

    def test_move_to_vault_overwrites_existing(self, tmp_path: Path) -> None:
        """Test that existing file in vault is overwritten."""
        vault_root = tmp_path / "vault" / "sources"
        source_dir = tmp_path / "incoming"
        source_dir.mkdir()
        source_file = source_dir / "doc.txt"
        source_file.write_text("new content")

        # Move first time
        result1 = FileHandler.move_to_vault(source_file, vault_root, "doc.txt")
        assert result1.exists()

        # Recreate source and move again
        source_file.write_text("updated content")
        result2 = FileHandler.move_to_vault(source_file, vault_root, "doc.txt")

        assert result2.exists()
        assert result2.read_text() == "updated content"


class TestDuplicateDetection:
    """Test suite for duplicate file detection."""

    def test_duplicate_detection_same_content(self, tmp_path: Path) -> None:
        """Test that files with identical content have same hash."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_bytes(b"identical content here")
        file2.write_bytes(b"identical content here")

        hash1 = FileHandler.compute_sha256(file1)
        hash2 = FileHandler.compute_sha256(file2)

        assert hash1 == hash2  # Duplicate detected by matching hashes

    def test_duplicate_detection_different_content(self, tmp_path: Path) -> None:
        """Test that files with different content have different hashes."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_bytes(b"first file content")
        file2.write_bytes(b"second file content")

        hash1 = FileHandler.compute_sha256(file1)
        hash2 = FileHandler.compute_sha256(file2)

        assert hash1 != hash2  # Not duplicates

    def test_duplicate_detection_whitespace_difference(self, tmp_path: Path) -> None:
        """Test that whitespace differences are detected."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_bytes(b"content\n")
        file2.write_bytes(b"content ")  # trailing space

        hash1 = FileHandler.compute_sha256(file1)
        hash2 = FileHandler.compute_sha256(file2)

        assert hash1 != hash2

    def test_duplicate_detection_case_difference(self, tmp_path: Path) -> None:
        """Test that case differences are detected."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_bytes(b"Hello World")
        file2.write_bytes(b"hello world")

        hash1 = FileHandler.compute_sha256(file1)
        hash2 = FileHandler.compute_sha256(file2)

        assert hash1 != hash2