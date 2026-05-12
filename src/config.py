"""Configuration management for Temporal Wiki-Memory System.

Loads and validates configuration from config.yaml using Pydantic models.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DirectoriesConfig(BaseModel):
    """Directory paths configuration."""

    sources: Path = Field(default=Path(".sources"))
    vault_sources: Path = Field(default=Path("vault/sources"))
    vault_articles: Path = Field(default=Path("vault/articles"))


class IngestConfig(BaseModel):
    """Ingest pipeline configuration."""

    poll_interval_seconds: int = Field(default=10, ge=1)
    allowed_extensions: list[str] = Field(
        default=[".txt", ".md", ".eml"]
    )

    @field_validator("allowed_extensions")
    @classmethod
    def _validate_extensions(cls, v: list[str]) -> list[str]:
        for ext in v:
            if not ext.startswith("."):
                raise ValueError(f"Extension must start with dot: {ext}")
        return v


class ChunkingConfig(BaseModel):
    """Text chunking configuration."""

    window_size: int = Field(default=4000, ge=1)
    overlap: int = Field(default=200, ge=0)

    @field_validator("overlap")
    @classmethod
    def _validate_overlap(cls, v: int, info) -> int:
        if "window_size" in info.data and v >= info.data["window_size"]:
            raise ValueError("overlap must be smaller than window_size")
        return v


class EmbeddingConfig(BaseModel):
    """Embedding configuration."""

    provider: Literal["openai"] = Field(default="openai")
    model: str = Field(default="text-embedding-3-small")
    dimensions: int = Field(default=1536, ge=1)

    @field_validator("model")
    @classmethod
    def _validate_model(cls, v: str) -> str:
        if not v or v.isspace():
            raise ValueError("model cannot be empty")
        return v


class ClusteringConfig(BaseModel):
    """Clustering configuration."""

    similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    min_concepts_for_article: int = Field(default=2, ge=1)
    orphan_handling: Literal["store", "discard"] = Field(default="store")


class ArticleEditorConfig(BaseModel):
    """Article editor (LLM) configuration."""

    llm_model: str = Field(default="gpt-4o")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1500, ge=1)

    @field_validator("llm_model")
    @classmethod
    def _validate_llm_model(cls, v: str) -> str:
        if not v or v.isspace():
            raise ValueError("llm_model cannot be empty")
        return v


class CrossLinksConfig(BaseModel):
    """Cross-links configuration."""

    top_k: int = Field(default=5, ge=1)
    link_similarity_threshold: float = Field(default=0.65, ge=0.0, le=1.0)


class StaticCrossLink(BaseModel):
    """Static cross-link configuration."""

    source_slug: str
    target_slug: str
    reason: str = "manual"

    @field_validator("source_slug", "target_slug")
    @classmethod
    def _validate_slug_not_empty(cls, v: str) -> str:
        if not v or v.isspace():
            raise ValueError("Slug cannot be empty or whitespace")
        return v

    @model_validator(mode="after")
    def _validate_no_self_link(self) -> "StaticCrossLink":
        if self.source_slug == self.target_slug:
            raise ValueError("Source and target slugs cannot be the same")
        return self


class StaticLinksConfig(BaseModel):
    """Static cross-links configuration."""

    enabled: bool = True
    links: list[StaticCrossLink] = Field(default_factory=list)

    @model_validator(mode="after")
    def _filter_duplicates(self) -> "StaticLinksConfig":
        seen = set()
        unique_links = []
        for link in self.links:
            key = (link.source_slug, link.target_slug)
            if key not in seen:
                seen.add(key)
                unique_links.append(link)
        self.links = unique_links
        return self


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""

    search_top_k: int = Field(default=5, ge=1)
    acceptance_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    include_crosslinks_in_context: bool = Field(default=True)
    max_history_entries: int = Field(default=2, ge=0)


class AppConfig(BaseModel):
    """Root application configuration."""

    directories: DirectoriesConfig = Field(default_factory=DirectoriesConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    article_editor: ArticleEditorConfig = Field(default_factory=ArticleEditorConfig)
    cross_links: CrossLinksConfig = Field(default_factory=CrossLinksConfig)
    static_links: StaticLinksConfig = Field(default_factory=StaticLinksConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load and validate configuration from YAML file.

    Args:
        config_path: Path to config.yaml. Defaults to project root config.yaml.

    Returns:
        Validated AppConfig instance.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If config validation fails.
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    if raw_config is None:
        raw_config = {}

    return AppConfig(**raw_config)


def resolve_paths(config: AppConfig, base_dir: Path | None = None) -> AppConfig:
    """Resolve relative paths in config to absolute paths.

    Args:
        config: Validated AppConfig instance.
        base_dir: Base directory for relative paths. Defaults to cwd.

    Returns:
        AppConfig with resolved absolute paths.
    """
    if base_dir is None:
        base_dir = Path.cwd()
    else:
        base_dir = base_dir.resolve()

    dirs = config.directories

    config.directories.sources = _resolve_dir(dirs.sources, base_dir)
    config.directories.vault_sources = _resolve_dir(dirs.vault_sources, base_dir)
    config.directories.vault_articles = _resolve_dir(dirs.vault_articles, base_dir)

    return config


def _resolve_dir(path: Path, base_dir: Path) -> Path:
    """Resolve a directory path to absolute, creating if needed."""
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Get the global configuration singleton.

    Loads config from default location if not already loaded.

    Returns:
        Global AppConfig instance.
    """
    global _config
    if _config is None:
        _config = load_config()
        resolve_paths(_config)
    return _config


def reset_config() -> None:
    """Reset the global configuration (for testing)."""
    global _config
    _config = None
