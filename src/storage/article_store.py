import asyncio
import json
import logging
import re
from pathlib import Path

from src.models import Article

logger = logging.getLogger(__name__)

SLUG_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')


class ArticleStore:
    """Article file storage using JSON files."""

    def __init__(self, articles_dir: Path) -> None:
        """Initialize the article store with a directory path."""
        self._articles_dir = articles_dir

    def _validate_slug(self, slug: str) -> None:
        """Validate slug to prevent path traversal attacks."""
        if not SLUG_PATTERN.match(slug):
            raise ValueError(f"Invalid slug: {slug}. Use only a-z, A-Z, 0-9, _, -")

    async def initialize(self) -> None:
        """Create articles directory if it doesn't exist."""
        self._articles_dir.mkdir(parents=True, exist_ok=True)

    async def save(self, article: Article) -> None:
        """Save article to vault/articles/<slug>.json."""
        self._validate_slug(article.slug)
        file_path = self._articles_dir / f"{article.slug}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(article.model_dump(mode="json"), f, indent=2, ensure_ascii=False)

    async def load(self, slug: str) -> Article | None:
        """Load article by slug, return None if not found."""
        self._validate_slug(slug)
        file_path = self._articles_dir / f"{slug}.json"
        if not file_path.exists():
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return Article.model_validate(data)

    async def load_all(self) -> list[Article]:
        """Load all articles from vault/articles/."""
        articles: list[Article] = []
        for file_path in self._articles_dir.glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                article = Article.model_validate(data)
                articles.append(article)
            except Exception as exc:
                logger.warning("Failed to load article from %s: %s", file_path, exc)
                continue
        return articles

    async def delete(self, slug: str) -> bool:
        """Delete article by slug, return True if deleted."""
        self._validate_slug(slug)
        file_path = self._articles_dir / f"{slug}.json"
        if file_path.exists():
            file_path.unlink()
            return True
        return False

    async def exists(self, slug: str) -> bool:
        """Check if article exists."""
        self._validate_slug(slug)
        file_path = self._articles_dir / f"{slug}.json"
        return file_path.exists()

    async def list_slugs(self) -> list[str]:
        """List all article slugs."""
        slugs = []
        for p in self._articles_dir.glob("*.json"):
            slug = p.stem
            try:
                self._validate_slug(slug)
                slugs.append(slug)
            except ValueError:
                logger.warning("Skipping invalid slug in storage: %s", slug)
        return slugs


_article_store: ArticleStore | None = None
_lock = asyncio.Lock()


async def get_article_store(articles_dir: Path | None = None) -> ArticleStore:
    """Get or create the global article store instance."""
    global _article_store
    async with _lock:
        if _article_store is None:
            if articles_dir is None:
                articles_dir = Path("vault/articles")
            _article_store = ArticleStore(articles_dir)
            await _article_store.initialize()
        return _article_store