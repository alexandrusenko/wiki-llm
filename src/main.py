"""CLI entry point for the Temporal Wiki-Memory System."""

import argparse
import asyncio
import argparse
from pathlib import Path
from src.config import get_config
from src.llm import get_llm_client
from src.embedding import get_embedding_client
from src.vector_store import get_vector_store
from src.storage import get_article_store
from src.query import QueryEmbedder, ArticleSearcher, ContextBuilder, AnswerGenerator


async def query_command(query: str) -> str:
    """Execute a query and return answer."""
    # Initialize components
    config = get_config()
    llm_client = get_llm_client()
    embedding_client = get_embedding_client()
    vector_store = await get_vector_store(config.directories.vault_articles)
    article_store = await get_article_store(config.directories.vault_articles)

    # Build query pipeline
    query_embedder = QueryEmbedder(embedding_client)
    searcher = ArticleSearcher(vector_store, article_store, query_embedder)
    context_builder = ContextBuilder()
    generator = AnswerGenerator(llm_client)

    # Execute
    results = await searcher.search(query)
    if not results:
        return "Извините, я не нашёл релевантной информации по вашему запросу."

    contexts = [context_builder.build(r) for r in results[:3]]
    answer = await generator.generate(query, contexts)

    return answer


async def ingest_command(sources_dir: Path | str | None = None):
    """Run ingest pipeline."""
    from src.ingest import IngestPipeline

    config = get_config()
    sources = Path(sources_dir) if sources_dir else config.directories.sources
    pipeline = IngestPipeline(sources)
    await pipeline.run()


def main():
    parser = argparse.ArgumentParser(description="Temporal Wiki-Memory System")
    subparsers = parser.add_subparsers(dest="command", required=True)

    query_parser = subparsers.add_parser("query", help="Query the knowledge base")
    query_parser.add_argument("text", help="Query text")

    ingest_parser = subparsers.add_parser("ingest", help="Run ingest pipeline")
    ingest_parser.add_argument("--sources", help="Sources directory")

    args = parser.parse_args()

    if args.command == "query":
        answer = asyncio.run(query_command(args.text))
        print(answer)
    elif args.command == "ingest":
        asyncio.run(ingest_command(args.sources))


if __name__ == "__main__":
    main()