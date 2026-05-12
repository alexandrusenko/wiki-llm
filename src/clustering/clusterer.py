"""Concept clustering for mapping concepts to articles."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.models import Concept
from src.vector_store import VectorStore
from src.embedding import EmbeddingClient
from src.config import get_config

logger = logging.getLogger(__name__)


@dataclass
class ClusterResult:
    """Result of clustering operation."""
    article_id: str | None  # None for new clusters
    concepts: list[Concept]
    is_new_article: bool


class Clusterer:
    """Cluster concepts to existing articles or create new clusters."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_client: EmbeddingClient,
        similarity_threshold: float | None = None,
        min_concepts_for_article: int | None = None,
        orphan_handling: str | None = None
    ) -> None:
        """Initialize the clusterer.

        Args:
            vector_store: Vector store for article embeddings.
            embedding_client: Client for generating concept embeddings.
            similarity_threshold: Minimum similarity to bind to existing article.
                                 Defaults to config value.
            min_concepts_for_article: Minimum concepts needed to create new article.
                                       Defaults to config value.
            orphan_handling: How to handle orphans ("store" or "discard").
                             Defaults to config value.
        """
        config = get_config()
        self._vector_store = vector_store
        self._embedding_client = embedding_client
        self._similarity_threshold = similarity_threshold if similarity_threshold is not None else config.clustering.similarity_threshold
        self._min_concepts_for_article = min_concepts_for_article if min_concepts_for_article is not None else config.clustering.min_concepts_for_article
        self._orphan_handling = orphan_handling if orphan_handling is not None else config.clustering.orphan_handling

    async def cluster_concept(self, concept: Concept) -> ClusterResult:
        """Map a concept to existing article or create new cluster.

        Args:
            concept: Concept to cluster.

        Returns:
            ClusterResult with article_id, concepts, and is_new_article flag.
        """
        # Get embedding of concept.content
        embedding = await self._embedding_client.embed(concept.content)

        # Search vector store for similar articles (top_k=1)
        search_results = await self._vector_store.search(
            query_embedding=embedding,
            top_k=1,
            threshold=self._similarity_threshold
        )

        # If similarity >= threshold: bind to existing article
        # Else: create new cluster (is_new_article=True)
        if search_results:
            return ClusterResult(
                article_id=search_results[0]["article_id"],
                concepts=[concept],
                is_new_article=False
            )
        else:
            return ClusterResult(
                article_id=None,
                concepts=[concept],
                is_new_article=True
            )

    async def cluster_batch(self, concepts: list[Concept]) -> list[ClusterResult]:
        """Cluster multiple concepts.

        Args:
            concepts: List of concepts to cluster.

        Returns:
            List of ClusterResult for each concept.
        """
        results: list[ClusterResult] = []

        for concept in concepts:
            result = await self.cluster_concept(concept)
            results.append(result)

        return results

    def finalize_clusters(self, clusters: list[ClusterResult]) -> list[ClusterResult]:
        """Post-process clusters.

        If cluster has < min_concepts_for_article concepts and orphan_handling="store"
        → mark as orphan (article_id=None, is_new_article=False)
        If cluster has >= min_concepts_for_article → ready for new article

        Args:
            clusters: List of cluster results to finalize.

        Returns:
            Finalized list of ClusterResult.
        """
        # Group clusters by article_id
        article_groups: dict[str | None, list[ClusterResult]] = {}
        for cluster in clusters:
            key = cluster.article_id
            if key not in article_groups:
                article_groups[key] = []
            article_groups[key].append(cluster)

        finalized: list[ClusterResult] = []

        for article_id, group in article_groups.items():
            # Count total concepts in this group
            total_concepts = sum(len(c.concepts) for c in group)

            if article_id is None:
                # New article cluster - check if enough concepts
                if total_concepts >= self._min_concepts_for_article:
                    # Merge all concepts into one result
                    all_concepts = []
                    for c in group:
                        all_concepts.extend(c.concepts)
                    finalized.append(ClusterResult(
                        article_id=None,
                        concepts=all_concepts,
                        is_new_article=True
                    ))
                elif self._orphan_handling == "store":
                    # Mark as orphan
                    all_concepts = []
                    for c in group:
                        all_concepts.extend(c.concepts)
                    finalized.append(ClusterResult(
                        article_id=None,
                        concepts=all_concepts,
                        is_new_article=False
                    ))
                else:
                    # orphan_handling == "discard" - skip this cluster
                    logger.warning("Discarded %d orphan concepts (below min_concepts_for_article=%d)", total_concepts, self._min_concepts_for_article)
            else:
                # Existing article - keep as is
                for c in group:
                    finalized.append(c)

        return finalized