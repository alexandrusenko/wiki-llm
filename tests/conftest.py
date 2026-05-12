import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_config():
    """Mock config for tests."""
    config = MagicMock()
    config.chunking.window_size = 100
    config.chunking.overlap = 20
    config.clustering.similarity_threshold = 0.75
    config.clustering.min_concepts_for_article = 2
    config.clustering.orphan_handling = "store"
    config.retrieval.max_history_entries = 2
    config.retrieval.include_crosslinks_in_context = True
    return config


@pytest.fixture(autouse=True)
def patch_config(mock_config):
    """Auto-patch get_config for all tests."""
    with patch('src.config.get_config', return_value=mock_config):
        yield