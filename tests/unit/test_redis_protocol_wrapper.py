"""
Unit tests for the redis_protocol wrapper.
"""

from unittest.mock import Mock

import pytest
from redis.cluster import ClusterPipeline

from redisvl.utils.redis_protocol import get_protocol_version, get_search_options


def test_get_protocol_version_handles_missing_nodes_manager():
    """
    Test that get_protocol_version returns None when ClusterPipeline
    lacks nodes_manager attribute (issue #365).
    """
    # Create a mock ClusterPipeline without nodes_manager
    mock_pipeline = Mock(spec=ClusterPipeline)
    # Ensure nodes_manager doesn't exist
    if hasattr(mock_pipeline, "nodes_manager"):
        delattr(mock_pipeline, "nodes_manager")

    # Should return None without raising AttributeError
    result = get_protocol_version(mock_pipeline)
    assert result is None


def test_get_protocol_version_with_valid_nodes_manager():
    """
    Test that get_protocol_version works correctly when nodes_manager exists.
    """
    # Create a mock ClusterPipeline with nodes_manager
    mock_pipeline = Mock(spec=ClusterPipeline)
    mock_pipeline.nodes_manager = Mock()
    mock_pipeline.nodes_manager.connection_kwargs = {"protocol": "3"}

    # Should return the protocol version
    result = get_protocol_version(mock_pipeline)
    assert result == "3"


def test_get_protocol_version_with_none_client():
    """
    Test that get_protocol_version handles None input gracefully.
    """
    result = get_protocol_version(None)
    assert result is None


def test_get_search_options_never_decodes():
    """
    Hand-built FT.SEARCH calls always ask the connection for raw bytes,
    whatever the protocol, so vector values survive decode_responses=True.
    """
    from redis.client import NEVER_DECODE

    assert get_search_options() == {NEVER_DECODE: True}
