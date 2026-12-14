"""
Wrapper for redis-py's get_protocol_version to handle edge cases.

This fixes issue #365 where ClusterPipeline objects may not have nodes_manager attribute.
"""

from redis.commands.helpers import get_protocol_version as redis_get_protocol_version


def get_protocol_version(client) -> str | None:
    """
    Safe wrapper for redis-py's get_protocol_version that handles edge cases.

    The main issue is that ClusterPipeline objects may not always have a
    nodes_manager attribute properly set, causing AttributeError.

    Args:
        client: Redis client, pipeline, or cluster pipeline object

    Returns:
        Protocol version string ("2" or "3") or None if unable to determine
    """
    try:
        # Use redis-py's function - it returns None for unknown types
        result = redis_get_protocol_version(client)
        return result
    except AttributeError:
        # This happens when ClusterPipeline doesn't have nodes_manager
        # Return None to let the caller decide what to do
        return None


def get_search_options() -> dict:
    """Options for a hand-built ``execute_command(FT.SEARCH, ...)`` call.

    Search replies can hold binary values such as vectors, so the connection
    must not decode them. The result parsers decode the text fields
    themselves, on every protocol and redis-py version.
    """
    from redis.client import NEVER_DECODE

    return {NEVER_DECODE: True}
