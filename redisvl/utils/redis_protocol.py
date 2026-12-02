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


def _redis_py_sets_never_decode_on_resp3() -> bool:
    """redis-py 8.1+ sends FT.SEARCH with NEVER_DECODE on every protocol."""
    from redis import __version__ as redis_py_version

    try:
        major, minor = (int(p) for p in redis_py_version.split(".")[:2])
    except ValueError:
        return True
    return (major, minor) >= (8, 1)


def get_search_options(client) -> dict:
    """Options for a hand-built ``execute_command(FT.SEARCH, ...)`` call.

    Search replies can hold binary values such as vectors, so they must not be
    decoded by the connection. redis-py 8.1+ requests that on every protocol;
    older versions only did so on RESP2, so RESP3 is left alone there.
    """
    from redis.client import NEVER_DECODE

    resp3 = get_protocol_version(client) in ["3", 3]
    if resp3 and not _redis_py_sets_never_decode_on_resp3():
        return {}
    return {NEVER_DECODE: True}
