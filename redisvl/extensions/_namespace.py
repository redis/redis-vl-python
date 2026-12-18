"""Index prefixes for the extension classes.

Every extension writes its keys as ``<name><separator><id>``, but up to RedisVL
0.35.0 its index was defined over the bare ``<name>``. ``FT.CREATE ... PREFIX``
is a plain string prefix, so the index of an instance named ``x`` also covered
every key of an instance named ``x10``: searches returned the other instance's
documents, and ``clear()`` or ``delete()`` removed them. Ending the prefix with
the separator scopes the index to the instance's own keys. Key names are
unchanged.
"""

from redis.exceptions import RedisError

from redisvl.exceptions import RedisSearchError
from redisvl.index import SearchIndex
from redisvl.redis.connection import normalize_index_definition
from redisvl.schema import IndexSchema
from redisvl.utils.log import get_logger

logger = get_logger(__name__)

KEY_SEPARATOR = ":"


def extension_prefix(name: str, separator: str = KEY_SEPARATOR) -> str:
    """Return the index prefix for an extension named ``name``.

    The prefix ends with exactly one separator, so it covers ``<name>:<id>``
    and not the keys of an instance whose name merely starts with ``name``.
    """
    return f"{name.rstrip(separator)}{separator}"


def _legacy_prefix(schema: IndexSchema) -> str:
    """The prefix an earlier release created for ``schema``: no separator."""
    return str(schema.index.prefix).rstrip(schema.index.key_separator)


def matches_existing_schema(existing: IndexSchema, expected: IndexSchema) -> bool:
    """Compare a live extension index with the schema this instance would create.

    An index created before the prefix gained its separator differs from
    ``expected`` only in that prefix. It still serves this instance, so it
    counts as a match; :func:`warn_if_legacy_index` decides whether to warn.
    """
    existing_dict = existing.to_dict()
    expected_dict = expected.to_dict()
    if existing_dict == expected_dict:
        return True

    if existing.index.prefix != _legacy_prefix(expected):
        return False
    existing_dict["index"]["prefix"] = expected.index.prefix
    return existing_dict == expected_dict


def check_existing_index(index: SearchIndex, kind: str) -> None:
    """Check the live index of an extension against the schema it would create.

    Raises:
        ValueError: If the live index differs in anything but a legacy prefix.
            ``kind`` names the extension in the message, such as
            ``"semantic cache"``.
    """
    existing = SearchIndex.from_existing(index.name, redis_client=index._redis_client)
    if not matches_existing_schema(existing.schema, index.schema):
        raise ValueError(
            f"Existing index {index.name} schema does not match the user provided "
            f"schema for the {kind}. If you wish to overwrite the index schema, "
            "set overwrite=True during initialization."
        )
    warn_if_legacy_index(index, existing.schema.index.prefix)


def warn_if_legacy_index(
    index: SearchIndex, live_prefix: str | list[str] | None = None
) -> None:
    """Warn when a legacy index of ``index`` is likely to overlap another one.

    A legacy index, over the prefix without its separator, only reaches data it
    does not own when other keys start with that prefix. The likely source is
    another index whose name starts with it, such as ``cache_10`` next to
    ``cache_1``, so the warning is limited to that case. Keys of other
    applications under the same prefix are not detected.

    Only the prefix and the list of index names are read, and a failure to read
    either skips the warning rather than failing the caller.

    Args:
        index: The extension's index, whose schema holds the expected prefix.
        live_prefix: The live index's prefix, when the caller has already read
            it. Read from ``FT.INFO`` when omitted.
    """
    legacy_prefix = _legacy_prefix(index.schema)
    try:
        if live_prefix is None:
            live_prefix = normalize_index_definition(index.info())["prefixes"]
        prefixes = [live_prefix] if isinstance(live_prefix, str) else live_prefix
        if list(prefixes) != [legacy_prefix]:
            return
        overlapping = sorted(
            name
            for name in index.listall()
            if name != index.name and name.startswith(legacy_prefix)
        )
    except (RedisSearchError, RedisError) as e:
        logger.debug(f"Could not check index {index.name!r} for overlaps: {e}")
        return
    if not overlapping:
        return
    logger.warning(
        f"Index {index.name!r} was created over the prefix {legacy_prefix!r}, "
        f"so it also covers the keys of {overlapping!r}: this instance can read, "
        f"expire and delete their data. New indexes use "
        f"{index.schema.index.prefix!r}. To rebuild this one without losing "
        "data, drop it while keeping its documents and construct this object "
        "again; see 'Instance names and key prefixes' in the extensions "
        "documentation."
    )
