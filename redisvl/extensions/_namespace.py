"""Index prefixes for the extension classes.

Every extension writes its keys as ``<name><separator><id>``, but up to RedisVL
0.35.0 its index was defined over the bare ``<name>``. ``FT.CREATE ... PREFIX``
is a plain string prefix, so the index of an instance named ``x`` also covered
every key of an instance named ``x10``: searches returned the other instance's
documents, and ``clear()`` or ``delete()`` removed them. Ending the prefix with
the separator scopes the index to the instance's own keys. Key names are
unchanged.
"""

from typing import TYPE_CHECKING

from redisvl.exceptions import RedisSearchError
from redisvl.redis.connection import normalize_index_definition
from redisvl.schema import IndexSchema
from redisvl.utils.log import get_logger

if TYPE_CHECKING:
    from redisvl.index import SearchIndex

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
    counts as a match, and a warning explains how to rebuild it.
    """
    existing_dict = existing.to_dict()
    expected_dict = expected.to_dict()
    if existing_dict == expected_dict:
        return True

    if existing.index.prefix != _legacy_prefix(expected):
        return False
    existing_dict["index"]["prefix"] = expected.index.prefix
    if existing_dict != expected_dict:
        return False

    warn_legacy_prefix(expected)
    return True


def warn_if_legacy_index(index: "SearchIndex") -> None:
    """Warn when the live index of ``index`` uses the prefix without a separator.

    Only the prefix is read, so a live index that differs in other ways, or one
    whose metadata this credential may not read, never fails the caller.
    """
    try:
        prefixes = normalize_index_definition(index.info())["prefixes"]
    except RedisSearchError as e:
        logger.debug(f"Could not read the prefix of index {index.name!r}: {e}")
        return
    if list(prefixes) == [_legacy_prefix(index.schema)]:
        warn_legacy_prefix(index.schema)


def warn_legacy_prefix(schema: IndexSchema) -> None:
    """Warn that the live index for ``schema`` predates the separator."""
    legacy_prefix = _legacy_prefix(schema)
    logger.warning(
        f"Index {schema.index.name!r} was created over the prefix "
        f"{legacy_prefix!r}, which also covers the keys of any other instance "
        f"whose name or prefix starts with {legacy_prefix!r}. New indexes use "
        f"{schema.index.prefix!r}. To rebuild this one without losing data, "
        "drop it while keeping its documents and construct this object again; "
        "see 'Instance names and key prefixes' in the extensions documentation."
    )
