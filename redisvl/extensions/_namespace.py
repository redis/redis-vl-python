"""Index prefixes for the extension classes.

Every extension writes its keys as ``<name><separator><id>``, but up to 0.35 its
index was defined over the bare ``<name>``. ``FT.CREATE ... PREFIX`` is a plain
string prefix, so the index of an instance named ``x`` also covered every key of
an instance named ``x10``: searches returned the other instance's documents, and
``clear()`` or ``delete()`` removed them. Ending the prefix with the separator
scopes the index to the instance's own keys. Key names are unchanged.
"""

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

    separator = expected.index.key_separator
    legacy_prefix = str(expected.index.prefix).rstrip(separator)
    if existing.index.prefix != legacy_prefix:
        return False
    existing_dict["index"]["prefix"] = expected.index.prefix
    if existing_dict != expected_dict:
        return False

    warn_legacy_prefix(expected.index.name, legacy_prefix, separator)
    return True


def warn_legacy_prefix(index_name: str, legacy_prefix: str, separator: str) -> None:
    """Warn that an extension index still uses the prefix without a separator."""
    logger.warning(
        f"Index {index_name!r} was created over the prefix {legacy_prefix!r}, "
        f"which also covers the keys of any other index whose name starts with "
        f"{legacy_prefix!r}. New indexes use {legacy_prefix + separator!r}. To "
        "rebuild this one without losing data, drop it while keeping its "
        "documents and construct this object again; see 'Instance names and key "
        "prefixes' in the extensions documentation."
    )
