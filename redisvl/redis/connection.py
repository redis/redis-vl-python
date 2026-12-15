import functools
import inspect
import os
from collections.abc import Mapping
from typing import Any, TypeVar, overload
from urllib.parse import parse_qs, unquote, unquote_plus, urlparse
from warnings import warn

from redis import Redis, RedisCluster
from redis.asyncio import ConnectionPool as AsyncConnectionPool
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.asyncio.connection import AbstractConnection as AsyncAbstractConnection
from redis.asyncio.connection import Connection as AsyncConnection
from redis.asyncio.connection import SSLConnection as AsyncSSLConnection
from redis.asyncio.connection import (
    UnixDomainSocketConnection as AsyncUnixDomainSocketConnection,
)
from redis.asyncio.retry import Retry as AsyncRetry
from redis.asyncio.sentinel import Sentinel as AsyncSentinel
from redis.connection import SSLConnection, UnixDomainSocketConnection
from redis.exceptions import ResponseError
from redis.retry import Retry
from redis.sentinel import Sentinel, SentinelConnectionPool
from redis.utils import compare_versions

try:
    # redis-py 7.2+ identifies connections through DriverInfo, which 8.1
    # prefers to the lib_name keyword it deprecates.
    from redis.driver_info import DriverInfo
except ImportError:  # pragma: no cover - older redis-py
    DriverInfo = None  # type: ignore[assignment,misc]

from redisvl import __version__
from redisvl.redis.constants import (
    REDIS_URL_ENV_VAR,
    SVS_MIN_REDIS_VERSION,
    SVS_MIN_SEARCH_VERSION,
)
from redisvl.redis.utils import convert_bytes, is_cluster_url, make_dict
from redisvl.types import AsyncRedisClient, SyncRedisClient
from redisvl.utils.log import get_logger

logger = get_logger(__name__)


# Old spellings and their current equivalents. Kept as tables so **kwargs
# cannot swallow one in silence: a caller who passes an old name is told the
# current one, rather than having it ignored or forwarded to redis-py as an
# unexpected argument.
#
# One table per entry point, so a caller is only told about keywords its own
# door ever accepted. Add a new entry to the table for the door that used to
# accept it: _REMOVED_INDEX_KWARGS for the SearchIndex and AsyncSearchIndex
# constructors and their from_existing, _REMOVED_FACTORY_KWARGS for the
# RedisConnectionFactory.get_*_connection functions. A keyword both doors
# accepted belongs in both. Entries are safe to drop once no supported
# caller still passes them; until then they cost nothing.
_REMOVED_INDEX_KWARGS = {
    "connection_args": "connection_kwargs",
    "redis_kwargs": "connection_kwargs",
    "_owns_redis_client": "owns_client",
}

_REMOVED_FACTORY_KWARGS = {"url": "redis_url"}


def _reject_removed_kwargs(
    kwargs: Mapping[str, Any], removed: Mapping[str, str]
) -> None:
    """Raise if a caller passed a keyword that no longer exists.

    The message names the keyword and its replacement only. Connection
    keywords carry passwords, so echoing a rejected value would put a live
    credential into an exception string and from there into logs.

    It says "not a supported keyword" rather than "no longer supported"
    because even within one table a name need not have been accepted
    everywhere: ``url`` reached the two async factories but never
    ``get_redis_connection``.

    Args:
        kwargs: The caller's leftover keyword arguments.
        removed: The table for this entry point, either
            ``_REMOVED_INDEX_KWARGS`` or ``_REMOVED_FACTORY_KWARGS``.
    """
    for name, replacement in removed.items():
        if name in kwargs:
            raise TypeError(f"{name} is not a supported keyword; use {replacement}")


def _split_from_existing_kwargs(
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split ``from_existing`` kwargs into constructor and connection halves.

    Consumes ``kwargs`` in place. ``connection_kwargs`` is merged flat into
    the connection half, so a caller may either nest or spread it. Removed
    keywords are rejected first, so a stale spelling fails here rather than
    reaching redis-py as an unexpected argument.
    """
    _reject_removed_kwargs(kwargs, _REMOVED_INDEX_KWARGS)

    init_kwargs: dict[str, Any] = {}
    connection_kwargs: dict[str, Any] = {}

    for key in ("validate_on_load", "lib_name", "owns_client"):
        if key in kwargs:
            init_kwargs[key] = kwargs.pop(key)

    for key in list(kwargs):
        if key.startswith("_"):
            init_kwargs[key] = kwargs.pop(key)

    nested_kwargs = kwargs.pop("connection_kwargs", None)
    if nested_kwargs is not None:
        connection_kwargs.update(nested_kwargs)

    connection_kwargs.update(kwargs)
    return init_kwargs, connection_kwargs


def _pop_url_query_param(url: str, name: str) -> tuple[str, str | None]:
    """Remove every ``name`` parameter from ``url``'s query string.

    Returns the URL without it and the value redis-py would have read: the
    first one, decoded as ``parse_qs`` decodes it, or ``None`` when absent.
    The rest of the URL, including any fragment, is kept as written:
    rebuilding it with urlunparse would turn ``unix:///path`` into
    ``unix:/path``, which the sync client rejects.
    """
    # The fragment comes off first, so that nothing in it is read as a
    # query parameter.
    rest, has_fragment, fragment = url.partition("#")
    base, has_query, query = rest.partition("?")
    params = query.split("&") if has_query else []
    kept: list[str] = []
    value: str | None = None
    for param in params:
        key, _, raw = param.partition("=")
        # Decode as parse_qs does, so redis-py sees the same parameters.
        if unquote_plus(key) != name:
            kept.append(param)
        elif value is None:
            value = unquote_plus(raw)
    if len(kept) == len(params):
        return url, None
    cleaned = f"{base}?{'&'.join(kept)}" if kept else base
    return cleaned + has_fragment + fragment, value


def _strip_cluster_from_url_and_kwargs(
    url: str, **kwargs
) -> tuple[str, dict[str, Any]]:
    """Remove 'cluster' parameter from URL query string and kwargs.

    Only RedisVL reads 'cluster', to choose a cluster client; redis-py's
    Redis, AsyncRedis and AsyncRedisCluster reject it. The rest of the URL,
    including any fragment, is kept as written: rebuilding it with urlunparse
    would turn ``unix:///path`` into ``unix:/path``, which the sync client
    rejects.

    Args:
        url: Redis URL that might contain cluster parameter
        **kwargs: Keyword arguments that might contain cluster parameter

    Returns:
        Tuple of (cleaned_url, cleaned_kwargs)
    """
    cleaned_url, _ = _pop_url_query_param(url, "cluster")

    # Remove 'cluster' from kwargs if present
    cleaned_kwargs = kwargs.copy()
    cleaned_kwargs.pop("cluster", None)

    return cleaned_url, cleaned_kwargs


def is_version_gte(version1: str, version2: str) -> bool:
    """
    Check if version1 >= version2.

    Parameters:
        version1 (str): The first version string (e.g., "7.2.4").
        version2 (str): The second version string (e.g., "6.2.1").

    Returns:
        bool: True if version1 >= version2, False otherwise.
    """
    # compare_versions pads missing trailing parts with zeros, so "8.2"
    # equals "8.2.0". It returns -1 when version1 is greater and 0 when equal.
    return compare_versions(version1, version2) <= 0


def unpack_redis_modules(module_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Unpack a list of Redis modules pulled from the MODULES LIST command."""
    return {module["name"]: module["ver"] for module in module_list}


def supports_svs(client: SyncRedisClient) -> bool:
    """Check if Redis server supports SVS-VAMANA.

    Args:
        client: Sync Redis client instance

    Returns:
        True if SVS-VAMANA is supported, False otherwise
    """
    info = client.info("server")  # type: ignore[union-attr]
    redis_version = info.get("redis_version", "0.0.0")  # type: ignore[union-attr]

    modules = RedisConnectionFactory.get_modules(client)
    search_ver = modules.get("search", 0)
    searchlight_ver = modules.get("searchlight", 0)

    # Check if SVS-VAMANA requirements are met
    redis_ok = is_version_gte(redis_version, SVS_MIN_REDIS_VERSION)

    # Check either search or searchlight module (only one is typically installed)
    # Redis Search is the open-source module, SearchLight is the enterprise version
    modules_ok = (
        search_ver >= SVS_MIN_SEARCH_VERSION
        or searchlight_ver >= SVS_MIN_SEARCH_VERSION
    )

    return redis_ok and modules_ok


async def supports_svs_async(client: AsyncRedisClient) -> bool:
    """Async version of _supports_svs.

    Args:
        client: Async Redis client instance

    Returns:
        True if SVS-VAMANA is supported, False otherwise
    """
    info = await client.info("server")  # type: ignore[union-attr]
    redis_version = info.get("redis_version", "0.0.0")  # type: ignore[union-attr]

    modules = await RedisConnectionFactory.get_modules_async(client)
    search_ver = modules.get("search", 0)
    searchlight_ver = modules.get("searchlight", 0)

    # Check if SVS-VAMANA requirements are met
    redis_ok = is_version_gte(redis_version, SVS_MIN_REDIS_VERSION)

    # Check either search or searchlight module (only one is typically installed)
    # Redis Search is the open-source module, SearchLight is the enterprise version
    modules_ok = (
        search_ver >= SVS_MIN_SEARCH_VERSION
        or searchlight_ver >= SVS_MIN_SEARCH_VERSION
    )

    return redis_ok and modules_ok


def get_address_from_env() -> str:
    """Get Redis URL from environment variable."""
    redis_url = os.getenv(REDIS_URL_ENV_VAR)
    if not redis_url:
        raise ValueError(f"{REDIS_URL_ENV_VAR} environment variable not set.")
    return redis_url


def make_lib_name(*args) -> str:
    """Build the lib name to be reported through the Redis client setinfo
    command.

    Returns:
        str: Redis client library name
    """
    custom_libs = f"redisvl_v{__version__}"
    for arg in args:
        if arg:
            custom_libs += f";{arg}"
    return f"redis-py({custom_libs})"


@functools.lru_cache(maxsize=None)
def _accepts_driver_info(cls: type) -> bool:
    """Whether ``cls`` takes redis-py's ``driver_info`` keyword.

    redis-py 7.2 added it to ``Redis`` and the connection classes, but its
    async ``RedisCluster`` only accepts it from 8.0, so each client class is
    asked separately.
    """
    if DriverInfo is None:
        return False
    return "driver_info" in inspect.signature(cls).parameters


def _set_handshake_identity(kwargs: dict[str, Any], target: type, url: str = "") -> str:
    """Make every connection a client opens report RedisVL and its wrapper.

    redis-py sends ``CLIENT SETINFO LIB-NAME`` each time it opens a
    connection, so the name given here reaches every pooled connection,
    including those opened later by pool growth or a reconnect. A
    ``CLIENT SETINFO`` issued afterwards reaches only the one connection it
    runs on.

    Consumes ``lib_name`` (the wrapper's name) from ``kwargs`` and replaces it
    with the composed ``redis-py(redisvl_v...;<wrapper>)`` name. It goes as a
    ``DriverInfo`` when ``target``, the class that receives ``kwargs``,
    accepts one, so that redis-py 8.1 does not warn that ``lib_name`` is
    deprecated, and as ``lib_name`` otherwise. A ``driver_info`` the caller
    passed is left as it is.

    ``from_url`` lets the URL's query string win over keywords, so a
    ``lib_name`` in ``url`` names the wrapper in place of the keyword, and is
    removed from the URL so that redis-py does not send it raw. redis-py
    ignores ``lib_version`` once it has a ``DriverInfo``, so the effective
    ``lib_version`` is carried into it: the URL's, else the keyword, where
    ``None`` stops ``LIB-VER`` being sent. Pass ``url`` only when the client
    is built with ``from_url``.

    Returns:
        ``url`` without its ``lib_name`` parameter, to build the client from.
    """
    lib_name = kwargs.pop("lib_name", None)
    if url:
        url, url_lib_name = _pop_url_query_param(url, "lib_name")
        if url_lib_name:
            lib_name = url_lib_name
    if "driver_info" in kwargs:
        return url
    composed = make_lib_name(lib_name)
    if not _accepts_driver_info(target):
        kwargs["lib_name"] = composed
        return url
    driver_kwargs: dict[str, Any] = {"name": composed}
    if "lib_version" in kwargs:
        driver_kwargs["lib_version"] = kwargs.pop("lib_version")
    url_lib_version = parse_qs(urlparse(url).query).get("lib_version") if url else None
    if url_lib_version:
        driver_kwargs["lib_version"] = url_lib_version[0]
    kwargs["driver_info"] = DriverInfo(**driver_kwargs)
    return url


def _identify_client(client: SyncRedisClient, lib_name: str | None = None) -> None:
    """Report RedisVL as the connecting library, tolerating a refusal.

    redis-py sends its own ``CLIENT SETINFO`` during the connection handshake,
    so this call is here to overwrite that with the composed
    ``redis-py(redisvl_v...;<wrapper>)`` name that adoption metrics read. Keep
    it: without it the library and any wrapper above it go unattributed.

    A refusal is ignored, because ``CLIENT SETINFO`` only populates the
    ``lib-name`` field that ``CLIENT LIST`` and ``CLIENT INFO`` display -- its
    own documentation tells client libraries to ignore failures. Two credentials
    hit this: one granting neither ``@connection`` nor the command itself, and
    one on a server predating Redis 7.2, where the command does not exist.

    Only ``ResponseError`` is caught. In the connection-factory path this is the
    first command issued on a freshly created connection, which makes it the
    de-facto connectivity check, so swallowing ``ConnectionError`` would defer a
    genuine failure to some later and more confusing command. Note that on a
    cluster client redis-py routes the command to the default node only, so the
    label reaches one node rather than the whole cluster.
    """
    try:
        client.client_setinfo("LIB-NAME", make_lib_name(lib_name))
    except ResponseError as e:
        logger.debug(f"CLIENT SETINFO was not applied, continuing without it: {e}")


def _effective_lib_name(redis_url: str | None, kwargs: dict[str, Any]) -> str | None:
    """The wrapper name the async builder gives a client: a ``lib_name`` in
    the URL wins over the keyword, except in Sentinel URLs, which redis-py
    does not read parameters from."""
    url = redis_url or get_address_from_env()
    if not url.startswith("redis+sentinel"):
        _, url_lib_name = _pop_url_query_param(url, "lib_name")
        if url_lib_name:
            return url_lib_name
    return kwargs.get("lib_name")


async def _aidentify_client(
    client: AsyncRedisClient, lib_name: str | None = None
) -> None:
    """Async version of :func:`_identify_client`."""
    try:
        await client.client_setinfo("LIB-NAME", make_lib_name(lib_name))
    except ResponseError as e:
        logger.debug(f"CLIENT SETINFO was not applied, continuing without it: {e}")


def _init_parameters(cls: type) -> dict[str, inspect.Parameter]:
    """Return the keyword parameters ``cls(...)`` accepts, walking its MRO.

    redis-py's connection classes each declare their own keywords and pass the
    rest up with ``**kwargs``, so the full set is the union of every
    ``__init__`` in the chain up to the first one without ``**kwargs``. That
    stop is deliberate: a subclass whose ``__init__`` takes no ``**kwargs``
    can't be given its parents' keywords, so they aren't accepted either.
    """
    params: dict[str, inspect.Parameter] = {}
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        signature = inspect.signature(init).parameters
        for name, param in signature.items():
            if name == "self" or name in params:
                continue
            if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                params[name] = param
        if not any(p.kind is p.VAR_KEYWORD for p in signature.values()):
            break
    return params


# Keywords the sync pool computes for its own connections (redis-py >= 7.4
# fills them in for maintenance notifications). They describe the sync pool,
# not the user's settings, and the async pool computes its own, so they are
# never carried over.
_SYNC_POOL_PLUMBING = frozenset(
    {
        "maint_notifications_pool_handler",
        "orig_host_address",
        "orig_socket_timeout",
        "orig_socket_connect_timeout",
    }
)


def _is_unset(
    name: str, value: Any, sync_defaults: dict[str, inspect.Parameter]
) -> bool:
    """Whether ``value`` is what the sync connection class would have used anyway.

    The comparison is against the sync class's own declared default, not
    against ``None``/``False``, so ``0`` is a setting and a keyword whose
    default is ``True`` is unset only when it is still ``True``.
    """
    if name == "maint_notifications_config":
        # The sync pool injects a config in "auto" mode on its own; only a
        # user who turned notifications on explicitly would lose anything.
        return getattr(value, "enabled", None) is not True
    param = sync_defaults.get(name)
    if param is None or param.default is param.empty:
        return value is None
    default = param.default
    return value is default or (type(value) is type(default) and value == default)


def _async_retry(retry: Retry) -> AsyncRetry:
    """Rebuild a sync ``Retry`` as ``redis.asyncio.retry.Retry``, same policy.

    The async connection awaits ``retry.call_with_retry``; a sync ``Retry``
    there returns the coroutine unawaited, so the policy silently never runs.
    Backoff classes are shared between the sync and async APIs, so the backoff
    is carried over as is. ``_backoff`` and ``_supported_errors`` have no
    public getter in redis-py 7.1 through 8.1.
    """
    # The sync default error set includes socket.timeout, which is not a
    # RedisError; the async except clause takes any exception type, and
    # redis-py itself adds asyncio.TimeoutError to it for retry_on_timeout.
    return AsyncRetry(
        backoff=retry._backoff,
        retries=retry.get_retries(),
        supported_errors=retry._supported_errors,  # type: ignore[arg-type]
    )


def _async_connection_kwargs(
    connection_kwargs: Mapping[str, Any],
    connection_class: type[AsyncAbstractConnection],
    sync_connection_class: type,
) -> dict[str, Any]:
    """Translate a sync pool's ``connection_kwargs`` for an async connection class.

    Keywords the async class does not accept are dropped when they are unset,
    meaning they still hold the sync class's own default, or when they are
    pool plumbing the async pool computes for itself. One that the user set,
    such as ``ssl_validate_ocsp=True``, is a setting the async client cannot
    honour, so it raises instead of being silently lost. A sync ``Retry`` is
    rebuilt as the async ``Retry`` with the same backoff, count and errors.
    """
    accepted = _init_parameters(connection_class)
    sync_defaults = _init_parameters(sync_connection_class)
    kwargs: dict[str, Any] = {}
    lost: list[str] = []
    for name, value in connection_kwargs.items():
        if name in _SYNC_POOL_PLUMBING:
            continue
        if name in accepted:
            kwargs[name] = value
        elif not _is_unset(name, value, sync_defaults):
            lost.append(name)
    if lost:
        raise ValueError(
            "Cannot convert this Redis client to async: the async "
            f"{connection_class.__name__} does not support "
            f"{', '.join(sorted(lost))}. Pass redis_url and connection_kwargs "
            "instead so the async client is built directly."
        )
    if isinstance(kwargs.get("retry"), Retry):
        kwargs["retry"] = _async_retry(kwargs["retry"])
    return kwargs


def _normalize_index_info_mapping(value: Any) -> dict[str, Any]:
    """Normalize a mapping-shaped or alternating-list FT.INFO section."""
    if isinstance(value, dict):
        normalized = convert_bytes(dict(value))
    elif isinstance(value, (list, tuple)):
        normalized = convert_bytes(make_dict(list(value)))
    else:
        normalized = {}
    return normalized if isinstance(normalized, dict) else {}


def normalize_index_definition(index_info: dict[str, Any]) -> dict[str, Any]:
    """Return the FT.INFO index definition in mapping form."""
    return _normalize_index_info_mapping(index_info.get("index_definition"))


# Vector parameter names that parse_vector_attrs reads from FT.INFO. In a
# RESP2 unified ``flags`` list, only these are paired with the next token, so
# an unknown bare token costs one position instead of shifting every pair.
_VECTOR_PARAM_KEYS = frozenset(
    {
        "algorithm",
        "data_type",
        "datatype",
        "type",
        "dim",
        "dims",
        "distance_metric",
        "initial_cap",
        "block_size",
        "m",
        "ef_construction",
        "ef_runtime",
        "rerank",
        "epsilon",
        "compression",
        "reduce",
        "graph_max_degree",
        "construction_window_size",
        "search_window_size",
        "training_threshold",
    }
)


def normalize_index_fields(index_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Return FT.INFO field entries in mapping form."""
    return [
        _normalize_index_info_mapping(field)
        for field in index_info.get("attributes", [])
    ]


def _index_options_from_definition(
    index_definition: dict[str, Any],
) -> dict[str, Any]:
    """Return the FT.CREATE index options that FT.INFO reports, as IndexInfo keys.

    FT.INFO omits ``default_language`` when it is English and always reports
    ``default_score`` and ``indexes_all``, so values equal to the Redis
    default are left out and the schema keeps its None default.
    """
    options: dict[str, Any] = {}
    for info_key, schema_key in (
        ("filter", "filter"),
        ("default_language", "language"),
        ("language_field", "language_field"),
        ("score_field", "score_field"),
    ):
        if index_definition.get(info_key) is not None:
            options[schema_key] = index_definition[info_key]
    # RESP2 reports the score as a string and RESP3 as a float.
    score = index_definition.get("default_score")
    if score is not None and float(score) != 1.0:
        options["score"] = float(score)
    if str(index_definition.get("indexes_all", "")).lower() == "true":
        options["index_all"] = True
    return options


def convert_index_info_to_schema(index_info: dict[str, Any]) -> dict[str, Any]:
    """Convert the output of FT.INFO into a schema-ready dictionary.

    Args:
        index_info (Dict[str, Any]): Output of the Redis FT.INFO command.

    Returns:
        Dict[str, Any]: Schema dictionary suitable for ``IndexSchema.from_dict()``.
    """
    index_name = index_info["index_name"]
    index_definition = normalize_index_definition(index_info)
    prefixes = index_definition["prefixes"]
    storage_type = index_definition["key_type"].lower()
    # Normalize single-element prefix lists to string for backward compatibility
    if isinstance(prefixes, list) and len(prefixes) == 1:
        prefixes = prefixes[0]

    # Parse stopwords if present in FT.INFO output
    # stopwords_list is only present when explicitly set (STOPWORDS 0 or custom list)
    # If not present, we use None to indicate default Redis behavior
    stopwords = None
    if "stopwords_list" in index_info:
        # Convert bytes to strings if needed
        stopwords_list = index_info["stopwords_list"]
        stopwords = [
            sw.decode("utf-8") if isinstance(sw, bytes) else sw for sw in stopwords_list
        ]

    index_fields = index_info["attributes"]

    def parse_vector_attrs(attrs):
        # Parse vector attributes from Redis FT.INFO output
        # Format varies significantly between Redis versions:
        # - Redis 6.2.6-v9: [... "VECTOR"] - no params returned by FT.INFO
        # - Redis 6.2.x: [... "VECTOR", "FLAT", "6", "TYPE", "FLOAT32", "DIM", "3", ...]
        #   Position 6: algorithm value (e.g., "FLAT" or "HNSW")
        #   Position 7: param count
        #   Position 8+: key-value pairs
        # - Redis 7.x+: [... "VECTOR", "ALGORITHM", "FLAT", "TYPE", "FLOAT32", "DIM", "3", ...]
        #   Position 6+: all key-value pairs

        if isinstance(attrs, dict):
            vector_attrs = {
                str(key).lower(): value
                for key, value in attrs.items()
                if key not in {"identifier", "attribute", "type", "flags"}
            }
            # redis-py 8 on RESP2 with legacy_responses=False puts the vector
            # params in "flags" as key/value pairs, possibly followed by
            # valueless modifiers: ["algorithm", "FLAT", "dim", 4, "INDEXMISSING"]
            flags = attrs.get("flags") or []
            index_missing = "INDEXMISSING" in flags
            i = 0
            while i < len(flags):
                key = str(flags[i]).lower()
                if key not in _VECTOR_PARAM_KEYS or i + 1 >= len(flags):
                    i += 1
                    continue
                vector_attrs.setdefault(key, flags[i + 1])
                i += 2
        else:
            # INDEXMISSING is a valueless modifier after the key/value pairs
            index_missing = "INDEXMISSING" in attrs[6:]
            attrs = attrs[:6] + [a for a in attrs[6:] if a != "INDEXMISSING"]

            # Check if we have any attributes beyond the type declaration
            if len(attrs) <= 6:
                # Redis 6.2.6-v9 or similar: no vector params in FT.INFO
                # Return None to signal we can't parse this field properly
                return None

            vector_attrs = {}
            start_pos = 6

            # Detect format: if position 6 looks like an algorithm value (not a key),
            # we're dealing with the older format
            if len(attrs) > 6:
                pos6_str = str(attrs[6]).upper()
                # Check if position 6 is an algorithm value (FLAT, HNSW) vs a key (ALGORITHM, TYPE, DIM)
                if pos6_str in ("FLAT", "HNSW"):
                    # Old format (Redis 6.2.x): position 6 is algorithm value, position 7 is param count
                    # Store the algorithm
                    vector_attrs["algorithm"] = pos6_str
                    # Skip to position 8 where key-value pairs start
                    start_pos = 8

            try:
                for i in range(start_pos, len(attrs), 2):
                    if i + 1 < len(attrs):
                        key = str(attrs[i]).lower()
                        vector_attrs[key] = attrs[i + 1]
            except (IndexError, TypeError, ValueError):
                # Silently continue - we'll validate required fields below
                pass

        # Normalize to expected field names
        normalized = {}

        # Handle dims/dim field - REQUIRED for vector fields
        if "dim" in vector_attrs or "dims" in vector_attrs:
            raw_dims = (
                vector_attrs.pop("dim")
                if "dim" in vector_attrs
                else vector_attrs["dims"]
            )
            try:
                normalized["dims"] = int(raw_dims)
            except (ValueError, TypeError):
                # Invalid dims: fall through to the required-dims check
                # below, which skips the field with a warning.
                pass
        else:
            # If dims is missing from normal parsing, try scanning the raw attrs
            # This handles edge cases where the format is unexpected
            for i in range(6, len(attrs) - 1):
                if str(attrs[i]).upper() in ("DIM", "DIMS"):
                    try:
                        normalized["dims"] = int(attrs[i + 1])
                        break
                    except (ValueError, IndexError):
                        pass

        # Handle distance_metric field
        if "distance_metric" in vector_attrs:
            normalized["distance_metric"] = vector_attrs["distance_metric"].lower()
        else:
            # Default to cosine if missing
            normalized["distance_metric"] = "cosine"

        # Handle algorithm field
        if "algorithm" in vector_attrs:
            normalized["algorithm"] = vector_attrs["algorithm"].lower()
        else:
            # Default to flat if missing
            normalized["algorithm"] = "flat"

        # Handle datatype field
        if "data_type" in vector_attrs:
            normalized["datatype"] = vector_attrs["data_type"].lower()
        elif "datatype" in vector_attrs:
            normalized["datatype"] = vector_attrs["datatype"].lower()
        elif "type" in vector_attrs:
            # Sometimes it's just "type" instead of "data_type"
            normalized["datatype"] = vector_attrs["type"].lower()
        else:
            # Default to float32 if missing
            normalized["datatype"] = "float32"

        # Handle HNSW-specific parameters
        for key in ("m", "ef_construction", "ef_runtime"):
            if key in vector_attrs:
                try:
                    normalized[key] = int(vector_attrs[key])
                except (ValueError, TypeError):
                    pass

        if "rerank" in vector_attrs:
            normalized["rerank"] = vector_attrs["rerank"]

        # Handle SVS-VAMANA specific parameters
        # Compression - Redis uses different internal names, so we need to map them
        # NO_COMPRESSION represents an omitted compression setting.
        compression_value = vector_attrs.get("compression")
        if compression_value not in (None, "NO_COMPRESSION"):
            # Map Redis internal names to our enum values
            compression_mapping = {
                "GlobalSQ8": "LVQ4x4",  # Default mapping
                "GlobalSQ4": "LVQ4",
                # Add more mappings as we discover them
            }
            # Try to map, otherwise use the value as-is
            normalized["compression"] = compression_mapping.get(
                compression_value, compression_value
            )

        # Dimensionality reduction (reduce parameter)
        if "reduce" in vector_attrs:
            try:
                normalized["reduce"] = int(vector_attrs["reduce"])
            except (ValueError, TypeError):
                pass

        # Graph parameters
        if "graph_max_degree" in vector_attrs:
            try:
                normalized["graph_max_degree"] = int(vector_attrs["graph_max_degree"])
            except (ValueError, TypeError):
                pass

        if "construction_window_size" in vector_attrs:
            try:
                normalized["construction_window_size"] = int(
                    vector_attrs["construction_window_size"]
                )
            except (ValueError, TypeError):
                pass

        if "search_window_size" in vector_attrs:
            try:
                normalized["search_window_size"] = int(
                    vector_attrs["search_window_size"]
                )
            except (ValueError, TypeError):
                pass

        if "epsilon" in vector_attrs:
            try:
                normalized["epsilon"] = float(vector_attrs["epsilon"])
            except (ValueError, TypeError):
                pass

        if "training_threshold" in vector_attrs:
            # FT.INFO reports the server default when none was set; keep it unset.
            try:
                training_threshold = int(vector_attrs["training_threshold"])
            except (ValueError, TypeError):
                training_threshold = None
            if training_threshold not in (None, 10 * 1024):
                normalized["training_threshold"] = training_threshold

        if index_missing:
            normalized["index_missing"] = True

        # Validate that we have required dims
        if "dims" not in normalized:
            # Could not parse dims - this field is not properly supported
            return None

        return normalized

    def parse_attrs(attrs, field_type=None):
        # 'SORTABLE', 'NOSTEM' don't have corresponding values.
        # Their presence indicates boolean True
        parsed_attrs = {}

        # Handle all boolean attributes first, regardless of position
        boolean_attrs = {
            "NOSTEM": "no_stem",
            "CASESENSITIVE": "case_sensitive",
            "SORTABLE": "sortable",
            "INDEXMISSING": "index_missing",
            "INDEXEMPTY": "index_empty",
            "NOINDEX": "no_index",
            "WITHSUFFIXTRIE": "withsuffixtrie",
        }

        if isinstance(attrs, dict):
            flags = attrs.get("flags", []).copy()
            for redis_attr, python_attr in boolean_attrs.items():
                if redis_attr in flags:
                    parsed_attrs[python_attr] = True
            if "UNF" in flags and field_type == "TEXT":
                parsed_attrs["unf"] = True
            unknown_flags = sorted(
                set(flags).difference(boolean_attrs).difference({"UNF"})
            )
            if unknown_flags:
                logger.debug("Ignoring unrecognized FT.INFO flags: %s", unknown_flags)
            parsed_attrs.update(
                {
                    str(key).lower(): value
                    for key, value in attrs.items()
                    if key not in {"identifier", "attribute", "type", "flags"}
                }
            )
            return parsed_attrs

        original = attrs.copy()

        # Special handling for UNF:
        # - For NUMERIC fields, Redis always adds UNF when SORTABLE is present
        # - For TEXT fields, UNF is only present when explicitly set
        # We only set unf=True for TEXT fields to avoid false positives
        if "UNF" in attrs:
            if field_type == "TEXT":
                parsed_attrs["unf"] = True
            attrs.remove("UNF")

        for redis_attr, python_attr in boolean_attrs.items():
            if redis_attr in attrs:
                parsed_attrs[python_attr] = True
                attrs.remove(redis_attr)

        try:
            # Parse remaining attributes as key-value pairs starting from index 6
            parsed_attrs.update(
                {attrs[i].lower(): attrs[i + 1] for i in range(6, len(attrs), 2)}
            )
        except IndexError as e:
            raise IndexError(f"Error parsing index attributes {original}, {str(e)}")
        return parsed_attrs

    schema_fields = []

    normalized_fields = normalize_index_fields(index_info)
    for field_attrs, normalized_field in zip(index_fields, normalized_fields):
        # parse field info
        name = (
            normalized_field["identifier"]
            if storage_type == "hash"
            else normalized_field["attribute"]
        )
        field_type = normalized_field["type"]
        field = {"name": name, "type": field_type.lower()}
        if storage_type == "json":
            field["path"] = normalized_field["identifier"]
        # parse field attrs
        if field_type == "VECTOR":
            attrs = parse_vector_attrs(
                normalized_field if isinstance(field_attrs, dict) else field_attrs
            )
            if attrs is None:
                # Vector field attributes cannot be parsed on this Redis version
                # Skip this field - it cannot be properly reconstructed
                logger.warning(
                    "Skipping vector field %r of index %r: could not parse its "
                    "attributes from FT.INFO. The recovered schema is incomplete, "
                    "and recreating the index from it (e.g. create(overwrite=True)) "
                    "drops this field.",
                    name,
                    index_name,
                )
                continue
            field["attrs"] = attrs
        else:
            field["attrs"] = parse_attrs(
                normalized_field if isinstance(field_attrs, dict) else field_attrs,
                field_type=field_type,
            )
        # append field
        schema_fields.append(field)

    index_dict = {"name": index_name, "prefix": prefixes, "storage_type": storage_type}
    if stopwords is not None:
        index_dict["stopwords"] = stopwords
    index_dict.update(_index_options_from_definition(index_definition))

    return {
        "index": index_dict,
        "fields": schema_fields,
    }


T = TypeVar("T", Redis, AsyncRedis)


class RedisConnectionFactory:
    """Builds connections to a Redis database, supporting both synchronous and
    asynchronous clients.

    This class allows for establishing and handling Redis connections using
    either standard Redis or async Redis clients, based on the provided
    configuration.
    """

    @staticmethod
    def get_redis_connection(
        redis_url: str | None = None,
        **kwargs,
    ) -> SyncRedisClient:
        """Creates and returns a synchronous Redis client.

        Args:
            redis_url (Optional[str]): The URL of the Redis server. If not
                provided, the environment variable REDIS_URL is used.
            **kwargs: Additional keyword arguments to be passed to the Redis
                client constructor.

        Returns:
            SyncRedisClient: A Redis or RedisCluster client, depending on the
                URL.

        Raises:
            ValueError: If ``redis_url`` is not provided and the REDIS_URL
                environment variable is not set.
            TypeError: If a keyword that no longer exists is passed. ``url``
                is now ``redis_url``.
        """
        _reject_removed_kwargs(kwargs, _REMOVED_FACTORY_KWARGS)
        url = redis_url or get_address_from_env()
        # redis-py 8 defaults to RESP3, which changes raw Search command reply
        # shapes. Keep RedisVL's existing RESP2 behavior unless requested.
        kwargs.setdefault("protocol", 2)
        client: SyncRedisClient
        if url.startswith("redis+sentinel"):
            client = RedisConnectionFactory._redis_sentinel_client(url, Redis, **kwargs)
        elif is_cluster_url(url, **kwargs):
            client = RedisCluster.from_url(url, **kwargs)
        else:
            # Strip 'cluster' parameter as Redis doesn't accept it
            cleaned_url, cleaned_kwargs = _strip_cluster_from_url_and_kwargs(
                url, **kwargs
            )
            client = Redis.from_url(cleaned_url, **cleaned_kwargs)
        _identify_client(client, kwargs.get("lib_name"))
        return client

    @staticmethod
    async def _get_aredis_connection(
        redis_url: str | None = None,
        **kwargs,
    ) -> AsyncRedisClient:
        """Creates and returns an asynchronous Redis client.

        NOTE: This method is the future form of `get_async_redis_connection` but is
        only used internally by the library now.

        Args:
            redis_url (Optional[str]): The URL of the Redis server. If not
                provided, the environment variable REDIS_URL is used.
            **kwargs: Additional keyword arguments to be passed to the async
                Redis client constructor.

        Returns:
            AsyncRedisClient: An AsyncRedis or AsyncRedisCluster client,
                depending on the URL.

        Raises:
            ValueError: If ``redis_url`` is not provided and the REDIS_URL
                environment variable is not set.
            TypeError: If a keyword that no longer exists is passed. ``url``
                is now ``redis_url``.
        """
        client = RedisConnectionFactory.build_async_redis_client(redis_url, **kwargs)
        await _aidentify_client(client, _effective_lib_name(redis_url, kwargs))
        return client

    @staticmethod
    def build_async_redis_client(
        redis_url: str | None = None,
        **kwargs,
    ) -> AsyncRedisClient:
        """Build an asynchronous Redis client from a URL, without connecting.

        This is a plain function and stays one: unlike
        :meth:`get_async_redis_connection`, it will not become a coroutine,
        and it does not warn. Call it where there is no event loop to await
        on, such as a synchronous constructor.

        It reads the URL the same way as the other factory methods: a
        ``redis+sentinel://`` URL gives a client for the master that Sentinel
        reports; a cluster URL (``cluster=true``, several hosts, or a truthy
        ``cluster`` keyword) gives an ``AsyncRedisCluster``; anything else
        gives an ``AsyncRedis``. A ``cluster`` keyword is removed before the
        client is built, and so is a ``cluster`` URL parameter outside
        Sentinel URLs, because none of the async clients accepts it.
        ``protocol`` defaults to 2 (RESP2).

        The client makes no connection until its first command, so an
        unreachable server is reported then, not here. Every connection it
        opens reports itself to the server as
        ``redis-py(redisvl_v<version>;<lib_name>)``, where ``lib_name`` is the
        optional keyword naming a library that wraps RedisVL. A
        ``driver_info`` keyword, if given, takes precedence.

        Args:
            redis_url (Optional[str]): The URL of the Redis server. If not
                provided, the environment variable REDIS_URL is used.
            **kwargs: Additional keyword arguments to be passed to the async
                Redis client constructor.

        Returns:
            AsyncRedisClient: An AsyncRedis or AsyncRedisCluster client,
                depending on the URL.

        Raises:
            ValueError: If ``redis_url`` is not provided and the REDIS_URL
                environment variable is not set.
            TypeError: If a keyword that no longer exists is passed. ``url``
                is now ``redis_url``.
        """
        _reject_removed_kwargs(kwargs, _REMOVED_FACTORY_KWARGS)
        url = redis_url or get_address_from_env()
        # Keep sync and async clients on the same backward-compatible default.
        kwargs.setdefault("protocol", 2)
        if url.startswith("redis+sentinel"):
            # The Sentinel pool hands its kwargs to every connection, and an
            # async connection rejects 'cluster' at the first command.
            kwargs.pop("cluster", None)
            _set_handshake_identity(kwargs, AsyncAbstractConnection)
            return RedisConnectionFactory._redis_sentinel_client(
                url, AsyncRedis, **kwargs
            )
        # Neither async client accepts 'cluster', so strip it on both paths.
        cleaned_url, cleaned_kwargs = _strip_cluster_from_url_and_kwargs(url, **kwargs)
        if is_cluster_url(url, **kwargs):
            cleaned_url = _set_handshake_identity(
                cleaned_kwargs, AsyncRedisCluster, cleaned_url
            )
            return AsyncRedisCluster.from_url(cleaned_url, **cleaned_kwargs)
        cleaned_url = _set_handshake_identity(cleaned_kwargs, AsyncRedis, cleaned_url)
        return AsyncRedis.from_url(cleaned_url, **cleaned_kwargs)

    @staticmethod
    def get_async_redis_connection(
        redis_url: str | None = None,
        **kwargs,
    ) -> AsyncRedisClient:
        """Creates and returns an asynchronous Redis client.

        Synchronous today; it will become a coroutine in a future major
        release, at which point callers will have to await it. It warns on
        every call as notice of that change. It is not being removed. A
        caller that needs to stay synchronous, such as a constructor, can
        call :meth:`build_async_redis_client` instead, which returns the same
        client, does not warn, and will not change.

        The client defers its first connection to the first command, and
        each connection reports RedisVL (and ``lib_name``, if given) to the
        server. To avoid managing a client at all, pass ``redis_url`` to
        :class:`~redisvl.index.AsyncSearchIndex` and let it build one.

        Args:
            redis_url (Optional[str]): The URL of the Redis server. If not
                provided, the environment variable REDIS_URL is used.
            **kwargs: Additional keyword arguments to be passed to the async
                Redis client constructor.

        Returns:
            AsyncRedisClient: An AsyncRedis or AsyncRedisCluster client,
                depending on the URL.

        Raises:
            ValueError: If ``redis_url`` is not provided and the REDIS_URL
                environment variable is not set.
            TypeError: If a keyword that no longer exists is passed. ``url``
                is now ``redis_url``.

        Warns:
            DeprecationWarning: Always, as notice of the coming signature
                change. This function is not being removed.
        """
        # Reject first, so a stale keyword raises without also warning.
        _reject_removed_kwargs(kwargs, _REMOVED_FACTORY_KWARGS)
        warn(
            "get_async_redis_connection will become a coroutine in a future "
            "major release and will then need to be awaited. To keep a "
            "synchronous call, use "
            "RedisConnectionFactory.build_async_redis_client instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return RedisConnectionFactory.build_async_redis_client(redis_url, **kwargs)

    @staticmethod
    def get_redis_cluster_connection(
        redis_url: str | None = None,
        **kwargs,
    ) -> RedisCluster:
        """Creates and returns a synchronous Redis client for a Redis cluster."""
        _reject_removed_kwargs(kwargs, _REMOVED_FACTORY_KWARGS)
        url = redis_url or get_address_from_env()
        kwargs.setdefault("protocol", 2)
        return RedisCluster.from_url(url, **kwargs)

    @staticmethod
    def get_async_redis_cluster_connection(
        redis_url: str | None = None,
        **kwargs,
    ) -> AsyncRedisCluster:
        """Creates and returns an asynchronous Redis client for a Redis cluster."""
        _reject_removed_kwargs(kwargs, _REMOVED_FACTORY_KWARGS)
        url = redis_url or get_address_from_env()
        kwargs.setdefault("protocol", 2)
        # Strip 'cluster' parameter as AsyncRedisCluster doesn't accept it
        cleaned_url, cleaned_kwargs = _strip_cluster_from_url_and_kwargs(url, **kwargs)
        return AsyncRedisCluster.from_url(cleaned_url, **cleaned_kwargs)

    @staticmethod
    def sync_to_async_redis(
        redis_client: SyncRedisClient,
    ) -> AsyncRedisClient:
        """Convert a synchronous Redis client to an asynchronous one.

        The async client is built from the sync client's connection settings:
        TLS and unix-socket connections map to redis-py's stock async
        connection classes, so the behaviour of a custom ``SSLConnection``
        subclass is not carried over. The retry policy is rebuilt as an async
        ``Retry`` with the same backoff, retry count and error set. Keywords
        that only the sync classes accept are dropped when unset.

        Raises:
            ValueError: For a ``RedisCluster`` client, a Sentinel-managed
                client (from ``Sentinel.master_for`` or ``slave_for``), or a
                client with a sync-only setting the async client cannot honour
                (such as OCSP validation). Build the async client from a URL
                in those cases.
        """
        if isinstance(redis_client, RedisCluster):
            raise ValueError(
                "RedisCluster is not supported for sync-to-async conversion."
            )

        # At this point, redis_client is guaranteed to be Redis type
        assert isinstance(redis_client, Redis)  # Type narrowing for MyPy

        pool = redis_client.connection_pool
        if isinstance(pool, SentinelConnectionPool):
            raise ValueError(
                "Sentinel-managed clients are not supported for sync-to-async "
                "conversion. Build the async client from the sentinel URL instead."
            )

        # pick the right connection class
        connection_class: type[AsyncAbstractConnection]
        if issubclass(pool.connection_class, SSLConnection):
            connection_class = AsyncSSLConnection
        elif issubclass(pool.connection_class, UnixDomainSocketConnection):
            connection_class = AsyncUnixDomainSocketConnection
        else:
            connection_class = AsyncConnection

        # make async client
        return AsyncRedis.from_pool(
            AsyncConnectionPool(
                connection_class=connection_class,
                **_async_connection_kwargs(
                    pool.connection_kwargs, connection_class, pool.connection_class
                ),
            )
        )

    @staticmethod
    def get_modules(client: SyncRedisClient) -> dict[str, Any]:
        return unpack_redis_modules(convert_bytes(client.module_list()))

    @staticmethod
    async def get_modules_async(client: AsyncRedisClient) -> dict[str, Any]:
        return unpack_redis_modules(convert_bytes(await client.module_list()))

    @staticmethod
    def validate_sync_redis(
        redis_client: SyncRedisClient,
        lib_name: str | None = None,
    ) -> None:
        """Check the client type and report the library name.

        Identification is best effort: a server that refuses ``CLIENT SETINFO``
        is tolerated, so the only failure raised here is a wrong client type.
        (Module validation was removed; a missing module now surfaces when an
        operation needs it.)

        Args:
            redis_client (SyncRedisClient): The client to check.
            lib_name (Optional[str]): Name of a library wrapping RedisVL, to
                report alongside it. Defaults to None.

        Raises:
            TypeError: If the client is not a Redis or RedisCluster instance.
        """
        if not issubclass(type(redis_client), (Redis, RedisCluster)):
            raise TypeError(
                "Invalid Redis client instance. Must be Redis or RedisCluster."
            )

        _identify_client(redis_client, lib_name)

    @staticmethod
    async def validate_async_redis(
        redis_client: AsyncRedisClient,
        lib_name: str | None = None,
    ) -> None:
        """Async version of :meth:`validate_sync_redis`.

        Args:
            redis_client (AsyncRedisClient): The client to check.
            lib_name (Optional[str]): Name of a library wrapping RedisVL, to
                report alongside it. Defaults to None.

        Raises:
            TypeError: If the client is not an async Redis or RedisCluster
                instance.
        """
        if not issubclass(type(redis_client), (AsyncRedis, AsyncRedisCluster)):
            raise TypeError(
                "Invalid async Redis client instance. Must be async Redis or async RedisCluster."
            )

        await _aidentify_client(redis_client, lib_name)

    @staticmethod
    @overload
    def _redis_sentinel_client(
        redis_url: str, redis_class: type[Redis], **kwargs: Any
    ) -> Redis: ...

    @staticmethod
    @overload
    def _redis_sentinel_client(
        redis_url: str, redis_class: type[AsyncRedis], **kwargs: Any
    ) -> AsyncRedis: ...

    @staticmethod
    def _redis_sentinel_client(
        redis_url: str, redis_class: type[Redis] | type[AsyncRedis], **kwargs: Any
    ) -> Redis | AsyncRedis:
        """Create a Redis client connected via Sentinel for high availability.

        Parses a Sentinel URL and creates a Redis client connected to the
        master instance discovered by Sentinel. Supports both sync and async
        clients by using the appropriate Sentinel class.

        Args:
            redis_url: Sentinel URL in the format:
                ``redis+sentinel://[user:pass@]host1:port1[,host2:port2,...][/service][/db]``
                Service name defaults to "mymaster" if not specified.
            redis_class: The Redis client class to use (Redis or AsyncRedis).
            **kwargs: Additional arguments passed to Sentinel and master_for().

        Returns:
            A Redis client (sync or async) connected to the Sentinel-managed master.

        Example:
            >>> client = RedisConnectionFactory._redis_sentinel_client(
            ...     "redis+sentinel://sentinel1:26379,sentinel2:26379/mymaster",
            ...     Redis
            ... )
        """
        sentinel_list, service_name, db, username, password = (
            RedisConnectionFactory._parse_sentinel_url(redis_url)
        )

        sentinel_kwargs: dict[str, Any] = {}
        if username:
            sentinel_kwargs["username"] = username
            kwargs["username"] = username
        if password:
            sentinel_kwargs["password"] = password
            kwargs["password"] = password
        if db:
            kwargs["db"] = db

        # Use AsyncSentinel for async clients, Sentinel for sync clients
        if redis_class == AsyncRedis:
            async_sentinel = AsyncSentinel(
                sentinel_list, sentinel_kwargs=sentinel_kwargs, **kwargs
            )
            return async_sentinel.master_for(
                service_name, redis_class=redis_class, **kwargs  # type: ignore[arg-type]
            )
        else:
            sync_sentinel = Sentinel(
                sentinel_list, sentinel_kwargs=sentinel_kwargs, **kwargs
            )
            return sync_sentinel.master_for(
                service_name, redis_class=redis_class, **kwargs
            )

    @staticmethod
    def _parse_sentinel_url(
        url: str,
    ) -> tuple[list[tuple[str, int]], str, str | None, str | None, str | None]:
        """Parse a Redis Sentinel URL into its components.

        Args:
            url: Sentinel URL in the format:
                ``redis+sentinel://[user:pass@]host1:port1[,host2:port2,...]/service[/db]``

        Returns:
            A tuple containing:
                - sentinel_list: List of (host, port) tuples for Sentinel nodes
                - service_name: The Sentinel service name (defaults to "mymaster")
                - db: The database number (or None if not specified)
                - username: The username for authentication (or None)
                - password: The password for authentication (or None)

        Example:
            >>> RedisConnectionFactory._parse_sentinel_url(
            ...     "redis+sentinel://user:pass@host1:26379,host2:26380/mymaster/0"
            ... )
            ([('host1', 26379), ('host2', 26380)], 'mymaster', '0', 'user', 'pass')
        """
        parsed_url = urlparse(url)
        hosts_part = parsed_url.netloc.split("@")[-1]
        sentinel_hosts = hosts_part.split(",")

        sentinel_list = []
        for host in sentinel_hosts:
            host_parts = host.split(":")
            if len(host_parts) == 2:
                sentinel_list.append((host_parts[0], int(host_parts[1])))
            else:
                sentinel_list.append((host_parts[0], 26379))

        service_name = "mymaster"
        db = None
        if parsed_url.path:
            path_parts = parsed_url.path.split("/")
            service_name = path_parts[1] or "mymaster"
            if len(path_parts) > 2:
                db = path_parts[2]

        username = unquote(parsed_url.username) if parsed_url.username else None
        password = unquote(parsed_url.password) if parsed_url.password else None
        return sentinel_list, service_name, db, username, password
