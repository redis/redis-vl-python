import asyncio
import hashlib
import itertools
import time
from typing import Any, cast

from redis import RedisCluster
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.client import NEVER_DECODE, Pipeline
from redis.commands.search import AsyncSearch, Search
from redis.commands.search.aggregation import AggregateResult, Cursor
from redis.commands.search.commands import (
    CREATE_CMD,
    MAXTEXTFIELDS,
    NOFIELDS,
    NOFREQS,
    NOHL,
    NOOFFSETS,
    SEARCH_CMD,
    SKIPINITIALSCAN,
    STOPWORDS,
    TEMPORARY,
)
from redis.commands.search.field import Field
from redis.commands.search.index_definition import IndexDefinition
from redis.commands.search.query import Query
from redis.commands.search.result import Result
from redis.exceptions import ResponseError

from redisvl.utils.redis_protocol import get_protocol_version
from redisvl.utils.utils import lazy_import

# Lazy import numpy
np = lazy_import("numpy")

from redisvl.schema.fields import VectorDataType

try:
    from redis.commands.search.hybrid_result import HybridResult
except ImportError:
    HybridResult = None  # type: ignore[misc, assignment]


def value(mapping: dict[Any, Any], key: str, default: Any = None) -> Any:
    """Safely get a key from a mapping supporting both string and bytes keys."""
    return mapping.get(key, mapping.get(key.encode(), default))


def to_aggregate_result(reply: Any, request: Any = None) -> AggregateResult:
    """Return a parsed FT.AGGREGATE reply as an AggregateResult on any protocol.

    A RESP3 client gets the reply back as a dict or list rather than an
    AggregateResult; it is converted here. Anything else, such as the
    AggregateResult redis-py builds from a RESP2 reply, is returned unchanged.

    Args:
        reply: The raw reply from Redis or redis-py.
        request: The original request (AggregateRequest or Cursor). When request is
            a Cursor, its cid is mutated in place and the same object is returned
            as result.cursor, preserving its count.
    """
    if isinstance(reply, AggregateResult):
        return reply

    if not isinstance(reply, (dict, list)):
        return cast(AggregateResult, reply)

    has_cursor = False
    cursor_id = 0
    if isinstance(reply, list):
        data = reply[0] if len(reply) > 0 else {}
        cursor_id = int(reply[1]) if len(reply) > 1 else 0
        has_cursor = True
    elif isinstance(reply, dict):
        data = reply
    else:
        return cast(AggregateResult, reply)

    if not isinstance(data, dict):
        return cast(AggregateResult, reply)

    err = value(data, "error")
    if err:
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        raise ResponseError(str(err))

    total = value(data, "total_results", 0)
    raw_warnings = value(data, "warning")
    if raw_warnings is None:
        raw_warnings = value(data, "warnings", [])
    warnings = (
        [
            w.decode("utf-8", errors="replace") if isinstance(w, bytes) else str(w)
            for w in raw_warnings
        ]
        if raw_warnings
        else []
    )

    raw_results = value(data, "results", [])
    rows: list[list[Any]] = []
    if isinstance(raw_results, list):
        for item in raw_results:
            if isinstance(item, dict):
                attrs = value(item, "extra_attributes")
                if isinstance(attrs, dict):
                    flat: list[Any] = []
                    for k, v in attrs.items():
                        flat.append(k)
                        flat.append(v)
                    rows.append(flat)
                else:
                    rows.append([])
            elif isinstance(item, list):
                rows.append(list(item))
            else:
                rows.append([])

    cursor: Cursor | None = None
    if has_cursor:
        if isinstance(request, Cursor):
            request.cid = cursor_id
            cursor = request
        else:
            cursor = Cursor(cursor_id)

    res = AggregateResult(rows, cursor, None)  # type: ignore[arg-type]
    res.total = total or 0
    res.warnings = warnings
    return res


def to_hybrid_result(reply: Any, request: Any = None) -> Any:
    """Return a parsed FT.HYBRID reply as a HybridResult on any protocol.

    A RESP3 client gets the reply back as a dict rather than a HybridResult;
    it is converted here. Anything else, such as the HybridResult redis-py
    builds from a RESP2 reply, is returned unchanged.
    """
    if HybridResult is None:
        return reply

    if isinstance(reply, HybridResult):
        return reply

    if not isinstance(reply, dict):
        return reply

    err = value(reply, "error")
    if err:
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        raise ResponseError(str(err))

    total = value(reply, "total_results", 0)
    results = value(reply, "results", [])
    warnings = value(reply, "warnings", [])
    execution_time = value(reply, "execution_time", 0.0)

    parsed_results: list[dict[Any, Any]] = []
    if isinstance(results, list):
        for item in results:
            if isinstance(item, dict):
                parsed_results.append(item)
            elif isinstance(item, (list, tuple)):
                parsed_results.append(make_dict(list(item)))

    return HybridResult(
        total_results=int(total or 0),
        results=parsed_results,
        warnings=list(warnings) if isinstance(warnings, list) else [],
        execution_time=float(execution_time or 0.0),
    )


def make_dict(values: list[Any]) -> dict[Any, Any]:
    """Convert a list of objects into a dictionary"""
    i = 0
    di = {}
    while i < len(values) - 1:
        di[values[i]] = values[i + 1]
        i += 2
    return di


def convert_bytes(data: Any) -> Any:
    """Convert bytes data back to string"""
    if isinstance(data, bytes):
        try:
            return data.decode("utf-8")
        except:
            return data
    if isinstance(data, dict):
        return {convert_bytes(key): convert_bytes(value) for key, value in data.items()}
    if isinstance(data, list):
        return [convert_bytes(item) for item in data]
    if isinstance(data, tuple):
        return tuple(convert_bytes(item) for item in data)
    return data


def array_to_buffer(array: list[float], dtype: str) -> bytes:
    """Convert a list of floats into a numpy byte string."""
    try:
        VectorDataType(dtype.upper())
    except ValueError:
        raise ValueError(
            f"Invalid data type: {dtype}. Supported types are: {[t.lower() for t in VectorDataType]}"
        )

    # Special handling for bfloat16 which requires explicit import from ml_dtypes
    if dtype.lower() == "bfloat16":
        from ml_dtypes import bfloat16

        return np.array(array, dtype=bfloat16).tobytes()

    return np.array(array, dtype=dtype.lower()).tobytes()


def buffer_to_array(buffer: bytes, dtype: str) -> list[Any]:
    """Convert bytes into into a list of numerics."""
    try:
        VectorDataType(dtype.upper())
    except ValueError:
        raise ValueError(
            f"Invalid data type: {dtype}. Supported types are: {[t.lower() for t in VectorDataType]}"
        )

    # Special handling for bfloat16 which requires explicit import from ml_dtypes
    # because otherwise the (lazily imported) numpy is unaware of the type
    if dtype.lower() == "bfloat16":
        from ml_dtypes import bfloat16

        return np.frombuffer(buffer, dtype=bfloat16).tolist()  # type: ignore[return-value]

    return np.frombuffer(buffer, dtype=dtype.lower()).tolist()  # type: ignore[return-value]


def hashify(content: str, extras: dict[str, Any] | None = None) -> str:
    """Create a secure hash of some arbitrary input text and optional dictionary."""
    if extras:
        extra_string = " ".join([str(k) + str(v) for k, v in sorted(extras.items())])
        content = content + extra_string
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def cluster_create_index(
    index_name: str,
    client: RedisCluster,
    fields: list[Field],
    no_term_offsets: bool = False,
    no_field_flags: bool = False,
    stopwords: list[str] | None = None,
    definition: IndexDefinition | None = None,
    max_text_fields=False,
    temporary=None,
    no_highlight: bool = False,
    no_term_frequencies: bool = False,
    skip_initial_scan: bool = False,
):
    """
    Creates the search index. The index must not already exist.

    For more information, see https://redis.io/commands/ft.create/

    Args:
        index_name: The name of the index to create.
        client: The redis client to use.
        fields: A list of Field objects.
        no_term_offsets: If `true`, term offsets will not be saved in the index.
        no_field_flags: If true, field flags that allow searching in specific fields
                        will not be saved.
        stopwords: If provided, the index will be created with this custom stopword
                   list. The list can be empty.
        definition: If provided, the index will be created with this custom index
                    definition.
        max_text_fields: If true, indexes will be encoded as if there were more than
                         32 text fields, allowing for additional fields beyond 32.
        temporary: Creates a lightweight temporary index which will expire after the
                   specified period of inactivity. The internal idle timer is reset
                   whenever the index is searched or added to.
        no_highlight: If true, disables highlighting support. Also implied by
                      `no_term_offsets`.
        no_term_frequencies: If true, term frequencies will not be saved in the
                             index.
        skip_initial_scan: If true, the initial scan and indexing will be skipped.

    """
    args = [CREATE_CMD, index_name]
    if definition is not None:
        args += definition.args
    if max_text_fields:
        args.append(MAXTEXTFIELDS)
    if temporary is not None and isinstance(temporary, int):
        args.append(TEMPORARY)
        args.append(str(temporary))
    if no_term_offsets:
        args.append(NOOFFSETS)
    if no_highlight:
        args.append(NOHL)
    if no_field_flags:
        args.append(NOFIELDS)
    if no_term_frequencies:
        args.append(NOFREQS)
    if skip_initial_scan:
        args.append(SKIPINITIALSCAN)
    if stopwords is not None and isinstance(stopwords, (list, tuple, set)):
        args += [STOPWORDS, str(len(stopwords))]
        if len(stopwords) > 0:
            args += list(stopwords)

    args.append("SCHEMA")
    try:
        args += list(itertools.chain(*(f.redis_args() for f in fields)))
    except TypeError:
        args += fields.redis_args()  # type: ignore

    default_node = client.get_default_node()
    return client.execute_command(*args, target_nodes=[default_node])


async def async_cluster_create_index(
    index_name: str,
    client: AsyncRedisCluster,
    fields: list[Field],
    no_term_offsets: bool = False,
    no_field_flags: bool = False,
    stopwords: list[str] | None = None,
    definition: IndexDefinition | None = None,
    max_text_fields=False,
    temporary=None,
    no_highlight: bool = False,
    no_term_frequencies: bool = False,
    skip_initial_scan: bool = False,
):
    """
    Creates the search index. The index must not already exist.

    For more information, see https://redis.io/commands/ft.create/

    Args:
        index_name: The name of the index to create.
        client: The redis client to use.
        fields: A list of Field objects.
        no_term_offsets: If `true`, term offsets will not be saved in the index.
        no_field_flags: If true, field flags that allow searching in specific fields
                        will not be saved.
        stopwords: If provided, the index will be created with this custom stopword
                   list. The list can be empty.
        definition: If provided, the index will be created with this custom index
                    definition.
        max_text_fields: If true, indexes will be encoded as if there were more than
                         32 text fields, allowing for additional fields beyond 32.
        temporary: Creates a lightweight temporary index which will expire after the
                   specified period of inactivity. The internal idle timer is reset
                   whenever the index is searched or added to.
        no_highlight: If true, disables highlighting support. Also implied by
                      `no_term_offsets`.
        no_term_frequencies: If true, term frequencies will not be saved in the
                             index.
        skip_initial_scan: If true, the initial scan and indexing will be skipped.

    """
    args = [CREATE_CMD, index_name]
    if definition is not None:
        args += definition.args
    if max_text_fields:
        args.append(MAXTEXTFIELDS)
    if temporary is not None and isinstance(temporary, int):
        args.append(TEMPORARY)
        args.append(str(temporary))
    if no_term_offsets:
        args.append(NOOFFSETS)
    if no_highlight:
        args.append(NOHL)
    if no_field_flags:
        args.append(NOFIELDS)
    if no_term_frequencies:
        args.append(NOFREQS)
    if skip_initial_scan:
        args.append(SKIPINITIALSCAN)
    if stopwords is not None and isinstance(stopwords, (list, tuple, set)):
        args += [STOPWORDS, str(len(stopwords))]
        if len(stopwords) > 0:
            args += list(stopwords)

    args.append("SCHEMA")
    try:
        args += list(itertools.chain(*(f.redis_args() for f in fields)))
    except TypeError:
        args += fields.redis_args()  # type: ignore

    default_node = client.get_default_node()
    return await default_node.execute_command(*args)


def to_search_result(
    client: Search | AsyncSearch, parsed: Any, query: Query, duration: float
) -> Result:
    """Return a parsed FT.SEARCH reply as a Result on any protocol.

    A RESP3 client gets the reply back as a dict rather than a Result; it is
    converted here. Anything else, such as the Result redis-py builds from a
    RESP2 reply, is returned unchanged.
    """
    if not isinstance(parsed, dict):
        return parsed

    resp3_parser = getattr(client, "_parse_search_resp3", None)
    if resp3_parser is not None:
        return resp3_parser(parsed, query=query, duration=duration)

    # redis-py 6.x and 7.x return the raw RESP3 map from _parse_results. Convert
    # it to the RESP2 shape expected by their private _parse_search callback.
    def value(mapping: dict[Any, Any], key: str, default: Any = None) -> Any:
        return mapping.get(key, mapping.get(key.encode(), default))

    response: list[Any] = [value(parsed, "total_results", 0)]
    for document in value(parsed, "results", []):
        response.append(value(document, "id", ""))
        if query._with_scores:
            response.append(value(document, "score", 0))
        if query._with_payloads:
            response.append(value(document, "payload"))
        if not query._no_content:
            fields = value(document, "extra_attributes", {})
            response.append([item for pair in fields.items() for item in pair])
    return client._parse_search(response, query=query, duration=duration)  # type: ignore


def cluster_search(
    client: Search,
    query: str | Query,
    query_params: dict[str, str | int | float | bytes] | None = None,
) -> Result | Pipeline | Any:  # type: ignore[type-arg]
    args, built_query = client._mk_query_args(query, query_params=query_params)
    st = time.monotonic()

    options = {}
    if get_protocol_version(client.client) not in ["3", 3]:
        options[NEVER_DECODE] = True

    node = client.client.get_default_node()
    res = client.execute_command(SEARCH_CMD, *args, **options, target_nodes=[node])

    if isinstance(res, Pipeline):
        return res

    duration = (time.monotonic() - st) * 1000.0
    parsed = client._parse_results(
        SEARCH_CMD, res, query=built_query, duration=duration
    )
    return to_search_result(client, parsed, built_query, duration)


async def async_cluster_search(
    client: AsyncSearch,
    query: str | Query,
    query_params: dict[str, str | int | float | bytes] | None = None,
) -> Result | Pipeline | Any:  # type: ignore[type-arg]
    args, built_query = client._mk_query_args(query, query_params=query_params)
    st = time.monotonic()

    options = {}
    if get_protocol_version(client.client) not in ["3", 3]:
        options[NEVER_DECODE] = True

    node = client.client.get_default_node()
    res = await client.execute_command(
        SEARCH_CMD, *args, **options, target_nodes=[node]
    )

    if isinstance(res, Pipeline):
        return res

    duration = (time.monotonic() - st) * 1000.0
    # Parsing the reply is CPU-bound: keep it off the event loop.
    return await asyncio.to_thread(
        _parse_search_result, client, SEARCH_CMD, res, built_query, duration
    )


def _parse_search_result(
    client: AsyncSearch, command: str, response: Any, query: Query, duration: float
) -> Result:
    """Parse an ``FT.SEARCH`` reply into a :class:`~redis.commands.search.result.Result`.

    Args:
        client: The async search client that issued the command.
        command: The command name, used by redis-py to parse the reply.
        response: The raw reply returned by ``execute_command``.
        query: The built query, used to interpret the reply fields.
        duration: Elapsed time of the command, attached to the result.

    Returns:
        The parsed search result.
    """
    parsed = client._parse_results(command, response, query=query, duration=duration)
    return to_search_result(client, parsed, query, duration)


def _extract_hash_tag(key: str) -> str:
    """Extract hash tag from key. Returns empty string if no hash tag.

    Args:
        key (str): Redis key that may contain a hash tag.

    Returns:
        str: The hash tag including braces, or empty string if no hash tag.
    """
    start = key.find("{")
    if start == -1:
        return ""
    end = key.find("}", start + 1)
    if end == -1:
        return ""
    return key[start : end + 1]


def _keys_share_hash_tag(keys: list[str]) -> bool:
    """Check if all keys share the same hash tag for Redis Cluster compatibility.

    Args:
        keys (List[str]): List of Redis keys to check.

    Returns:
        bool: True if all keys share the same hash tag, False otherwise.
    """
    if not keys:
        return True

    first_tag = _extract_hash_tag(keys[0])
    return all(_extract_hash_tag(key) == first_tag for key in keys)


def is_cluster_url(url: str, **kwargs) -> bool:
    """
    Determine if the given URL and/or kwargs indicate a Redis Cluster connection.

    Args:
        url (str): The Redis connection URL.
        **kwargs: Additional keyword arguments that may indicate cluster usage.

    Returns:
        bool: True if the connection should be a cluster, False otherwise.
    """
    if "cluster" in kwargs and kwargs["cluster"]:
        return True
    if url:
        # Check if URL contains multiple hosts or has cluster flag
        if "," in url or "cluster=true" in url.lower():
            return True
    return False
