"""RedisVL clients for Redis vector sets.

A vector set is a Redis 8 data type: one key holding elements, each with a
vector and an optional JSON object of attributes, searched with an HNSW graph
by the ``V*`` commands (``VADD``, ``VSIM`` and the rest). It is a separate
storage and query model from the Query Engine behind
:class:`~redisvl.index.SearchIndex`:

- One key per set, so on a cluster a set lives on one shard.
- Cosine similarity only. ``VSIM`` scores run from 1 (identical) to 0
  (opposite) and equal ``(1 + cos) / 2``.
- Attributes are filtered with the vector set expression language, not
  RediSearch query syntax. See :mod:`redisvl.query.vector_set`.
- Not available on Active-Active databases (Redis Software and Redis Cloud).

:class:`VectorSet` and :class:`AsyncVectorSet` share their command building and
reply parsing, so the two differ only in ``await``.
"""

import json
import threading
import weakref
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

import redis.exceptions
from redis import Redis, RedisCluster
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster

from redisvl.exceptions import RedisModuleVersionError, RedisVLError
from redisvl.index.index import _close_owned_async_client, _close_owned_sync_client
from redisvl.query.vector_set import VectorSetQuery
from redisvl.redis.connection import RedisConnectionFactory, _split_from_existing_kwargs
from redisvl.schema.vector_set import VectorSetSchema
from redisvl.types import AsyncRedisClient, SyncRedisClient
from redisvl.utils.log import get_logger
from redisvl.utils.utils import lazy_import, sync_wrapper

if TYPE_CHECKING:
    from redisvl.utils.vectorize.base import BaseVectorizer

np = lazy_import("numpy")
logger = get_logger(__name__)

VRANGE_MIN_REDIS_VERSION = "8.4.0"
DEFAULT_BATCH_SIZE = 500


def _str(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _attributes(raw: Any) -> dict[str, Any]:
    if raw is None or raw == b"" or raw == "":
        return {}
    if isinstance(raw, dict):
        # redis-py's own vset() API installs a VGETATTR callback on the client
        # that already parses the JSON.
        return raw
    return json.loads(_str(raw))


def _score(raw: Any) -> float:
    return float(_str(raw)) if isinstance(raw, (bytes, str)) else float(raw)


class BaseVectorSet:
    """Command building and reply parsing shared by both clients."""

    _finalizer_close_client: Callable[[Any], None]

    def __init__(
        self,
        schema: VectorSetSchema,
        redis_client: Any = None,
        redis_url: str | None = None,
        connection_kwargs: dict[str, Any] | None = None,
        vectorizer: "BaseVectorizer | None" = None,
        owns_client: bool | None = None,
        **kwargs: Any,
    ):
        if not isinstance(schema, VectorSetSchema):
            raise ValueError("Must provide a valid VectorSetSchema object")
        self.schema = schema
        self.vectorizer: "BaseVectorizer | None" = None
        self._attach_vectorizer(vectorizer)
        self._redis_url = redis_url
        self._connection_kwargs = connection_kwargs or {}
        self._lib_name: str | None = kwargs.pop("lib_name", None)
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")
        self._client = redis_client
        self._client_was_injected = redis_client is not None
        self._validated_client = False
        self._owns_redis_client = (
            redis_client is None if owns_client is None else bool(owns_client)
        )
        self._client_finalizer: Any = None
        self._register_client_finalizer(redis_client)

    @classmethod
    def from_dict(cls, schema_dict: dict[str, Any], **kwargs: Any):
        """Create a vector set client from a schema dictionary."""
        return cls(VectorSetSchema.from_dict(schema_dict), **kwargs)

    @classmethod
    def from_yaml(cls, schema_path: str, **kwargs: Any):
        """Create a vector set client from a YAML schema file."""
        return cls(VectorSetSchema.from_yaml(schema_path), **kwargs)

    def _attach_vectorizer(self, vectorizer: "BaseVectorizer | None") -> None:
        if vectorizer is not None and vectorizer.dims != self.schema.dims:
            raise ValueError(
                f"The vectorizer produces {vectorizer.dims}-dimensional vectors "
                f"but the schema declares dims={self.schema.dims}"
            )
        self.vectorizer = vectorizer

    @staticmethod
    def _existing_kwargs(
        redis_client: Any, redis_url: str | None, kwargs: dict[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        """Split ``from_existing`` arguments the way ``SearchIndex`` does."""
        if redis_client is None and redis_url is None:
            raise ValueError("Must provide either a redis_url or redis_client")
        kwargs = dict(kwargs)
        vectorizer = kwargs.pop("vectorizer", None)
        init_kwargs, connection_kwargs = _split_from_existing_kwargs(kwargs)
        init_kwargs.update(redis_client=redis_client, redis_url=redis_url)
        if connection_kwargs:
            init_kwargs["connection_kwargs"] = connection_kwargs
        return vectorizer, init_kwargs

    def _adopt_existing(self, info: dict[str, Any], vectorizer: Any) -> None:
        """Replace the probe schema with the one recovered from ``VINFO``."""
        if not info:
            raise RedisVLError(f"No vector set found at key {self.name!r}")
        self.schema = VectorSetSchema._from_vinfo(self.name, info)
        self._attach_vectorizer(vectorizer)

    def _text_queries(self, queries: list[VectorSetQuery]) -> list[str]:
        texts = [q.text for q in queries if q.text is not None]
        if texts and self.vectorizer is None:
            raise ValueError("A text query needs a vector set with a vectorizer")
        return texts

    @staticmethod
    def _query_vectors(queries: list[VectorSetQuery], embedded: list[Any]) -> list[Any]:
        """Pair each query with its vector, taking text embeddings in order."""
        remaining = iter(embedded)
        return [next(remaining) if q.text is not None else q.vector for q in queries]

    @property
    def name(self) -> str:
        """The Redis key holding the vector set."""
        return self.schema.name

    @property
    def client(self) -> Any:
        """The underlying redis-py client, if one has been created."""
        return self._client

    def _register_client_finalizer(self, client: Any) -> None:
        # The callback must capture only the client, never self, or the
        # finalizer registry would keep this object alive forever.
        self._detach_client_finalizer()
        if client is not None and self._owns_redis_client:
            self._client_finalizer = weakref.finalize(
                self, type(self)._finalizer_close_client, client
            )

    def _detach_client_finalizer(self) -> None:
        if self._client_finalizer is not None:
            self._client_finalizer.detach()
        self._client_finalizer = None

    def _closed_client_error(self) -> RedisVLError:
        return RedisVLError(
            "This vector set was given a Redis client and that client has been "
            "closed, so there is nothing left to connect with. Build a new "
            "vector set, or pass redis_url so it can manage its own connection."
        )

    # -- command building -------------------------------------------------

    def _vector_blob(self, vector: Any) -> bytes:
        """Encode a vector as the little-endian FP32 blob ``VADD``/``VSIM`` take."""
        if isinstance(vector, (bytes, bytearray, memoryview)):
            blob = bytes(vector)
            if len(blob) != 4 * self.schema.dims:
                raise ValueError(
                    f"A bytes vector must hold {self.schema.dims} little-endian "
                    f"float32 values ({4 * self.schema.dims} bytes); got "
                    f"{len(blob)} bytes"
                )
            return blob
        arr = np.asarray(vector, dtype="<f4")
        if arr.ndim != 1 or arr.shape[0] != self.schema.dims:
            raise ValueError(
                f"Expected a vector of {self.schema.dims} values; got shape "
                f"{arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vectors must hold finite values")
        return arr.tobytes()

    def _vadd_args(
        self, element: str, vector: Any, attributes: dict[str, Any] | None
    ) -> list[Any]:
        if not isinstance(element, str) or not element:
            raise ValueError("Element ids must be non-empty strings")
        before, after = self.schema.vadd_options()
        args: list[Any] = ["VADD", self.name, *before, "FP32"]
        args += [self._vector_blob(vector), element, *after]
        if attributes is not None:
            args += ["SETATTR", self._serialise_attributes(attributes)]
        return args

    @staticmethod
    def _serialise_attributes(attributes: dict[str, Any]) -> str:
        if not isinstance(attributes, dict):
            raise TypeError("attributes must be a dict")
        # ensure_ascii=False: the server's JSON parser does not decode \uXXXX
        # escapes, so an ASCII-escaped value would never match a filter on the
        # same literal.
        return json.dumps(attributes, ensure_ascii=False, allow_nan=False)

    def _records(
        self,
        data: Iterable[dict[str, Any]],
        id_field: str,
        vector_field: str,
        attributes: list[str] | None,
        embed_field: str | None,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None,
    ) -> Iterator[tuple[str, Any, dict[str, Any], Any]]:
        """Yield ``(id, vector, attributes, text)`` per record.

        ``vector`` is None when the record is to be embedded from
        ``embed_field``; ``text`` is then the value to embed.
        """
        if embed_field is not None and self.vectorizer is None:
            raise ValueError("embed_field requires a vector set with a vectorizer")
        skip = {id_field, vector_field}
        for record in data:
            if preprocess is not None:
                record = preprocess(record)
            if not isinstance(record, dict):
                raise TypeError("Each record must be a dict")
            if id_field not in record:
                raise ValueError(f"Record is missing its id field {id_field!r}")
            element = _str(record[id_field])
            if attributes is None:
                attrs = {k: v for k, v in record.items() if k not in skip}
            else:
                attrs = {k: record[k] for k in attributes if k in record}
            vector = record.get(vector_field)
            text = None
            if vector is None:
                if embed_field is None:
                    raise ValueError(
                        f"Record {element!r} has no {vector_field!r} and no "
                        "embed_field was given"
                    )
                if embed_field not in record:
                    raise ValueError(
                        f"Record {element!r} has neither {vector_field!r} nor "
                        f"{embed_field!r}"
                    )
                text = record[embed_field]
            yield element, vector, attrs, text

    def _vsim_args(self, query: VectorSetQuery, vector: Any) -> list[Any]:
        if not isinstance(query, VectorSetQuery):
            raise TypeError("query must be a VectorSetQuery")
        args: list[Any] = ["VSIM", self.name]
        if query.element is not None:
            args += ["ELE", query.element]
        else:
            args += ["FP32", self._vector_blob(vector)]
        return args + query._vsim_options()

    # -- reply parsing ----------------------------------------------------

    @staticmethod
    def _parse_vsim(reply: Any, query: VectorSetQuery) -> list[dict[str, Any]]:
        """Parse a ``VSIM ... WITHSCORES [WITHATTRIBS]`` reply.

        RESP3 (and redis-py's own callback) give a map of element to score or
        to ``[score, attributes]``; RESP2 gives a flat array of element, score
        and, with ``WITHATTRIBS``, attributes.
        """
        rows: list[tuple[Any, Any, Any]] = []
        if isinstance(reply, dict):
            for element, value in reply.items():
                if isinstance(value, (list, tuple)):
                    rows.append(
                        (element, value[0], value[1] if len(value) > 1 else None)
                    )
                else:
                    rows.append((element, value, None))
        else:
            items = list(reply or [])
            step = 3 if query.return_attributes else 2
            if len(items) % step:
                raise RedisVLError(f"Unexpected VSIM reply shape: {reply!r}")
            for i in range(0, len(items), step):
                attrs = items[i + 2] if step == 3 else None
                rows.append((items[i], items[i + 1], attrs))

        results = []
        for element, raw_score, raw_attrs in rows:
            score = _score(raw_score)
            hit: dict[str, Any] = {
                "id": _str(element),
                "score": score,
                # Cosine distance, on the scale a COSINE SearchIndex reports.
                "vector_distance": max(0.0, 2.0 * (1.0 - score)),
            }
            if query.return_attributes:
                hit["attributes"] = _attributes(raw_attrs)
            results.append(hit)
        return results

    @staticmethod
    def _parse_info(reply: Any) -> dict[str, Any]:
        items: Iterable[tuple[Any, Any]]
        if isinstance(reply, dict):
            items = reply.items()
        else:
            flat = list(reply or [])
            items = zip(flat[0::2], flat[1::2])
        return {_str(k): (_str(v) if isinstance(v, bytes) else v) for k, v in items}

    @staticmethod
    def _parse_vector(reply: Any) -> list[float]:
        return [_score(v) for v in reply]

    def _wrap_error(self, action: str, error: Exception) -> RedisVLError:
        message = str(error)
        if action == "VRANGE" and "unknown command" in message.lower():
            return RedisModuleVersionError(
                f"Iterating a vector set uses VRANGE, which needs Redis "
                f"{VRANGE_MIN_REDIS_VERSION} or later."
            )
        if "element not found" in message:
            return RedisVLError(f"{action}: element not found in {self.name!r}")
        if "WRONGTYPE" in message:
            return RedisVLError(
                f"{action}: the key {self.name!r} holds a value that is not a "
                "vector set"
            )
        return RedisVLError(f"{action} failed: {message}")

    @staticmethod
    def _batches(items: list[Any], size: int) -> Iterator[list[Any]]:
        for i in range(0, len(items), size):
            yield items[i : i + size]

    @staticmethod
    def _check_batch_size(batch_size: int) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, dims={self.schema.dims}, "
            f"quantization={self.schema.quantization.value!r})"
        )


class VectorSet(BaseVectorSet):
    """A synchronous client for one Redis vector set.

    .. code-block:: python

        from redisvl.index import VectorSet
        from redisvl.query import VectorSetQuery
        from redisvl.query.filter import Tag

        vs = VectorSet.from_dict(
            {"name": "products", "dims": 3}, redis_url="redis://localhost:6379"
        )
        vs.load([
            {"id": "p1", "vector": [0.1, 0.2, 0.3], "genre": "jazz", "year": 1959},
            {"id": "p2", "vector": [0.3, 0.1, 0.2], "genre": "rock", "year": 1971},
        ])
        hits = vs.query(
            VectorSetQuery(vector=[0.1, 0.2, 0.3], filter_expression=Tag("genre") == "jazz")
        )
        # [{"id": "p1", "score": 1.0, "vector_distance": 0.0,
        #   "attributes": {"genre": "jazz", "year": 1959}}]

    Args:
        schema (VectorSetSchema): The vector set's key and write options.
        redis_client (Optional[Redis]): An existing sync client.
        redis_url (Optional[str]): A URL to connect to when no client is given.
        connection_kwargs (Optional[dict]): Extra client constructor arguments.
        vectorizer (Optional[BaseVectorizer]): Enables ``VectorSetQuery(text=...)``
            and ``load(..., embed_field=...)``. Its ``dims`` must match the
            schema.
        owns_client (Optional[bool]): Whether :meth:`disconnect` and garbage
            collection close the client. Defaults to owning only a client this
            object created.
    """

    _finalizer_close_client = staticmethod(_close_owned_sync_client)

    def __init__(self, schema: VectorSetSchema, redis_client: Any = None, **kwargs):
        if isinstance(redis_client, (AsyncRedis, AsyncRedisCluster)):
            raise TypeError(
                "VectorSet needs a sync Redis client; use AsyncVectorSet for "
                "async clients."
            )
        self._lock = threading.Lock()
        super().__init__(schema, redis_client=redis_client, **kwargs)

    @classmethod
    def from_existing(
        cls,
        name: str,
        redis_client: SyncRedisClient | None = None,
        redis_url: str | None = None,
        **kwargs: Any,
    ) -> "VectorSet":
        """Build a client for an existing vector set from its ``VINFO``.

        Args:
            name (str): The key of the existing vector set.
            redis_client (Optional[Redis]): An existing sync client.
            redis_url (Optional[str]): A URL to connect to when no client is
                given.
            vectorizer (Optional[BaseVectorizer]): Attached after ``VINFO``;
                its ``dims`` must match the existing set.
            owns_client (Optional[bool]): As for the constructor.
            connection_kwargs (Optional[dict]): Redis client connection args.
                Other keyword arguments are treated the same way, as in
                :meth:`SearchIndex.from_existing`.

        Raises:
            ValueError: If neither redis_url nor redis_client is given.
            RedisVLError: If the key does not hold a vector set.
        """
        vectorizer, init_kwargs = cls._existing_kwargs(redis_client, redis_url, kwargs)
        probe = cls(VectorSetSchema(name=name, dims=1), **init_kwargs)
        probe._adopt_existing(probe.info(), vectorizer)
        return probe

    @property
    def _redis_client(self) -> SyncRedisClient:
        if self._client is None:
            if self._client_was_injected and self._redis_url is None:
                raise self._closed_client_error()
            with self._lock:
                if self._client is None:
                    kwargs = {**self._connection_kwargs}
                    if self._lib_name:
                        kwargs["lib_name"] = self._lib_name
                    self._client = RedisConnectionFactory.get_redis_connection(
                        redis_url=self._redis_url, **kwargs
                    )
                    self._register_client_finalizer(self._client)
        if not self._validated_client and self._lib_name:
            RedisConnectionFactory.validate_sync_redis(self._client, self._lib_name)
            self._validated_client = True
        return self._client

    def _execute(self, action: str, *args: Any) -> Any:
        try:
            return self._redis_client.execute_command(*args)
        except redis.exceptions.ResponseError as e:
            raise self._wrap_error(action, e) from e

    def add(
        self,
        id: str,
        vector: Any,
        attributes: dict[str, Any] | None = None,
    ) -> bool:
        """Add an element, or replace the vector of an existing one.

        Attributes are replaced only when given; without them an existing
        element keeps its attributes.

        Args:
            id (str): The element id.
            vector: A list or array of ``dims`` floats, or little-endian FP32
                bytes.
            attributes (Optional[dict]): JSON-serialisable attributes.

        Returns:
            bool: True if the element was new, False if it was updated.
        """
        reply = self._execute("VADD", *self._vadd_args(id, vector, attributes))
        return bool(reply)

    def load(
        self,
        data: Iterable[dict[str, Any]],
        id_field: str = "id",
        vector_field: str = "vector",
        attributes: list[str] | None = None,
        embed_field: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> list[str]:
        """Add many elements, pipelined in batches.

        Every key of a record other than ``id_field`` and ``vector_field`` is
        stored as an attribute, unless ``attributes`` names the ones to keep.

        Args:
            data: An iterable of records (dicts).
            id_field (str): The key holding each element id. Defaults to "id".
            vector_field (str): The key holding each vector. Defaults to
                "vector".
            attributes (Optional[list[str]]): Keys to store as attributes.
                Defaults to all other keys.
            embed_field (Optional[str]): A key whose text the vectorizer embeds
                for records without a vector. Requires a vectorizer.
            batch_size (int): Elements per pipeline round trip. Defaults to 500.
            preprocess (Optional[Callable]): Applied to each record first.

        Returns:
            list[str]: The element ids, in input order.

        Raises:
            ValueError: If a record is malformed or a vector has the wrong
                dimensionality. Nothing from that batch is written.
            RedisVLError: If the server rejects a write, for example a
                quantization mismatch with an existing set.
        """
        self._check_batch_size(batch_size)
        ids: list[str] = []
        records = self._records(
            data, id_field, vector_field, attributes, embed_field, preprocess
        )
        batch: list[tuple[str, Any, dict[str, Any], Any]] = []
        for record in records:
            batch.append(record)
            if len(batch) >= batch_size:
                ids += self._write_batch(batch)
                batch = []
        if batch:
            ids += self._write_batch(batch)
        return ids

    def _write_batch(
        self, batch: list[tuple[str, Any, dict[str, Any], Any]]
    ) -> list[str]:
        texts = [text for _, vector, _, text in batch if vector is None]
        embeddings = iter(self.vectorizer.embed_many(texts) if texts else [])  # type: ignore[union-attr]
        commands = [
            self._vadd_args(
                element, vector if vector is not None else next(embeddings), attrs
            )
            for element, vector, attrs, _ in batch
        ]
        with self._redis_client.pipeline(transaction=False) as pipe:
            for args in commands:
                pipe.execute_command(*args)
            replies = pipe.execute(raise_on_error=False)
        for reply in replies:
            if isinstance(reply, Exception):
                raise self._wrap_error("VADD", reply) from reply
        return [element for element, _, _, _ in batch]

    def set_attributes(self, id: str, attributes: dict[str, Any] | None) -> bool:
        """Replace an element's attributes; None removes them.

        Returns:
            bool: True if the element exists.
        """
        payload = "" if attributes is None else self._serialise_attributes(attributes)
        try:
            return bool(self._execute("VSETATTR", "VSETATTR", self.name, id, payload))
        except RedisVLError as e:
            if "not found" in str(e):
                return False
            raise

    def fetch(self, id: str, with_vector: bool = False) -> dict[str, Any] | None:
        """Return an element's attributes, and optionally its vector.

        The vector is the server's reconstruction (``VEMB``), which is
        approximate under ``q8`` and ``bin`` quantisation.

        Returns:
            Optional[dict]: ``{"id", "attributes"[, "vector"]}``, or None if the
            element does not exist.

        Raises:
            RedisVLError: If the server rejects one of the reads, such as
                ``VEMB`` under an ACL that forbids it.
        """
        with self._redis_client.pipeline(transaction=False) as pipe:
            pipe.execute_command("VISMEMBER", self.name, id)
            pipe.execute_command("VGETATTR", self.name, id)
            if with_vector:
                pipe.execute_command("VEMB", self.name, id)
            replies = pipe.execute(raise_on_error=False)
        if not replies[0] or isinstance(replies[0], Exception):
            if isinstance(replies[0], Exception):
                raise self._wrap_error("fetch", replies[0])
            return None
        result: dict[str, Any] = {"id": id, "attributes": _attributes(replies[1])}
        if with_vector:
            if isinstance(replies[2], Exception):
                raise self._wrap_error("VEMB", replies[2])
            if replies[2] is None:
                # Removed by another client between the pipelined commands.
                return None
            result["vector"] = self._parse_vector(replies[2])
        return result

    def contains(self, id: str) -> bool:
        """Whether the element exists (``VISMEMBER``)."""
        return bool(self._execute("VISMEMBER", "VISMEMBER", self.name, id))

    def drop(self, ids: str | list[str]) -> int:
        """Remove elements by id.

        Returns:
            int: How many of them existed and were removed.
        """
        ids = [ids] if isinstance(ids, str) else list(ids)
        if not ids:
            return 0
        with self._redis_client.pipeline(transaction=False) as pipe:
            for element in ids:
                pipe.execute_command("VREM", self.name, element)
            replies = pipe.execute(raise_on_error=False)
        for reply in replies:
            if isinstance(reply, Exception):
                raise self._wrap_error("VREM", reply) from reply
        return sum(1 for reply in replies if reply)

    def count(self) -> int:
        """The number of elements (``VCARD``); 0 if the set does not exist."""
        return int(self._execute("VCARD", "VCARD", self.name) or 0)

    def exists(self) -> bool:
        """Whether the key holds a vector set."""
        return _str(self._redis_client.type(self.name)) == "vectorset"

    def info(self) -> dict[str, Any]:
        """The decoded ``VINFO`` reply; empty if the set does not exist."""
        return self._parse_info(self._execute("VINFO", "VINFO", self.name))

    def delete(self) -> bool:
        """Delete the whole vector set key.

        Returns:
            bool: True if the key existed.
        """
        if self._redis_client.exists(self.name) and not self.exists():
            raise RedisVLError(
                f"Refusing to delete {self.name!r}: it is not a vector set"
            )
        return bool(self._redis_client.delete(self.name))

    def iter_ids(self, batch_size: int = DEFAULT_BATCH_SIZE) -> Iterator[str]:
        """Iterate over every element id in lexicographic order (``VRANGE``).

        Needs Redis 8.4 or later. Elements added or removed during iteration
        may or may not be returned.
        """
        self._check_batch_size(batch_size)
        start = "-"
        while True:
            reply = self._execute("VRANGE", "VRANGE", self.name, start, "+", batch_size)
            page = [_str(e) for e in reply or []]
            yield from page
            if len(page) < batch_size:
                return
            start = "(" + page[-1]

    def _query_vector(self, query: VectorSetQuery) -> Any:
        if query.text is None:
            return query.vector
        if self.vectorizer is None:
            raise ValueError("A text query needs a vector set with a vectorizer")
        return self.vectorizer.embed(query.text)

    def query(self, query: VectorSetQuery) -> list[dict[str, Any]]:
        """Run a similarity query.

        Returns:
            list[dict]: Hits in descending ``score`` order, each
            ``{"id", "score", "vector_distance"[, "attributes"]}``. ``score``
            is the server's similarity in [0, 1]; ``vector_distance`` is
            ``2 * (1 - score)``, the cosine distance a COSINE SearchIndex
            reports.
        """
        args = self._vsim_args(query, self._query_vector(query))
        return self._parse_vsim(self._execute("VSIM", *args), query)

    def batch_query(self, queries: list[VectorSetQuery]) -> list[list[dict[str, Any]]]:
        """Run several queries in one pipelined round trip.

        Text queries are embedded together with one ``embed_many`` call.
        """
        texts = self._text_queries(queries)
        embedded = self.vectorizer.embed_many(texts) if texts else []  # type: ignore[union-attr]
        vectors = self._query_vectors(queries, embedded)
        args = [self._vsim_args(q, v) for q, v in zip(queries, vectors)]
        with self._redis_client.pipeline(transaction=False) as pipe:
            for command in args:
                pipe.execute_command(*command)
            replies = pipe.execute(raise_on_error=False)
        results = []
        for query, reply in zip(queries, replies):
            if isinstance(reply, Exception):
                raise self._wrap_error("VSIM", reply) from reply
            results.append(self._parse_vsim(reply, query))
        return results

    def disconnect(self) -> None:
        """Close the client if this object owns it."""
        if not self._owns_redis_client:
            return
        self._detach_client_finalizer()
        if self._client is not None:
            self._client.close()
        self._client = None

    def __enter__(self) -> "VectorSet":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()


class AsyncVectorSet(BaseVectorSet):
    """An asynchronous client for one Redis vector set.

    Mirrors :class:`VectorSet`; every method is a coroutine and
    :meth:`iter_ids` is an async iterator.
    """

    _finalizer_close_client = staticmethod(_close_owned_async_client)

    def __init__(self, schema: VectorSetSchema, redis_client: Any = None, **kwargs):
        if isinstance(redis_client, (Redis, RedisCluster)):
            raise TypeError(
                "AsyncVectorSet needs an async Redis client; use VectorSet for "
                "sync clients."
            )
        import asyncio

        self._lock = asyncio.Lock()
        super().__init__(schema, redis_client=redis_client, **kwargs)

    @classmethod
    async def from_existing(
        cls,
        name: str,
        redis_client: AsyncRedisClient | None = None,
        redis_url: str | None = None,
        **kwargs: Any,
    ) -> "AsyncVectorSet":
        """Async version of :meth:`VectorSet.from_existing`."""
        vectorizer, init_kwargs = cls._existing_kwargs(redis_client, redis_url, kwargs)
        probe = cls(VectorSetSchema(name=name, dims=1), **init_kwargs)
        probe._adopt_existing(await probe.info(), vectorizer)
        return probe

    async def _get_client(self) -> AsyncRedisClient:
        if self._client is None:
            if self._client_was_injected and self._redis_url is None:
                raise self._closed_client_error()
            async with self._lock:
                if self._client is None:
                    kwargs = {**self._connection_kwargs}
                    if self._redis_url:
                        kwargs["redis_url"] = self._redis_url
                    if self._lib_name:
                        kwargs["lib_name"] = self._lib_name
                    self._client = await RedisConnectionFactory._get_aredis_connection(
                        **kwargs
                    )
                    self._register_client_finalizer(self._client)
        if not self._validated_client and self._lib_name:
            await RedisConnectionFactory.validate_async_redis(
                self._client, self._lib_name
            )
            self._validated_client = True
        return self._client

    async def _execute(self, action: str, *args: Any) -> Any:
        client = await self._get_client()
        try:
            return await client.execute_command(*args)
        except redis.exceptions.ResponseError as e:
            raise self._wrap_error(action, e) from e

    async def add(
        self, id: str, vector: Any, attributes: dict[str, Any] | None = None
    ) -> bool:
        """Async version of :meth:`VectorSet.add`."""
        reply = await self._execute("VADD", *self._vadd_args(id, vector, attributes))
        return bool(reply)

    async def load(
        self,
        data: Iterable[dict[str, Any]],
        id_field: str = "id",
        vector_field: str = "vector",
        attributes: list[str] | None = None,
        embed_field: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> list[str]:
        """Async version of :meth:`VectorSet.load`."""
        self._check_batch_size(batch_size)
        ids: list[str] = []
        batch: list[tuple[str, Any, dict[str, Any], Any]] = []
        for record in self._records(
            data, id_field, vector_field, attributes, embed_field, preprocess
        ):
            batch.append(record)
            if len(batch) >= batch_size:
                ids += await self._write_batch(batch)
                batch = []
        if batch:
            ids += await self._write_batch(batch)
        return ids

    async def _write_batch(
        self, batch: list[tuple[str, Any, dict[str, Any], Any]]
    ) -> list[str]:
        texts = [text for _, vector, _, text in batch if vector is None]
        embedded = await self.vectorizer.aembed_many(texts) if texts else []  # type: ignore[union-attr]
        embeddings = iter(embedded)
        commands = [
            self._vadd_args(
                element, vector if vector is not None else next(embeddings), attrs
            )
            for element, vector, attrs, _ in batch
        ]
        client = await self._get_client()
        async with client.pipeline(transaction=False) as pipe:
            for args in commands:
                pipe.execute_command(*args)
            replies = await pipe.execute(raise_on_error=False)
        for reply in replies:
            if isinstance(reply, Exception):
                raise self._wrap_error("VADD", reply) from reply
        return [element for element, _, _, _ in batch]

    async def set_attributes(self, id: str, attributes: dict[str, Any] | None) -> bool:
        """Async version of :meth:`VectorSet.set_attributes`."""
        payload = "" if attributes is None else self._serialise_attributes(attributes)
        try:
            return bool(
                await self._execute("VSETATTR", "VSETATTR", self.name, id, payload)
            )
        except RedisVLError as e:
            if "not found" in str(e):
                return False
            raise

    async def fetch(self, id: str, with_vector: bool = False) -> dict[str, Any] | None:
        """Async version of :meth:`VectorSet.fetch`."""
        client = await self._get_client()
        async with client.pipeline(transaction=False) as pipe:
            pipe.execute_command("VISMEMBER", self.name, id)
            pipe.execute_command("VGETATTR", self.name, id)
            if with_vector:
                pipe.execute_command("VEMB", self.name, id)
            replies = await pipe.execute(raise_on_error=False)
        if not replies[0] or isinstance(replies[0], Exception):
            if isinstance(replies[0], Exception):
                raise self._wrap_error("fetch", replies[0])
            return None
        result: dict[str, Any] = {"id": id, "attributes": _attributes(replies[1])}
        if with_vector:
            if isinstance(replies[2], Exception):
                raise self._wrap_error("VEMB", replies[2])
            if replies[2] is None:
                # Removed by another client between the pipelined commands.
                return None
            result["vector"] = self._parse_vector(replies[2])
        return result

    async def contains(self, id: str) -> bool:
        """Async version of :meth:`VectorSet.contains`."""
        return bool(await self._execute("VISMEMBER", "VISMEMBER", self.name, id))

    async def drop(self, ids: str | list[str]) -> int:
        """Async version of :meth:`VectorSet.drop`."""
        ids = [ids] if isinstance(ids, str) else list(ids)
        if not ids:
            return 0
        client = await self._get_client()
        async with client.pipeline(transaction=False) as pipe:
            for element in ids:
                pipe.execute_command("VREM", self.name, element)
            replies = await pipe.execute(raise_on_error=False)
        for reply in replies:
            if isinstance(reply, Exception):
                raise self._wrap_error("VREM", reply) from reply
        return sum(1 for reply in replies if reply)

    async def count(self) -> int:
        """Async version of :meth:`VectorSet.count`."""
        return int(await self._execute("VCARD", "VCARD", self.name) or 0)

    async def exists(self) -> bool:
        """Async version of :meth:`VectorSet.exists`."""
        client = await self._get_client()
        return _str(await client.type(self.name)) == "vectorset"

    async def info(self) -> dict[str, Any]:
        """Async version of :meth:`VectorSet.info`."""
        return self._parse_info(await self._execute("VINFO", "VINFO", self.name))

    async def delete(self) -> bool:
        """Async version of :meth:`VectorSet.delete`."""
        client = await self._get_client()
        if await client.exists(self.name) and not await self.exists():
            raise RedisVLError(
                f"Refusing to delete {self.name!r}: it is not a vector set"
            )
        return bool(await client.delete(self.name))

    async def iter_ids(
        self, batch_size: int = DEFAULT_BATCH_SIZE
    ) -> AsyncIterator[str]:
        """Async version of :meth:`VectorSet.iter_ids`."""
        self._check_batch_size(batch_size)
        start = "-"
        while True:
            reply = await self._execute(
                "VRANGE", "VRANGE", self.name, start, "+", batch_size
            )
            page = [_str(e) for e in reply or []]
            for element in page:
                yield element
            if len(page) < batch_size:
                return
            start = "(" + page[-1]

    async def _query_vector(self, query: VectorSetQuery) -> Any:
        if query.text is None:
            return query.vector
        if self.vectorizer is None:
            raise ValueError("A text query needs a vector set with a vectorizer")
        return await self.vectorizer.aembed(query.text)

    async def query(self, query: VectorSetQuery) -> list[dict[str, Any]]:
        """Async version of :meth:`VectorSet.query`."""
        args = self._vsim_args(query, await self._query_vector(query))
        return self._parse_vsim(await self._execute("VSIM", *args), query)

    async def batch_query(
        self, queries: list[VectorSetQuery]
    ) -> list[list[dict[str, Any]]]:
        """Async version of :meth:`VectorSet.batch_query`."""
        texts = self._text_queries(queries)
        embedded = await self.vectorizer.aembed_many(texts) if texts else []  # type: ignore[union-attr]
        vectors = self._query_vectors(queries, embedded)
        args = [self._vsim_args(q, v) for q, v in zip(queries, vectors)]
        client = await self._get_client()
        async with client.pipeline(transaction=False) as pipe:
            for command in args:
                pipe.execute_command(*command)
            replies = await pipe.execute(raise_on_error=False)
        results = []
        for query, reply in zip(queries, replies):
            if isinstance(reply, Exception):
                raise self._wrap_error("VSIM", reply) from reply
            results.append(self._parse_vsim(reply, query))
        return results

    async def disconnect(self) -> None:
        """Close the client if this object owns it."""
        if not self._owns_redis_client:
            return
        self._detach_client_finalizer()
        if self._client is not None:
            await self._client.aclose()
        self._client = None

    def disconnect_sync(self) -> None:
        """Close an owned client from synchronous code.

        Does nothing if a loop is already running; use :meth:`disconnect`
        there.
        """
        if self._client is None or not self._owns_redis_client:
            return
        sync_wrapper(self.disconnect)()

    async def __aenter__(self) -> "AsyncVectorSet":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()
