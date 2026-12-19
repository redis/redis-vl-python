from typing import Any
from warnings import warn

from pydantic import ValidationError
from redis import Redis

from redisvl.extensions.cache.llm import _telemetry
from redisvl.extensions.cache.llm.base import BaseLLMCache
from redisvl.extensions.cache.llm.schema import (
    CacheEntry,
    CacheHit,
    SemanticCacheIndexSchema,
    validate_vector_index_config,
)
from redisvl.extensions.constants import (
    CACHE_VECTOR_FIELD_NAME,
    CREATE_INDEX_OVERWRITE_CONFLICT,
    ENTRY_ID_FIELD_NAME,
    EXTERNAL_INDEX_DROP_CONFLICT,
    INSERTED_AT_FIELD_NAME,
    METADATA_FIELD_NAME,
    PROMPT_FIELD_NAME,
    REDIS_KEY_FIELD_NAME,
    RESPONSE_FIELD_NAME,
    UPDATED_AT_FIELD_NAME,
    implicit_vectorizer_deprecation,
)
from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import FilterExpression
from redisvl.redis.utils import hashify
from redisvl.utils.log import get_logger
from redisvl.utils.utils import (
    MAX_COSINE_DISTANCE,
    current_timestamp,
    deprecated_argument,
    serialize,
    validate_distance_threshold,
    validate_vector_dims,
)
from redisvl.utils.vectorize.base import BaseVectorizer
from redisvl.utils.vectorize.text.huggingface import HFTextVectorizer

logger = get_logger("[RedisVL]")

# Used only when the caller passes no vectorizer, which is deprecated. It stays
# at the model existing caches were written with until the fallback is removed.
DEFAULT_VECTORIZER_MODEL = "redis/langcache-embed-v1"


class SemanticCache(BaseLLMCache):
    """Semantic Cache for Large Language Models."""

    _index: SearchIndex
    _aindex: AsyncSearchIndex | None = None

    @deprecated_argument("dtype", "vectorizer")
    def __init__(
        self,
        name: str = "llmcache",
        distance_threshold: float = 0.1,
        ttl: int | None = None,
        vectorizer: BaseVectorizer | None = None,
        filterable_fields: list[dict[str, Any]] | None = None,
        redis_client: Redis | None = None,
        redis_url: str = "redis://localhost:6379",
        connection_kwargs: dict[str, Any] | None = None,
        overwrite: bool = False,
        create_index: bool = True,
        refresh_ttl_on_hit: bool = True,
        vector_index_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        """Semantic Cache for Large Language Models.

        Args:
            name (str, optional): The name of the semantic cache search index.
                Defaults to "llmcache".
            distance_threshold (float, optional): Semantic distance threshold for the
                cache in Redis COSINE units [0-2], where lower values indicate stricter
                matching. The threshold is compared with the
                distance Redis reports, which on FLOAT16 and BFLOAT16 vectors can
                fall a little outside [0-2], so 0 and 2 are not exact at the edges. Defaults to 0.1.
            ttl (Optional[int], optional): The time-to-live for records cached
                in Redis. Defaults to None.
            vectorizer (Optional[BaseVectorizer], optional): The vectorizer for the cache.
                Pass one explicitly. Omitting it is deprecated: it falls back to
                ``HFTextVectorizer(model="redis/langcache-embed-v1")``
                with a ``DeprecationWarning``, and a future major release will make it
                required. Data already stored under the fallback only matches queries
                embedded with that same model.
            filterable_fields (Optional[List[Dict[str, Any]]]): An optional list of RedisVL fields
                that can be used to customize cache retrieval with filters.
            redis_client(Optional[Redis], optional): A redis client connection instance.
                Defaults to None.
            redis_url (str, optional): The redis url. Defaults to redis://localhost:6379.
            connection_kwargs (Dict[str, Any]): The connection arguments
                for the redis client. Defaults to empty {}.
            overwrite (bool): Whether or not to force overwrite the schema for
                the semantic cache index. Defaults to false.
            create_index (bool): Whether RedisVL creates and validates the index.
                When True, the constructor runs ``FT.INFO`` to check whether the
                index exists, compares the live schema against this one, and runs
                ``FT.CREATE`` if it is absent. When False it does none of these
                and issues no index command at all: the index must already exist
                with a compatible schema, including a COSINE vector field, since
                thresholds are COSINE distances. A live index whose prefix or storage
                type differs from this schema is not detected and produces empty
                results rather than an error. Use this when the index is managed
                externally, or when the credential cannot run ``FT.INFO``. See
                :doc:`/user_guide/installation` for the ACL details. Defaults to
                true.
            refresh_ttl_on_hit (bool): Whether cache hits refresh matched
                entries' TTL by default. Defaults to True.
            vector_index_config (Optional[Dict[str, Any]]): The vector index
                algorithm and its settings. ``algorithm`` is ``"flat"``,
                ``"hnsw"`` or ``"svs-vamana"``; the other keys are that
                algorithm's settings, with the same names and defaults as in an
                index schema (for HNSW: ``m``, ``ef_construction``,
                ``ef_runtime`` and ``epsilon``). The cache sets ``dims``,
                ``datatype`` and ``distance_metric`` itself. FLAT finds the
                exact nearest entries. HNSW and SVS-VAMANA keep lookups fast
                on large caches, and find approximate nearest entries: raise
                ``ef_runtime`` (HNSW) or ``search_window_size`` (SVS-VAMANA)
                for more accurate hits. The config is fixed when the index is
                created: connecting to an existing cache with a different
                algorithm or graph setting raises the schema mismatch error
                below unless ``overwrite=True``. Redis does not report
                ``ef_runtime``, ``epsilon``, ``search_window_size``,
                ``block_size``, ``initial_cap``, ``compression`` or ``reduce``
                for an existing index, so a change to these is not detected
                and the index keeps the values it was created with; pass
                ``overwrite=True`` to rebuild it with new ones. Defaults to
                None, which uses FLAT.

        Raises:
            TypeError: If an invalid vectorizer is provided.
            TypeError: If the TTL value is not an int.
            TypeError: If the threshold is not a real number, or is a bool.
            ValueError: If the threshold is not between 0 and 2 (Redis COSINE
                distance), or is NaN.
            ValueError: If existing schema does not match new schema and overwrite is False.
            ValueError: If both create_index is False and overwrite is True.
            TypeError: If vector_index_config is not a dict, or its algorithm
                is not a string.
            ValueError: If vector_index_config names an unknown algorithm or
                setting, sets dims, datatype or distance_metric, or has an
                invalid value.

        .. code-block:: python

            from redisvl.extensions.cache.llm import SemanticCache
            from redisvl.utils.vectorize import HFTextVectorizer

            vectorizer = HFTextVectorizer(model="redis/langcache-embed-v2")

            # RedisVL creates the index if it is missing
            cache = SemanticCache(
                name="llmcache",
                vectorizer=vectorizer,
                redis_url="redis://localhost:6379",
            )

            # the index is managed externally, or this credential cannot run
            # FT.INFO -- assume the index exists and issue no index command.
            # The vectorizer must be the model that populated the index.
            cache = SemanticCache(
                name="llmcache",
                vectorizer=vectorizer,
                redis_url="redis://localhost:6379",
                create_index=False,
            )

            # a large cache: HNSW keeps lookups fast as the cache grows
            cache = SemanticCache(
                name="large_llmcache",
                vectorizer=vectorizer,
                redis_url="redis://localhost:6379",
                vector_index_config={
                    "algorithm": "hnsw",
                    "m": 16,
                    "ef_construction": 200,
                    "ef_runtime": 10,
                },
            )
        """
        connection_kwargs = connection_kwargs or {}
        if not create_index and overwrite:
            raise ValueError(CREATE_INDEX_OVERWRITE_CONFLICT)
        # Refuse a bad threshold or index config before loading the default
        # vectorizer.
        validate_distance_threshold(
            distance_threshold, max_distance=MAX_COSINE_DISTANCE
        )
        validate_vector_index_config(vector_index_config)

        # Call parent class with all shared parameters
        super().__init__(
            name=name,
            ttl=ttl,
            redis_client=redis_client,
            redis_url=redis_url,
            connection_kwargs=connection_kwargs,
        )

        self.refresh_ttl_on_hit = refresh_ttl_on_hit

        # Handle the deprecated dtype parameter
        dtype = kwargs.pop("dtype", None)

        # Set up vectorizer - either use the provided one or create a default
        if vectorizer:
            if not isinstance(vectorizer, BaseVectorizer):
                raise TypeError("Must provide a valid redisvl.vectorizer class.")
            if dtype and vectorizer.dtype != dtype:
                raise ValueError(
                    f"Provided dtype {dtype} does not match vectorizer dtype {vectorizer.dtype}"
                )
            self._vectorizer = vectorizer
        else:
            warn(
                implicit_vectorizer_deprecation(
                    "SemanticCache", DEFAULT_VECTORIZER_MODEL, dtype, kwargs
                ),
                DeprecationWarning,
                stacklevel=3,
            )
            vectorizer_kwargs = kwargs

            if dtype:
                vectorizer_kwargs.update(dtype=dtype)

            self._vectorizer = HFTextVectorizer(
                model=DEFAULT_VECTORIZER_MODEL,
                **vectorizer_kwargs,
            )

        # Set threshold for semantic matching
        self.set_threshold(distance_threshold)

        # Define the fields to return in search results
        self.return_fields = [
            ENTRY_ID_FIELD_NAME,
            PROMPT_FIELD_NAME,
            RESPONSE_FIELD_NAME,
            INSERTED_AT_FIELD_NAME,
            UPDATED_AT_FIELD_NAME,
            METADATA_FIELD_NAME,
        ]

        # Create semantic cache schema and index
        schema = SemanticCacheIndexSchema.from_params(
            name,
            name,
            self._vectorizer.dims,  # type: ignore
            self._vectorizer.dtype,
            vector_index_config,
        )
        schema = self._modify_schema(schema, filterable_fields)

        # Initialize the search index
        self._index = SearchIndex(
            schema=schema,
            redis_client=self._redis_client,
            redis_url=self.redis_kwargs["redis_url"],
            connection_kwargs=self.redis_kwargs["connection_kwargs"] or None,
        )
        self._aindex = None

        # Check for existing cache index and handle schema mismatch
        self.overwrite = overwrite
        self._create_index = create_index

        if create_index:
            if not self.overwrite and self._index.exists():
                existing_index = SearchIndex.from_existing(
                    name, redis_client=self._index._redis_client
                )
                if not schema.matches_existing(existing_index.schema):
                    raise ValueError(
                        f"Existing index {name} schema does not match the user provided schema for the semantic cache. "
                        "If you wish to overwrite the index schema, set overwrite=True during initialization."
                    )

            # Create the search index in Redis
            self._index.create(overwrite=self.overwrite, drop=False)
        else:
            logger.debug(
                f"create_index=False: assuming index {name!r} exists over prefix "
                f"{schema.index.prefix!r} with {self._vectorizer.dims} vector "
                "dimensions. Its schema is not verified."
            )

    def __repr__(self) -> str:
        return (
            f"SemanticCache(name={self.name!r}, "
            f"distance_threshold={self.distance_threshold}, ttl={self.ttl})"
        )

    def _modify_schema(
        self,
        schema: SemanticCacheIndexSchema,
        filterable_fields: list[dict[str, Any]] | None = None,
    ) -> SemanticCacheIndexSchema:
        """Modify the base cache schema using the provided filterable fields"""

        if filterable_fields is not None:
            protected_field_names = set(self.return_fields + [REDIS_KEY_FIELD_NAME])
            for filter_field in filterable_fields:
                field_name = filter_field["name"]
                if field_name in protected_field_names:
                    raise ValueError(
                        f"{field_name} is a reserved field name for the semantic cache schema"
                    )
                # Add to schema
                schema.add_field(filter_field)
                # Add to return fields too
                self.return_fields.append(field_name)

        return schema

    async def _get_async_index(self) -> AsyncSearchIndex:
        """Lazily construct the async search index class."""
        # Construct async index if necessary
        if self._aindex is None:
            async_client = await self._get_async_redis_client()
            self._aindex = AsyncSearchIndex(
                schema=self._index.schema,
                redis_client=async_client,
                redis_url=self.redis_kwargs["redis_url"],
                connection_kwargs=self.redis_kwargs["connection_kwargs"] or None,
            )
        return self._aindex

    @property
    def index(self) -> SearchIndex:
        """The underlying SearchIndex for the cache.

        Returns:
            SearchIndex: The search index.
        """
        return self._index

    @property
    def aindex(self) -> AsyncSearchIndex | None:
        """The underlying AsyncSearchIndex for the cache.

        Returns:
            AsyncSearchIndex: The async search index.
        """
        return self._aindex

    @property
    def distance_threshold(self) -> float:
        """The semantic distance threshold for the cache.

        Returns:
            float: The semantic distance threshold.
        """
        return self._distance_threshold

    def set_threshold(self, distance_threshold: float) -> None:
        """Sets the semantic distance threshold for the cache.

        Args:
            distance_threshold (float): The semantic distance threshold for
                the cache.

        Raises:
            TypeError: If the threshold is not a real number, or is a bool.
            ValueError: If the threshold is not between 0 and 2 (Redis COSINE
                distance), or is NaN.
        """
        self._distance_threshold = validate_distance_threshold(
            distance_threshold, max_distance=MAX_COSINE_DISTANCE
        )

    def delete(self) -> None:
        """Delete the cache and its index entirely.

        Raises:
            ValueError: If ``create_index=False``. Use :meth:`clear` to
                empty the cache and leave the index standing.
        """
        if not self._create_index:
            raise ValueError(EXTERNAL_INDEX_DROP_CONFLICT)
        self._index.delete(drop=True)

    async def adelete(self) -> None:
        """Async delete the cache and its index entirely.

        Raises:
            ValueError: If ``create_index=False``. See :meth:`delete`.
        """
        if not self._create_index:
            raise ValueError(EXTERNAL_INDEX_DROP_CONFLICT)
        aindex = await self._get_async_index()
        await aindex.delete(drop=True)

    def clear(self) -> None:
        """Delete every cache entry, leaving the index in place.

        Clears by key prefix, not by index membership, so it removes every key
        under ``{name}:`` and nothing outside it. Available under
        ``create_index=False``; dropping the index is :meth:`delete`.

        Warning:
            Under ``create_index=False`` the prefix is unverified, so this can
            delete keys the index never covered and miss entries it does. See
            :doc:`/user_guide/installation`.
        """
        super().clear()

    async def aclear(self) -> None:
        """Async delete every cache entry, leaving the index in place.

        See :meth:`clear` for the caveats, which apply identically here.
        """
        await super().aclear()

    @_telemetry.operation("drop")
    def drop(self, ids: list[str] | None = None, keys: list[str] | None = None) -> None:
        """Drop specific entries from the cache by ID or Redis key.

        Args:
            ids (Optional[List[str]]): List of entry IDs to remove from the cache.
                Entry IDs are the unique identifiers without the cache prefix.
            keys (Optional[List[str]]): List of full Redis keys to remove from the cache.
                Keys are the complete Redis keys including the cache prefix.

        Note:
            At least one of ids or keys must be provided.

        Raises:
            ValueError: If neither ids nor keys is provided.
        """
        if ids is None and keys is None:
            raise ValueError("At least one of ids or keys must be provided.")

        # Convert entry IDs to full Redis keys if provided
        if ids is not None:
            self._index.drop_keys([self._index.key(id) for id in ids])
        if keys is not None:
            self._index.drop_keys(keys)

    @_telemetry.operation("drop")
    async def adrop(
        self, ids: list[str] | None = None, keys: list[str] | None = None
    ) -> None:
        """Async drop specific entries from the cache by ID or Redis key.

        Args:
            ids (Optional[List[str]]): List of entry IDs to remove from the cache.
                Entry IDs are the unique identifiers without the cache prefix.
            keys (Optional[List[str]]): List of full Redis keys to remove from the cache.
                Keys are the complete Redis keys including the cache prefix.

        Note:
            At least one of ids or keys must be provided.

        Raises:
            ValueError: If neither ids nor keys is provided.
        """
        aindex = await self._get_async_index()

        if ids is None and keys is None:
            raise ValueError("At least one of ids or keys must be provided.")

        # Convert entry IDs to full Redis keys if provided
        if ids is not None:
            await aindex.drop_keys([self._index.key(id) for id in ids])
        if keys is not None:
            await aindex.drop_keys(keys)

    def _vectorize_prompt(self, prompt: str | None) -> list[float]:
        """Converts a text prompt to its vector representation using the
        configured vectorizer."""
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        result = self._vectorizer.embed(prompt)
        return result  # type: ignore

    async def _avectorize_prompt(self, prompt: str | None) -> list[float]:
        """Converts a text prompt to its vector representation using the
        configured vectorizer."""
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        result = await self._vectorizer.aembed(prompt)
        return result  # type: ignore

    def _check_vector_dims(self, vector: list[float]):
        """Checks the size of the provided vector and raises an error if it
        doesn't match the search index vector dimensions."""
        schema_vector_dims = self._index.schema.fields[
            CACHE_VECTOR_FIELD_NAME
        ].attrs.dims  # type: ignore
        validate_vector_dims(len(vector), schema_vector_dims)

    @_telemetry.operation("check", lookup=True)
    def check(
        self,
        prompt: str | None = None,
        vector: list[float] | None = None,
        num_results: int = 1,
        return_fields: list[str] | None = None,
        filter_expression: FilterExpression | None = None,
        distance_threshold: float | None = None,
        *,
        refresh_ttl: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Checks the semantic cache for results similar to the specified prompt
        or vector.

        This method searches the cache using vector similarity with
        either a raw text prompt (converted to a vector) or a provided vector as
        input. It checks for semantically similar prompts and fetches the cached
        LLM responses.

        Args:
            prompt (Optional[str], optional): The text prompt to search for in
                the cache.
            vector (Optional[List[float]], optional): The vector representation
                of the prompt to search for in the cache.
            num_results (int, optional): The number of cached results to return.
                Defaults to 1.
            return_fields (Optional[List[str]], optional): The fields to include
                in each returned result. If None, defaults to all available
                fields in the cached entry.
            filter_expression (Optional[FilterExpression]) : Optional filter expression
                that can be used to filter cache results. Defaults to None and
                the full cache will be searched.
            distance_threshold (Optional[float]): The threshold for semantic
                vector distance, in Redis COSINE units [0-2]. Defaults to None,
                which uses the cache's threshold.
            refresh_ttl (Optional[bool]): Whether this cache hit should refresh
                matched entries' TTL. If None, uses the cache-level
                refresh_ttl_on_hit setting.

        Returns:
            List[Dict[str, Any]]: A list of dicts containing the requested
                return fields for each similar cached response.

        Raises:
            ValueError: If neither a `prompt` nor a `vector` is specified.
            ValueError: if 'vector' has incorrect dimensions.
            TypeError: If `return_fields` is not a list when provided.
            TypeError: If `distance_threshold` is not a real number, or is a bool.
            ValueError: If `distance_threshold` is not between 0 and 2, or is NaN.

        .. code-block:: python

            response = cache.check(
                prompt="What is the capital city of France?"
            )
        """
        if not any([prompt, vector]):
            raise ValueError("Either prompt or vector must be specified.")
        if return_fields and not isinstance(return_fields, list):
            raise TypeError("Return fields must be a list of values.")

        # Use overrides or defaults. Note: 0 is a valid distance threshold
        # (exact match only), so only fall back on None.
        if distance_threshold is None:
            distance_threshold = self._distance_threshold
        else:
            distance_threshold = validate_distance_threshold(
                distance_threshold, max_distance=MAX_COSINE_DISTANCE
            )

        # Vectorize prompt if not provided
        if vector is None and prompt is not None:
            vector = self._vectorize_prompt(prompt)

        # Validate the vector dimensions
        if vector is not None:
            self._check_vector_dims(vector)
        else:
            raise ValueError("Failed to generate a valid vector for the query.")

        # Search the cache!
        query = self._build_check_query(vector, num_results, filter_expression)
        with _telemetry.retrieval(
            self._index.name, num_results, distance_threshold
        ) as span:
            candidates = self._index.query(query)
            redis_keys, cache_hits = self._process_cache_results(
                self._within_threshold(candidates, distance_threshold),
                return_fields,
            )
            _telemetry.record_lookup(span, candidates, prompt)

        if self._should_refresh_ttl(refresh_ttl):
            self._expire_many(redis_keys)
        _telemetry.record_nearest_distance(self.name, candidates, cache_hits)

        return cache_hits

    @_telemetry.operation("check", lookup=True)
    async def acheck(
        self,
        prompt: str | None = None,
        vector: list[float] | None = None,
        num_results: int = 1,
        return_fields: list[str] | None = None,
        filter_expression: FilterExpression | None = None,
        distance_threshold: float | None = None,
        *,
        refresh_ttl: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Async check the semantic cache for results similar to the specified prompt
        or vector.

        This method searches the cache using vector similarity with
        either a raw text prompt (converted to a vector) or a provided vector as
        input. It checks for semantically similar prompts and fetches the cached
        LLM responses.

        Args:
            prompt (Optional[str], optional): The text prompt to search for in
                the cache.
            vector (Optional[List[float]], optional): The vector representation
                of the prompt to search for in the cache.
            num_results (int, optional): The number of cached results to return.
                Defaults to 1.
            return_fields (Optional[List[str]], optional): The fields to include
                in each returned result. If None, defaults to all available
                fields in the cached entry.
            filter_expression (Optional[FilterExpression]) : Optional filter expression
                that can be used to filter cache results. Defaults to None and
                the full cache will be searched.
            distance_threshold (Optional[float]): The threshold for semantic
                vector distance, in Redis COSINE units [0-2]. Defaults to None,
                which uses the cache's threshold.
            refresh_ttl (Optional[bool]): Whether this cache hit should refresh
                matched entries' TTL. If None, uses the cache-level
                refresh_ttl_on_hit setting.

        Returns:
            List[Dict[str, Any]]: A list of dicts containing the requested
                return fields for each similar cached response.

        Raises:
            ValueError: If neither a `prompt` nor a `vector` is specified.
            ValueError: if 'vector' has incorrect dimensions.
            TypeError: If `return_fields` is not a list when provided.
            TypeError: If `distance_threshold` is not a real number, or is a bool.
            ValueError: If `distance_threshold` is not between 0 and 2, or is NaN.

        .. code-block:: python

            response = await cache.acheck(
                prompt="What is the capital city of France?"
            )
        """
        aindex = await self._get_async_index()

        if not any([prompt, vector]):
            raise ValueError("Either prompt or vector must be specified.")
        if return_fields and not isinstance(return_fields, list):
            raise TypeError("Return fields must be a list of values.")

        # Use overrides or defaults. Note: 0 is a valid distance threshold
        # (exact match only), so only fall back on None.
        if distance_threshold is None:
            distance_threshold = self._distance_threshold
        else:
            distance_threshold = validate_distance_threshold(
                distance_threshold, max_distance=MAX_COSINE_DISTANCE
            )

        # Vectorize prompt if not provided
        if vector is None and prompt is not None:
            vector = await self._avectorize_prompt(prompt)

        # Validate the vector dimensions
        if vector is not None:
            self._check_vector_dims(vector)
        else:
            raise ValueError("Failed to generate a valid vector for the query.")

        # Search the cache!
        query = self._build_check_query(vector, num_results, filter_expression)
        with _telemetry.retrieval(
            self._index.name, num_results, distance_threshold
        ) as span:
            candidates = await aindex.query(query)
            redis_keys, cache_hits = self._process_cache_results(
                self._within_threshold(candidates, distance_threshold),
                return_fields,
            )
            _telemetry.record_lookup(span, candidates, prompt)

        if self._should_refresh_ttl(refresh_ttl):
            await self._aexpire_many(redis_keys)
        _telemetry.record_nearest_distance(self.name, candidates, cache_hits)

        return cache_hits

    def _build_check_query(
        self,
        vector: list[float],
        num_results: int,
        filter_expression: FilterExpression | None,
    ) -> VectorQuery:
        """Build the KNN lookup shared by :meth:`check` and :meth:`acheck`.

        :meth:`_within_threshold` then applies the distance threshold, so the
        nearest distance is known even on a miss.
        """
        return VectorQuery(
            vector=vector,
            vector_field_name=CACHE_VECTOR_FIELD_NAME,
            return_fields=self.return_fields,
            num_results=num_results,
            return_score=True,
            filter_expression=filter_expression,
            dtype=self._vectorizer.dtype,
        )

    def _should_refresh_ttl(self, refresh_ttl: bool | None) -> bool:
        """Resolve a per-call ``refresh_ttl`` against ``refresh_ttl_on_hit``."""
        return self.refresh_ttl_on_hit if refresh_ttl is None else refresh_ttl

    @staticmethod
    def _within_threshold(
        candidates: list[dict[str, Any]], distance_threshold: float
    ) -> list[dict[str, Any]]:
        """Keep the candidates whose distance is at most the threshold.

        Inclusive, as a range query's radius is, at the precision of the
        distance Redis returns (12 significant digits). A candidate with no distance
        (an id-only row from the Redis 8.8+ expiry race) is kept so that
        :meth:`_process_cache_results` skips it with its usual warning.
        """
        return [
            candidate
            for candidate in candidates
            if (distance := candidate.get(VectorQuery.DISTANCE_ID)) is None
            or float(distance) <= distance_threshold
        ]

    def _process_cache_results(
        self,
        cache_search_results: list[dict[str, Any]],
        return_fields: list[str] | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Process raw search results into cache hits."""
        redis_keys: list[str] = []
        cache_hits: list[dict[Any, str]] = []

        for cache_search_result in cache_search_results:
            # Pop the redis key from the result
            redis_key = cache_search_result.pop("id")

            # Create and process cache hit. A matched entry whose field payload
            # came back missing (the Redis 8.8+ background-search expiry race)
            # would arrive as an id-only dict and fail validation; skip it and
            # do not refresh its TTL rather than raise. The core parser already
            # drops these upstream, so this is defense-in-depth.
            # Only ValidationError is expected here: CacheHit has no
            # before-validator that does keyed access on the input (unlike
            # message history's ChatMessage.generate_id, whose guard must also
            # catch KeyError). If CacheHit ever gains such a validator, widen
            # this accordingly.
            try:
                cache_hit = CacheHit(**cache_search_result)
            except ValidationError:
                logger.warning(
                    "Skipping cache hit with missing field data (likely expired "
                    "during a background search on Redis 8.8+): key=%s",
                    redis_key,
                )
                continue

            redis_keys.append(redis_key)
            cache_hit_dict = cache_hit.to_dict()

            # Filter down to only selected return fields if needed
            if isinstance(return_fields, list) and return_fields:
                cache_hit_dict = {
                    k: v for k, v in cache_hit_dict.items() if k in return_fields
                }

            # Add the Redis key to the result
            cache_hit_dict[REDIS_KEY_FIELD_NAME] = redis_key
            cache_hits.append(cache_hit_dict)

        return redis_keys, cache_hits

    @_telemetry.operation("store")
    def store(
        self,
        prompt: str,
        response: str,
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
        filters: dict[str, Any] | None = None,
        ttl: int | None = None,
    ) -> str:
        """Stores the specified key-value pair in the cache along with metadata.

        Args:
            prompt (str): The user prompt to cache.
            response (str): The LLM response to cache.
            vector (Optional[List[float]], optional): The prompt vector to
                cache. Defaults to None, and the prompt vector is generated on
                demand.
            metadata (Optional[Dict[str, Any]], optional): The optional metadata to cache
                alongside the prompt and response. Defaults to None.
            filters (Optional[Dict[str, Any]]): The optional tag to assign to the cache entry.
                Defaults to None.
            ttl (Optional[int]): The optional TTL override to use on this individual cache
                entry. Defaults to the global TTL setting.

        Returns:
            str: The Redis key for the entries added to the semantic cache.

        Raises:
            ValueError: If neither prompt nor vector is specified.
            ValueError: if vector has incorrect dimensions.
            TypeError: If provided metadata is not a dictionary.

        .. code-block:: python

            key = cache.store(
                prompt="What is the capital city of France?",
                response="Paris",
                metadata={"city": "Paris", "country": "France"}
            )
        """
        # Vectorize prompt if necessary
        vector = vector or self._vectorize_prompt(prompt)
        self._check_vector_dims(vector)

        # Generate the entry ID
        entry_id = self._make_entry_id(prompt, filters)

        # Build cache entry for the cache
        cache_entry = CacheEntry(
            entry_id=entry_id,
            prompt=prompt,
            response=response,
            prompt_vector=vector,
            metadata=metadata,
            filters=filters,
        )

        # Load cache entry with TTL
        ttl = ttl or self._ttl
        keys = self._index.load(
            data=[cache_entry.to_dict(self._vectorizer.dtype)],
            ttl=ttl,
            id_field=ENTRY_ID_FIELD_NAME,
        )

        # Return the key where the entry was stored
        return keys[0]

    @_telemetry.operation("store")
    async def astore(
        self,
        prompt: str,
        response: str,
        vector: list[float] | None = None,
        metadata: dict[str, Any] | None = None,
        filters: dict[str, Any] | None = None,
        ttl: int | None = None,
    ) -> str:
        """Async stores the specified key-value pair in the cache along with metadata.

        Args:
            prompt (str): The user prompt to cache.
            response (str): The LLM response to cache.
            vector (Optional[List[float]], optional): The prompt vector to
                cache. Defaults to None, and the prompt vector is generated on
                demand.
            metadata (Optional[Dict[str, Any]], optional): The optional metadata to cache
                alongside the prompt and response. Defaults to None.
            filters (Optional[Dict[str, Any]]): The optional tag to assign to the cache entry.
                Defaults to None.
            ttl (Optional[int]): The optional TTL override to use on this individual cache
                entry. Defaults to the global TTL setting.

        Returns:
            str: The Redis key for the entries added to the semantic cache.

        Raises:
            ValueError: If neither prompt nor vector is specified.
            ValueError: if vector has incorrect dimensions.
            TypeError: If provided metadata is not a dictionary.

        .. code-block:: python

            key = await cache.astore(
                prompt="What is the capital city of France?",
                response="Paris",
                metadata={"city": "Paris", "country": "France"}
            )
        """
        aindex = await self._get_async_index()

        # Vectorize prompt if necessary
        vector = vector or await self._avectorize_prompt(prompt)
        self._check_vector_dims(vector)

        # Generate the entry ID
        entry_id = self._make_entry_id(prompt, filters)

        # Build cache entry for the cache
        cache_entry = CacheEntry(
            entry_id=entry_id,
            prompt=prompt,
            response=response,
            prompt_vector=vector,
            metadata=metadata,
            filters=filters,
        )

        # Load cache entry with TTL
        ttl = ttl or self._ttl
        keys = await aindex.load(
            data=[cache_entry.to_dict(self._vectorizer.dtype)],
            ttl=ttl,
            id_field=ENTRY_ID_FIELD_NAME,
        )

        # Return the key where the entry was stored
        return keys[0]

    @_telemetry.operation("update")
    def update(self, key: str, **kwargs) -> None:
        """Update specific fields within an existing cache entry. If no fields
        are passed, then only the document TTL is refreshed.

        Args:
            key (str): the key of the document to update using kwargs.

        Raises:
            ValueError if an incorrect mapping is provided as a kwarg.
            TypeError if metadata is provided and not of type dict.

        .. code-block:: python

            key = cache.store('this is a prompt', 'this is a response')
            cache.update(key, metadata={"hit_count": 1, "model_name": "Llama-2-7b"})
        """
        if kwargs:
            for k, v in kwargs.items():
                # Make sure the item is in the index schema
                if k not in set(self._index.schema.field_names + [METADATA_FIELD_NAME]):
                    raise ValueError(f"{k} is not a valid field within the cache entry")

                # Check for metadata and serialize
                if k == METADATA_FIELD_NAME:
                    if isinstance(v, dict):
                        kwargs[k] = serialize(v)
                    else:
                        raise TypeError(
                            "If specified, cached metadata must be a dictionary."
                        )

            # Add updated timestamp
            kwargs.update({UPDATED_AT_FIELD_NAME: current_timestamp()})

            # Update the hash in Redis - ensure client exists and handle type properly
            client = self._get_redis_client()
            client.hset(key, mapping=kwargs)  # type: ignore

        # Refresh TTL regardless of whether fields were updated
        self.expire(key)

    @_telemetry.operation("update")
    async def aupdate(self, key: str, **kwargs) -> None:
        """Async update specific fields within an existing cache entry. If no fields
        are passed, then only the document TTL is refreshed.

        Args:
            key (str): the key of the document to update using kwargs.

        Raises:
            ValueError if an incorrect mapping is provided as a kwarg.
            TypeError if metadata is provided and not of type dict.

        .. code-block:: python

            key = await cache.astore('this is a prompt', 'this is a response')
            await cache.aupdate(
                key,
                metadata={"hit_count": 1, "model_name": "Llama-2-7b"}
            )
        """
        if kwargs:
            for k, v in kwargs.items():
                # Make sure the item is in the index schema
                if k not in set(self._index.schema.field_names + [METADATA_FIELD_NAME]):
                    raise ValueError(f"{k} is not a valid field within the cache entry")

                # Check for metadata and serialize
                if k == METADATA_FIELD_NAME:
                    if isinstance(v, dict):
                        kwargs[k] = serialize(v)
                    else:
                        raise TypeError(
                            "If specified, cached metadata must be a dictionary."
                        )

            # Add updated timestamp
            kwargs.update({UPDATED_AT_FIELD_NAME: current_timestamp()})

            # Update the hash in Redis - ensure client exists and handle type properly
            client = await self._get_async_redis_client()
            # Convert dict values to proper types for Redis
            await client.hset(key, mapping=kwargs)  # type: ignore

        # Refresh TTL regardless of whether fields were updated
        await self.aexpire(key)

    def __enter__(self):
        """Context manager entry point."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit point."""
        self.disconnect()

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.adisconnect()

    def disconnect(self):
        """Disconnect from Redis and search index.

        Closes all Redis connections and index connections.
        """
        # Close the search index connections
        if hasattr(self, "_index") and self._index:
            self._index.disconnect()

        # Close the async search index connections
        if hasattr(self, "_aindex") and self._aindex:
            self._aindex.disconnect_sync()
            self._aindex = None

        # Close the base Redis connections
        super().disconnect()

    async def adisconnect(self):
        """Asynchronously disconnect from Redis and search index.

        Closes all Redis connections and index connections.
        """
        # Close the async search index connections
        if hasattr(self, "_aindex") and self._aindex:
            await self._aindex.disconnect()
            self._aindex = None

        # Close the base Redis connections
        await super().adisconnect()

    def _make_entry_id(self, prompt: str, filters: dict[str, Any] | None = None) -> str:
        """Generate a deterministic entry ID for the given prompt and optional filters.

        Args:
            prompt (str): The prompt text.
            filters (Optional[Dict[str, Any]]): Optional filter dictionary.

        Returns:
            str: A deterministic entry ID based on the prompt and filters.
        """
        return hashify(prompt, filters)
