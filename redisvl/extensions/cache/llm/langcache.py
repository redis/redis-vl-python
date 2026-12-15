"""LangCache API-based LLM cache implementation for RedisVL.

This module provides an LLM cache implementation that uses the LangCache
managed service via the langcache Python SDK.
"""

from typing import Any, Literal
from urllib.parse import quote, unquote

from redisvl.extensions.cache.llm import _telemetry
from redisvl.extensions.cache.llm.base import BaseLLMCache
from redisvl.extensions.cache.llm.schema import CacheHit
from redisvl.query.filter import FilterExpression
from redisvl.utils.log import get_logger
from redisvl.utils.utils import (
    MAX_COSINE_DISTANCE,
    denorm_cosine_distance,
    deprecated_class,
    norm_cosine_distance,
    validate_distance_threshold,
)

logger = get_logger(__name__)

_LANGCACHE_DEPRECATION = (
    "The Redis LangCache service is approaching end of life. For a managed "
    "replacement, use Redis Iris Playbooks (https://redis.io/agent-playbooks/) "
    "through the redis-iris SDK. To run the cache yourself, use SemanticCache "
    "with a Redis 8 database."
)


def _encode_attributes_for_langcache(attributes: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *attributes* with string values safely encoded.

    Only top-level string values are encoded; non-string values are left
    unchanged. If no values require encoding, the original dict is returned
    unchanged.
    """

    if not attributes:
        return attributes

    changed = False
    safe_attributes: dict[str, Any] = dict(attributes)
    for key, value in attributes.items():
        if isinstance(value, str):
            # Percent-encode all characters (no ``safe`` set) so punctuation and
            # other special characters cannot interfere with LangCache's
            # underlying query/tokenization rules.
            encoded = quote(value, safe="")
            if encoded != value:
                safe_attributes[key] = encoded
                changed = True

    return safe_attributes if changed else attributes


def _decode_attributes_from_langcache(attributes: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *attributes* with string values safely decoded.

    This is the inverse of :func:`_encode_attributes_for_langcache`. Only
    top-level string values are decoded; non-string values are left unchanged.
    If no values require decoding, the original dict is returned unchanged.
    """

    if not attributes:
        return attributes

    changed = False
    decoded_attributes: dict[str, Any] = dict(attributes)
    for key, value in attributes.items():
        if isinstance(value, str):
            decoded = unquote(value)
            if decoded != value:
                decoded_attributes[key] = decoded
                changed = True

    return decoded_attributes if changed else attributes


@deprecated_class(name="LangCacheSemanticCache", replacement=_LANGCACHE_DEPRECATION)
class LangCacheSemanticCache(BaseLLMCache):
    """LLM Cache implementation using the LangCache managed service.

    .. warning::
        ``LangCacheSemanticCache`` is deprecated. The Redis LangCache service
        is approaching end of life, and this class will be removed in a future
        release. For a managed replacement, use `Redis Iris Playbooks
        <https://redis.io/agent-playbooks/>`_ through the `redis-iris
        <https://pypi.org/project/redis-iris/>`_ SDK. To run the cache
        yourself, use :class:`SemanticCache` with a Redis 8 database.

    This cache uses the LangCache API service for semantic caching of LLM
    responses. It requires a LangCache account and API key.

    Example:
        .. code-block:: python

            from redisvl.extensions.cache.llm import LangCacheSemanticCache

            cache = LangCacheSemanticCache(
                name="my_cache",
                server_url="https://api.langcache.com",
                cache_id="your-cache-id",
                api_key="your-api-key",
                ttl=3600
            )

            # Store a response
            cache.store(
                prompt="What is the capital of France?",
                response="Paris"
            )

            # Check for cached responses
            results = cache.check(prompt="What is the capital of France?")
    """

    def __init__(
        self,
        name: str = "langcache",
        server_url: str = "https://aws-us-east-1.langcache.redis.io",
        cache_id: str = "",
        api_key: str = "",
        ttl: int | None = None,
        use_exact_search: bool = True,
        use_semantic_search: bool = True,
        distance_scale: Literal["normalized", "redis"] = "normalized",
        **kwargs,
    ):
        """Initialize a LangCache semantic cache.

        Args:
            name (str): The name of the cache. Defaults to "langcache".
            server_url (str): The LangCache server URL.
            cache_id (str): The LangCache cache ID.
            api_key (str): The LangCache API key.
            ttl (Optional[int]): Time-to-live for cache entries in seconds.
            use_exact_search (bool): Whether to use exact matching. Defaults to True.
            use_semantic_search (bool): Whether to use semantic search. Defaults to True.
            distance_scale (str): Threshold scale for distance_threshold:
                - "normalized": 0–1 semantic distance (lower is better)
                - "redis": Redis COSINE distance 0–2 (lower is better)

        Raises:
            ImportError: If the langcache package is not installed.
            ValueError: If cache_id or api_key is not provided.
        """
        if distance_scale not in {"normalized", "redis"}:
            raise ValueError("distance_scale must be 'normalized' or 'redis'")
        self._distance_scale = distance_scale

        if not cache_id:
            raise ValueError("cache_id is required for LangCacheSemanticCache")
        if not api_key:
            raise ValueError("api_key is required for LangCacheSemanticCache")

        super().__init__(name=name, ttl=ttl, **kwargs)

        self._server_url = server_url
        self._cache_id = cache_id
        self._api_key = api_key

        # Determine search strategies
        self._search_strategies = []
        if use_exact_search:
            self._search_strategies.append("exact")
        if use_semantic_search:
            self._search_strategies.append("semantic")

        if not self._search_strategies:
            raise ValueError(
                "At least one of use_exact_search or use_semantic_search must be True"
            )

        self._client = self._create_client()

    def _create_client(self):
        """
        Initialize the LangCache client.

        Returns:
            LangCache: The LangCache client.

        Raises:
            ImportError: If the langcache package is not installed.
        """
        try:
            from langcache import LangCache
        except ImportError as e:
            raise ImportError(
                "The langcache package is required to use LangCacheSemanticCache. "
                "Install it with: pip install langcache"
            ) from e

        return LangCache(
            server_url=self._server_url,
            cache_id=self._cache_id,
            api_key=self._api_key,
        )

    def _similarity_threshold(self, distance_threshold: float | None) -> float | None:
        """Convert a distance threshold to a similarity threshold based on scale.

        - If distance_scale == "redis": use norm_cosine_distance (0–2 -> 0–1)
        - Otherwise: use (1.0 - distance_threshold) for normalized 0–1 distances
        """
        if distance_threshold is None:
            return None
        if self._distance_scale == "redis":
            return norm_cosine_distance(
                validate_distance_threshold(
                    distance_threshold, max_distance=MAX_COSINE_DISTANCE
                )
            )
        return 1.0 - validate_distance_threshold(distance_threshold, max_distance=1)

    def _build_search_kwargs(
        self,
        prompt: str,
        similarity_threshold: float | None,
        attributes: dict[str, Any] | None,
    ) -> dict[str, Any]:
        from langcache.models import SearchStrategy

        # Build enum list lazily here instead of during __init__ to avoid
        # import errors at startup. By now, we know langcache is installed.
        search_strategies = [
            SearchStrategy.EXACT if "exact" in self._search_strategies else None,
            SearchStrategy.SEMANTIC if "semantic" in self._search_strategies else None,
        ]
        # Filter out Nones to avoid sending invalid enum values
        search_strategies = [s for s in search_strategies if s is not None]
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "search_strategies": search_strategies,
            "similarity_threshold": similarity_threshold,
        }
        if attributes:
            # Encode all string attribute values so they are accepted by the
            # LangCache service and remain filterable.
            kwargs["attributes"] = _encode_attributes_for_langcache(attributes)
        return kwargs

    def _hits_from_response(
        self, response: Any, num_results: int
    ) -> list[dict[str, Any]]:
        results = response.data if hasattr(response, "data") else []
        hits: list[dict[str, Any]] = []
        for result in results[:num_results]:
            if hasattr(result, "model_dump"):
                result_dict = result.model_dump()
            else:
                result_dict = dict(result)  # type: ignore[arg-type]
            hit = self._convert_to_cache_hit(result_dict)
            hits.append(hit.to_dict())
        return hits

    def _convert_to_cache_hit(self, result: dict[str, Any]) -> CacheHit:
        """Convert a LangCache result to a CacheHit object.

        Args:
            result (Dict[str, Any]): The result from LangCache.

        Returns:
            CacheHit: The converted cache hit.
        """
        # Extract attributes (metadata) from the result
        attributes = result.get("attributes", {}) or {}
        if attributes:
            # Decode attribute values that were encoded for LangCache so callers
            # see the original metadata values they stored.
            attributes = _decode_attributes_from_langcache(attributes)

        # LangCache returns similarity in [0,1] (higher is better)
        similarity = result.get("similarity", 0.0)
        # Convert to the configured distance scale (lower is better)
        if self._distance_scale == "redis":
            distance = denorm_cosine_distance(similarity)  # -> [0,2]
        else:
            distance = 1.0 - similarity  # normalized [0,1]

        return CacheHit(
            entry_id=result.get("id", ""),
            prompt=result.get("prompt", ""),
            response=result.get("response", ""),
            vector_distance=distance,
            inserted_at=result.get("created_at", 0.0),
            updated_at=result.get("updated_at", 0.0),
            metadata=attributes if attributes else None,
        )

    @_telemetry.operation("check", lookup=True)
    def check(
        self,
        prompt: str | None = None,
        vector: list[float] | None = None,
        num_results: int = 1,
        return_fields: list[str] | None = None,
        filter_expression: FilterExpression | None = None,
        distance_threshold: float | None = None,
        attributes: dict[str, Any] | None = None,
        *,
        refresh_ttl: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Check the cache for semantically similar prompts.

        Args:
            prompt (Optional[str]): The text prompt to search for.
            vector (Optional[List[float]]): Not supported by LangCache API.
            num_results (int): Number of results to return. Defaults to 1.
            return_fields (Optional[List[str]]): Not used (for compatibility).
            filter_expression (Optional[FilterExpression]): Not supported.
            distance_threshold (Optional[float]): Maximum distance threshold.
                Converted to similarity_threshold according to distance_scale:
                If "redis", uses norm_cosine_distance(distance_threshold) ([0,2] -> [0,1]).
                If "normalized", uses (1.0 - distance_threshold) ([0,1] -> [0,1]).
            attributes (Optional[Dict[str, Any]]): LangCache attributes to filter by.
                Note: Attributes must be pre-configured in your LangCache instance.
            refresh_ttl (Optional[bool]): Not supported by LangCache; ignored
                with a warning if set.

        Returns:
            List[Dict[str, Any]]: List of matching cache entries.

        Raises:
            ValueError: If prompt is not provided.
            TypeError: If `distance_threshold` is not a real number, or is a bool.
            ValueError: If `distance_threshold` is NaN or outside its scale's
                range: [0, 1] for "normalized", [0, 2] for "redis".
        """
        if not prompt:
            raise ValueError("prompt is required for LangCache search")

        if vector is not None:
            logger.warning("LangCache does not support vector search directly")

        if filter_expression is not None:
            logger.warning("LangCache does not support filter expressions")

        if refresh_ttl is not None:
            logger.warning("LangCache does not support refresh_ttl")

        # Convert distance threshold to similarity threshold according to configured scale
        similarity_threshold = None
        if distance_threshold is not None:
            similarity_threshold = self._similarity_threshold(distance_threshold)

        # Build kwargs
        search_kwargs = self._build_search_kwargs(
            prompt=prompt,
            similarity_threshold=similarity_threshold,
            attributes=attributes,
        )

        try:
            response = self._client.search(**search_kwargs)
        except Exception as e:
            try:
                from langcache.errors import BadRequestErrorResponseContent
            except Exception:
                raise
            if (
                isinstance(e, BadRequestErrorResponseContent)
                and "no attributes are configured" in str(e).lower()
                and attributes
            ):
                raise RuntimeError(
                    "LangCache reported attributes are not configured for this cache, "
                    "but attributes were provided to check(). Remove attributes or configure them on the cache."
                ) from e
            else:
                raise

        # Convert results to cache hits
        return self._hits_from_response(response, num_results)

    @_telemetry.operation("check", lookup=True)
    async def acheck(
        self,
        prompt: str | None = None,
        vector: list[float] | None = None,
        num_results: int = 1,
        return_fields: list[str] | None = None,
        filter_expression: FilterExpression | None = None,
        distance_threshold: float | None = None,
        attributes: dict[str, Any] | None = None,
        *,
        refresh_ttl: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Async check the cache for semantically similar prompts.

        Args:
            prompt (Optional[str]): The text prompt to search for.
            vector (Optional[List[float]]): Not supported by LangCache API.
            num_results (int): Number of results to return. Defaults to 1.
            return_fields (Optional[List[str]]): Not used (for compatibility).
            filter_expression (Optional[FilterExpression]): Not supported.
            distance_threshold (Optional[float]): Maximum distance threshold.
                Converted to similarity_threshold according to distance_scale:
                If "redis", uses norm_cosine_distance(distance_threshold) ([0,2] -> [0,1]).
                If "normalized", uses (1.0 - distance_threshold) ([0,1] -> [0,1]).
            attributes (Optional[Dict[str, Any]]): LangCache attributes to filter by.
                Note: Attributes must be pre-configured in your LangCache instance.
            refresh_ttl (Optional[bool]): Not supported by LangCache; ignored
                with a warning if set.

        Returns:
            List[Dict[str, Any]]: List of matching cache entries.

        Raises:
            ValueError: If prompt is not provided.
            TypeError: If `distance_threshold` is not a real number, or is a bool.
            ValueError: If `distance_threshold` is NaN or outside its scale's
                range: [0, 1] for "normalized", [0, 2] for "redis".
        """
        if not prompt:
            raise ValueError("prompt is required for LangCache search")

        if vector is not None:
            logger.warning("LangCache does not support vector search directly")

        if filter_expression is not None:
            logger.warning("LangCache does not support filter expressions")

        if refresh_ttl is not None:
            logger.warning("LangCache does not support refresh_ttl")

        # Convert distance threshold to similarity threshold according to configured scale
        similarity_threshold = None
        if distance_threshold is not None:
            similarity_threshold = self._similarity_threshold(distance_threshold)

        # Search using the LangCache client (async)
        # The client itself is the context manager
        search_kwargs = self._build_search_kwargs(
            prompt=prompt,
            similarity_threshold=similarity_threshold,
            attributes=attributes,
        )

        # Add attributes if provided (already handled by builder)

        try:
            response = await self._client.search_async(**search_kwargs)
        except Exception as e:
            try:
                from langcache.errors import BadRequestErrorResponseContent
            except Exception:
                raise
            if (
                isinstance(e, BadRequestErrorResponseContent)
                and "no attributes are configured" in str(e).lower()
                and attributes
            ):
                raise RuntimeError(
                    "LangCache reported attributes are not configured for this cache, "
                    "but attributes were provided to acheck(). Remove attributes or configure them on the cache."
                ) from e
            else:
                raise

        # Convert results to cache hits
        return self._hits_from_response(response, num_results)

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
        """Store a prompt-response pair in the cache.

        Args:
            prompt (str): The user prompt to cache.
            response (str): The LLM response to cache.
            vector (Optional[List[float]]): Not supported by LangCache API.
            metadata (Optional[Dict[str, Any]]): Optional metadata (stored as attributes).
            filters (Optional[Dict[str, Any]]): Not supported.
            ttl (Optional[int]): Optional TTL override in seconds.

        Returns:
            str: The entry ID for the cached entry.

        Raises:
            ValueError: If prompt or response is empty.
        """
        if not prompt:
            raise ValueError("prompt is required")
        if not response:
            raise ValueError("response is required")

        if vector is not None:
            logger.warning("LangCache does not support custom vectors")

        if filters is not None:
            logger.warning("LangCache does not support filters")

        try:
            ttl_millis = round(ttl * 1000) if ttl is not None else None
            if metadata:
                safe_metadata = _encode_attributes_for_langcache(metadata)
                result = self._client.set(
                    prompt=prompt,
                    response=response,
                    attributes=safe_metadata,
                    ttl_millis=ttl_millis,
                )
            else:
                result = self._client.set(
                    prompt=prompt,
                    response=response,
                    ttl_millis=ttl_millis,
                )
        except Exception as e:  # narrow for known SDK error when possible
            try:
                from langcache.errors import BadRequestErrorResponseContent
            except Exception:
                raise
            if (
                isinstance(e, BadRequestErrorResponseContent)
                and "no attributes are configured" in str(e).lower()
                and metadata
            ):
                raise RuntimeError(
                    "LangCache reported attributes are not configured for this cache, "
                    "but metadata was provided to store(). Remove metadata or configure attributes on the cache."
                ) from e
            else:
                raise

        # Return the entry ID
        # Result is a SetResponse Pydantic model with entry_id attribute
        return result.entry_id if hasattr(result, "entry_id") else ""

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
        """Async store a prompt-response pair in the cache.

        Args:
            prompt (str): The user prompt to cache.
            response (str): The LLM response to cache.
            vector (Optional[List[float]]): Not supported by LangCache API.
            metadata (Optional[Dict[str, Any]]): Optional metadata (stored as attributes).
            filters (Optional[Dict[str, Any]]): Not supported.
            ttl (Optional[int]): Optional TTL override in seconds.

        Returns:
            str: The entry ID for the cached entry.

        Raises:
            ValueError: If prompt or response is empty.
        """
        if not prompt:
            raise ValueError("prompt is required")
        if not response:
            raise ValueError("response is required")

        if vector is not None:
            logger.warning("LangCache does not support custom vectors")

        if filters is not None:
            logger.warning("LangCache does not support filters")

        try:
            ttl_millis = round(ttl * 1000) if ttl is not None else None
            if metadata:
                safe_metadata = _encode_attributes_for_langcache(metadata)
                result = await self._client.set_async(
                    prompt=prompt,
                    response=response,
                    attributes=safe_metadata,
                    ttl_millis=ttl_millis,
                )
            else:
                result = await self._client.set_async(
                    prompt=prompt,
                    response=response,
                    ttl_millis=ttl_millis,
                )
        except Exception as e:
            try:
                from langcache.errors import BadRequestErrorResponseContent
            except Exception:
                raise
            if (
                isinstance(e, BadRequestErrorResponseContent)
                and "no attributes are configured" in str(e).lower()
                and metadata
            ):
                raise RuntimeError(
                    "LangCache reported attributes are not configured for this cache, "
                    "but metadata was provided to astore(). Remove metadata or configure attributes on the cache."
                ) from e
            else:
                raise

        # Return the entry ID
        # Result is a SetResponse Pydantic model with entry_id attribute
        return result.entry_id if hasattr(result, "entry_id") else ""

    def update(self, key: str, **kwargs) -> None:
        """Update specific fields within an existing cache entry.

        Note: LangCache API does not support updating individual entries.
        This method will raise NotImplementedError.

        Args:
            key (str): The key of the document to update.
            **kwargs: Field-value pairs to update.

        Raises:
            NotImplementedError: LangCache does not support entry updates.
        """
        raise NotImplementedError(
            "LangCache API does not support updating individual entries. "
            "Delete and re-create the entry instead."
        )

    async def aupdate(self, key: str, **kwargs) -> None:
        """Async update specific fields within an existing cache entry.

        Note: LangCache API does not support updating individual entries.
        This method will raise NotImplementedError.

        Args:
            key (str): The key of the document to update.
            **kwargs: Field-value pairs to update.

        Raises:
            NotImplementedError: LangCache does not support entry updates.
        """
        raise NotImplementedError(
            "LangCache API does not support updating individual entries. "
            "Delete and re-create the entry instead."
        )

    def delete(self) -> None:
        """Delete the entire cache.

        This deletes all entries in the cache by calling the flush API.
        """
        self._client.flush()

    async def adelete(self) -> None:
        """Async delete the entire cache.

        This deletes all entries in the cache by calling the flush API.
        """
        await self._client.flush_async()

    def clear(self) -> None:
        """Clear the cache of all entries.

        This is an alias for delete() to match the BaseCache interface.
        """
        self.delete()

    async def aclear(self) -> None:
        """Async clear the cache of all entries.

        This is an alias for adelete() to match the BaseCache interface.
        """
        await self.adelete()

    @_telemetry.operation("drop")
    def delete_by_id(self, entry_id: str) -> None:
        """Delete a single cache entry by ID.

        Args:
            entry_id (str): The ID of the entry to delete.
        """
        self._client.delete_by_id(entry_id=entry_id)

    @_telemetry.operation("drop")
    async def adelete_by_id(self, entry_id: str) -> None:
        """Async delete a single cache entry by ID.

        Args:
            entry_id (str): The ID of the entry to delete.
        """
        await self._client.delete_by_id_async(entry_id=entry_id)

    @_telemetry.operation("drop")
    def delete_by_attributes(self, attributes: dict[str, Any]) -> dict[str, Any]:
        """Delete cache entries matching the given attributes.

        Args:
            attributes (Dict[str, Any]): Attributes to match for deletion.
                Cannot be empty.

        Returns:
            Dict[str, Any]: Result of the deletion operation.

        Raises:
            ValueError: If attributes is an empty dictionary.
        """
        if not attributes:
            raise ValueError(
                "Cannot delete by attributes with an empty attributes dictionary."
            )
        safe_attributes = _encode_attributes_for_langcache(attributes)
        result = self._client.delete_query(attributes=safe_attributes)
        # Convert DeleteQueryResponse to dict
        return result.model_dump() if hasattr(result, "model_dump") else {}

    @_telemetry.operation("drop")
    async def adelete_by_attributes(self, attributes: dict[str, Any]) -> dict[str, Any]:
        """Async delete cache entries matching the given attributes.

        Args:
            attributes (Dict[str, Any]): Attributes to match for deletion.
                Cannot be empty.

        Returns:
            Dict[str, Any]: Result of the deletion operation.

        Raises:
            ValueError: If attributes is an empty dictionary.
        """
        if not attributes:
            raise ValueError(
                "Cannot delete by attributes with an empty attributes dictionary."
            )
        safe_attributes = _encode_attributes_for_langcache(attributes)
        result = await self._client.delete_query_async(attributes=safe_attributes)
        # Convert DeleteQueryResponse to dict
        return result.model_dump() if hasattr(result, "model_dump") else {}
