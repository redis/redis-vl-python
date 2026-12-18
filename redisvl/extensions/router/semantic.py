import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn, Self
from warnings import warn

import redis.commands.search.reducers as reducers
import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, TypeAdapter
from redis.commands.search.aggregation import AggregateRequest, AggregateResult, Reducer
from redis.exceptions import NoPermissionError, ReadOnlyError, ResponseError

from redisvl.exceptions import PartialDeletionError
from redisvl.extensions._namespace import matches_existing_schema
from redisvl.extensions.constants import (
    CREATE_INDEX_OVERWRITE_CONFLICT,
    EXTERNAL_INDEX_DROP_CONFLICT,
    ROUTE_VECTOR_FIELD_NAME,
    implicit_vectorizer_deprecation,
)
from redisvl.extensions.router.schema import (
    DistanceAggregationMethod,
    DistanceThreshold,
    Route,
    RouteMatch,
    RoutingConfig,
    SemanticRouterIndexSchema,
)
from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import FilterQuery, VectorRangeQuery
from redisvl.query.filter import Tag
from redisvl.redis.connection import RedisConnectionFactory, _split_from_existing_kwargs
from redisvl.redis.utils import convert_bytes, hashify, make_dict
from redisvl.types import SyncRedisClient
from redisvl.utils.log import get_logger
from redisvl.utils.utils import (
    deprecated_argument,
    match_pattern,
    model_to_dict,
    scan_by_pattern,
)
from redisvl.utils.vectorize.base import BaseVectorizer
from redisvl.utils.vectorize.text.huggingface import HFTextVectorizer

logger = get_logger(__name__)

# A reference key ends in hashify(reference): a SHA-256 hex digest.
_REFERENCE_HASH = re.compile(r"[0-9a-f]{64}")
_REFERENCE_FIELDS = ["reference_id", "route_name", "reference"]

# Used only when the caller passes no vectorizer, which is deprecated. It stays
# at the model existing data was written with until the fallback is removed.
DEFAULT_VECTORIZER_MODEL = "sentence-transformers/all-mpnet-base-v2"

_DISTANCE_THRESHOLD_ADAPTER = TypeAdapter(DistanceThreshold)


class SemanticRouter(BaseModel):
    """Semantic Router for managing and querying route vectors."""

    name: str
    """The name of the semantic router."""
    routes: list[Route]
    """List of Route objects."""
    vectorizer: BaseVectorizer = Field(default_factory=HFTextVectorizer)
    """The vectorizer used to embed route references."""
    routing_config: RoutingConfig = Field(default_factory=RoutingConfig)
    """Configuration for routing behavior."""

    _index: SearchIndex = PrivateAttr()
    _aindex: AsyncSearchIndex | None = PrivateAttr(default=None)
    # A private attribute, never a field: it describes this instance's
    # relationship to the index, and must not reach the stored route config.
    _create_index: bool = PrivateAttr(default=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @deprecated_argument("dtype", "vectorizer")
    def __init__(
        self,
        name: str,
        routes: list[Route],
        vectorizer: BaseVectorizer | None = None,
        routing_config: RoutingConfig | None = None,
        redis_client: SyncRedisClient | None = None,
        redis_url: str = "redis://localhost:6379",
        overwrite: bool = False,
        connection_kwargs: dict[str, Any] | None = None,
        create_index: bool = True,
        **kwargs,
    ):
        """Initialize the SemanticRouter.

        Args:
            name (str): The name of the semantic router.
            routes (List[Route]): List of Route objects.
            vectorizer (BaseVectorizer, optional): The vectorizer used to embed route references.
                Pass one explicitly. Omitting it is deprecated: it falls back to
                ``HFTextVectorizer(model="sentence-transformers/all-mpnet-base-v2")``
                with a ``DeprecationWarning``, and a future major release will make it
                required. Data already stored under the fallback only matches queries
                embedded with that same model.
            routing_config (RoutingConfig, optional): Configuration for routing behavior. Defaults to the default RoutingConfig.
            redis_client (Optional[SyncRedisClient], optional): Redis client for connection. Defaults to None.
            redis_url (str, optional): The redis url. Defaults to redis://localhost:6379.
            overwrite (bool, optional): Whether to overwrite existing index. Defaults to False.
            connection_kwargs (Dict[str, Any]): The connection arguments
                for the redis client. Defaults to empty {}.
            create_index (bool, optional): Whether RedisVL creates and validates
                the index. When False the constructor issues no index command at
                all and writes nothing: the index must already exist with a
                COSINE vector field, since route thresholds are COSINE distances,
                already hold the reference vectors for ``routes``, and already have its
                stored config, since none of that is written or verified.
                ``routes`` must match what is indexed, because each route's
                distance threshold is applied from this local list -- and
                :meth:`add_route` rewrites the stored config from that same list,
                so attaching with a partial set and then adding a route
                truncates the config every other client reads. The same holds
                for :meth:`remove_route`. :meth:`update_route_thresholds` and
                :meth:`update_routing_config` change only their own fields of
                the stored config. See
                :class:`~redisvl.extensions.cache.llm.SemanticCache` for a worked
                example of the flag, and :doc:`/user_guide/installation` for the
                ACL details. Defaults to True.

        Raises:
            ValueError: If both create_index is False and overwrite is True.
        """
        if not create_index and overwrite:
            raise ValueError(CREATE_INDEX_OVERWRITE_CONFLICT)

        dtype = kwargs.pop("dtype", None)
        index_kwargs = kwargs.pop("_index_kwargs", None)

        # Validate a provided vectorizer or set the default
        if vectorizer:
            if not isinstance(vectorizer, BaseVectorizer):
                raise TypeError("Must provide a valid redisvl.vectorizer class.")
            if dtype and vectorizer.dtype != dtype:
                raise ValueError(
                    f"Provided dtype {dtype} does not match vectorizer dtype {vectorizer.dtype}"
                )
        else:
            warn(
                implicit_vectorizer_deprecation(
                    "SemanticRouter", DEFAULT_VECTORIZER_MODEL, dtype, kwargs
                ),
                DeprecationWarning,
                stacklevel=3,
            )
            vectorizer_kwargs = kwargs

            if dtype:
                vectorizer_kwargs.update(**{"dtype": dtype})

            vectorizer = HFTextVectorizer(
                model=DEFAULT_VECTORIZER_MODEL,
                **vectorizer_kwargs,
            )

        if routing_config is None:
            routing_config = RoutingConfig()

        super().__init__(
            name=name,
            routes=routes,
            vectorizer=vectorizer,
            routing_config=routing_config,
            redis_url=redis_url,
            redis_client=redis_client,
        )

        self._create_index = create_index
        self._initialize_index(
            redis_client,
            redis_url,
            overwrite,
            connection_kwargs=connection_kwargs or None,
            index_kwargs=index_kwargs,
        )

        if create_index:
            # The stored config is the source of truth for from_existing(). With
            # create_index=False the router does not own this index, so it is not
            # ours to rewrite from a local route list we have not verified.
            self._index._redis_client.json().set(
                f"{self.name}:route_config", f".", self.to_dict()
            )

    @classmethod
    def from_existing(
        cls,
        name: str,
        redis_client: SyncRedisClient | None = None,
        redis_url: str = "redis://localhost:6379",
        **kwargs,
    ) -> Self:
        """Return SemanticRouter instance from existing index.

        Reads the stored route config with ``JSON.GET``, so unlike
        :meth:`SearchIndex.from_existing` this needs no ``FT.INFO``. Pass
        ``create_index=False`` to keep it that way through construction, which
        makes this the way to attach to a router with a credential that cannot
        run index-metadata commands.
        """
        # Pulled out before the split below, which retains only SearchIndex init
        # kwargs and would otherwise hand this to the Redis client constructor.
        create_index = kwargs.pop("create_index", True)
        overwrite = kwargs.pop("overwrite", False)
        if not create_index and overwrite:
            raise ValueError(CREATE_INDEX_OVERWRITE_CONFLICT)
        init_kwargs, connection_kwargs = _split_from_existing_kwargs(dict(kwargs))
        lib_name = init_kwargs.get("lib_name")
        index_kwargs: dict[str, Any] = {}
        created_redis_client = False

        if redis_client:
            # Just validate client type and set lib name
            RedisConnectionFactory.validate_sync_redis(redis_client, lib_name)
            index_kwargs["_client_validated"] = True
        else:
            factory_kwargs = {**connection_kwargs}
            if lib_name is not None:
                factory_kwargs["lib_name"] = lib_name
            redis_client = RedisConnectionFactory.get_redis_connection(
                redis_url=redis_url,
                **factory_kwargs,
            )
            index_kwargs["_client_validated"] = True
            # index_kwargs wins the merge below, so only claim ownership when
            # the caller has not already answered -- and an explicit None is
            # not an answer. Matches SearchIndex.from_existing.
            if init_kwargs.get("owns_client") is None:
                index_kwargs["owns_client"] = True
            if lib_name is not None:
                index_kwargs["lib_name"] = lib_name
            created_redis_client = True

        try:
            router_dict = redis_client.json().get(f"{name}:route_config")
        except Exception:
            if created_redis_client and redis_client is not None:
                redis_client.close()
            raise
        if not isinstance(router_dict, dict):
            if created_redis_client and redis_client is not None:
                redis_client.close()
            raise ValueError(
                f"No valid router config found for {name}. Received: {router_dict!r}"
            )
        resolved_redis_url = redis_url if created_redis_client else None
        try:
            return cls.from_dict(
                router_dict,
                redis_url=resolved_redis_url,
                redis_client=redis_client,
                connection_kwargs=connection_kwargs or None,
                create_index=create_index,
                overwrite=overwrite,
                _index_kwargs={**init_kwargs, **index_kwargs} or None,
            )
        except Exception:
            if created_redis_client and redis_client is not None:
                redis_client.close()
            raise

    @deprecated_argument("dtype")
    def _initialize_index(
        self,
        redis_client: SyncRedisClient | None = None,
        redis_url: str = "redis://localhost:6379",
        overwrite: bool = False,
        dtype: str = "float32",
        connection_kwargs: dict[str, Any] | None = None,
        index_kwargs: dict[str, Any] | None = None,
    ):
        """Initialize the search index and handle Redis connection."""

        schema = SemanticRouterIndexSchema.from_params(
            self.name, self.vectorizer.dims, self.vectorizer.dtype  # type: ignore
        )

        self._index = SearchIndex(
            schema=schema,
            redis_client=redis_client,
            redis_url=redis_url,
            connection_kwargs=connection_kwargs,
            **(index_kwargs or {}),
        )

        if not self._create_index:
            # The caller asserts the index exists, is seeded, and is not ours to
            # rewrite -- so no existence check, no schema comparison, no
            # FT.CREATE, and no route references written. The local `routes` have
            # to match what is actually indexed, because the per-route FILTER in
            # _distance_threshold_filter is built from them.
            logger.debug(
                f"create_index=False: assuming router index {self.name!r} exists "
                f"and is already seeded with {len(self.routes)} routes. Its schema "
                "is not verified."
            )
            return

        # Check for existing router index
        existed = self._index.exists()
        if not overwrite and existed:
            existing_index = SearchIndex.from_existing(
                self.name, redis_client=self._index._redis_client
            )
            if not matches_existing_schema(existing_index.schema, self._index.schema):
                raise ValueError(
                    f"Existing index {self.name} schema does not match the user provided schema for the semantic router. "
                    "If you wish to overwrite the index schema, set overwrite=True during initialization."
                )
        self._index.create(overwrite=overwrite, drop=False)

        if not existed or overwrite:
            # write the routes to Redis
            self._add_routes(self.routes)

    def __repr__(self) -> str:
        return f"SemanticRouter(name={self.name!r}, routes={len(self.routes)})"

    @property
    def route_names(self) -> list[str]:
        """Get the list of route names.

        Returns:
            List[str]: List of route names.
        """
        return [route.name for route in self.routes]

    @property
    def route_thresholds(self) -> dict[str, float]:
        """Get the distance thresholds for each route.

        Returns:
            Dict[str, float]: Dictionary of route names and their distance thresholds.
        """
        return {route.name: route.distance_threshold for route in self.routes}

    def update_routing_config(
        self, routing_config: RoutingConfig | dict[str, Any]
    ) -> None:
        """Update the routing configuration and save it to Redis.

        The configuration is validated again, so an instance changed after
        construction cannot store invalid values. Only the routing
        configuration in the stored config is replaced: routes and settings
        that other clients saved are kept. The stored config is written
        before the change is applied. If Redis refuses the write because the
        credential lacks permission (``NoPermissionError``) or the connection
        is to a read-only replica (``ReadOnlyError``), a warning is logged and
        the change applies to this router object only. Any other Redis error
        is raised and this router is left unchanged.

        Args:
            routing_config (RoutingConfig | dict): The new routing
                configuration, as a :class:`RoutingConfig` or a dict of its
                fields. A dict replaces the whole configuration, so fields it
                leaves out take their defaults, as in ``RoutingConfig(**d)``.

        Raises:
            ValueError: If a dict has a key that is not a field of
                :class:`RoutingConfig`.
            pydantic.ValidationError: If the configuration is invalid.
            redis.exceptions.RedisError: If saving the config fails for any
                other reason.
        """
        if isinstance(routing_config, RoutingConfig):
            routing_config = routing_config.model_dump()
        else:
            unknown_fields = set(routing_config) - set(RoutingConfig.model_fields)
            if unknown_fields:
                raise ValueError(
                    f"Unknown routing config fields: {sorted(unknown_fields)}"
                )
        validated = RoutingConfig.model_validate(routing_config)

        def patch(config: dict[str, Any]) -> None:
            config["routing_config"] = model_to_dict(validated)

        self._save_config_change(patch)
        self.routing_config = validated

    def update_route_thresholds(self, route_thresholds: dict[str, float]):
        """Update the distance thresholds for each route.

        Thresholds follow the same rule as :class:`Route`: a real number in
        (0, 2]. Every value is checked before any is applied, so an invalid
        one leaves all thresholds unchanged. Names that match no route are
        logged and skipped, in Redis as well as in this router, even if
        another client has saved a route by that name; reload the router with
        :meth:`from_existing` to update such a route.

        Only the named thresholds in the stored config are replaced: routes
        and settings that other clients saved are kept. The stored config is
        written before the thresholds are applied. If Redis refuses the write
        because the credential lacks permission (``NoPermissionError``) or the
        connection is to a read-only replica (``ReadOnlyError``), a warning is
        logged and the thresholds apply to this router object only. Any other
        Redis error is raised and this router is left unchanged. A call that
        names no existing route writes nothing.

        Args:
            route_thresholds (Dict[str, float]): Dictionary of route names and their distance thresholds.

        Raises:
            pydantic.ValidationError: If any threshold is not a real number in (0, 2].
            redis.exceptions.RedisError: If saving the config fails for any
                reason other than those above.
        """
        thresholds = {
            name: _DISTANCE_THRESHOLD_ADAPTER.validate_python(threshold)
            for name, threshold in route_thresholds.items()
        }
        unknown = set(thresholds) - set(self.route_names)
        if unknown:
            logger.warning(
                f"Routes {sorted(unknown)} are not found in the SemanticRouter"
            )
            thresholds = {n: t for n, t in thresholds.items() if n not in unknown}
        if not thresholds:
            return

        def patch(config: dict[str, Any]) -> None:
            unsaved = set(thresholds)
            for route_data in config["routes"]:
                if route_data["name"] in thresholds:
                    route_data["distance_threshold"] = thresholds[route_data["name"]]
                    unsaved.discard(route_data["name"])
            if unsaved:
                logger.warning(
                    f"Routes {sorted(unsaved)} are not in the stored config of "
                    f"{self.name}; their thresholds apply only to this router."
                )

        self._save_config_change(patch)
        for route in self.routes:
            if route.name in thresholds:
                route.distance_threshold = thresholds[route.name]

    @staticmethod
    def _route_ref_key(index: SearchIndex, route_name: str, reference_hash: str) -> str:
        """Generate the route reference key using the index's key_separator."""
        sep = index.key_separator
        # Normalize prefix to avoid double separators
        prefix = index.prefix.rstrip(sep) if sep and index.prefix else index.prefix
        if prefix:
            return f"{prefix}{sep}{route_name}{sep}{reference_hash}"
        else:
            return f"{route_name}{sep}{reference_hash}"

    @staticmethod
    def _route_pattern(index: SearchIndex, route_name: str) -> str:
        """Generate a search pattern for route references."""
        sep = index.key_separator
        # Normalize prefix to avoid double separators
        prefix = index.prefix.rstrip(sep) if sep and index.prefix else index.prefix
        if prefix:
            return match_pattern(prefix, sep, route_name, sep)
        else:
            return match_pattern(route_name, sep)

    def _route_reference_keys(self, route_name: str) -> list[str]:
        """Return the keys of exactly the references stored for ``route_name``.

        The scan pattern for ``billing`` also matches the references of a route
        named ``billing:refunds``, and the keys of a router whose name nests
        under this one (its ``route_config`` among them), so a key is kept only
        when the rest of it is a reference hash.
        """
        base = self._route_ref_key(self._index, route_name, "")
        pattern = self._route_pattern(self._index, route_name)
        return [
            key
            for key in scan_by_pattern(self._index._redis_client, pattern)  # type: ignore[arg-type]
            if _REFERENCE_HASH.fullmatch(key[len(base) :])
        ]

    def _add_routes(self, routes: list[Route]):
        """Add routes to the router and index.

        Args:
            routes (List[Route]): List of routes to be added.
        """
        route_references: list[dict[str, Any]] = []
        keys: list[str] = []

        for route in routes:
            # embed route references as a single batch
            reference_vectors = self.vectorizer.embed_many(
                [reference for reference in route.references], as_buffer=True
            )
            # set route references
            for i, reference in enumerate(route.references):
                reference_hash = hashify(reference)
                route_references.append(
                    {
                        "reference_id": reference_hash,
                        "route_name": route.name,
                        "reference": reference,
                        "vector": reference_vectors[i],
                    }
                )
                keys.append(
                    self._route_ref_key(self._index, route.name, reference_hash)
                )

            # set route if does not yet exist client side
            if not self.get(route.name):
                self.routes.append(route)

        self._index.load(route_references, keys=keys)

    def get(self, route_name: str) -> Route | None:
        """Get a route by its name.

        Args:
            route_name (str): Name of the route.

        Returns:
            Optional[Route]: The selected Route object or None if not found.
        """
        return next((route for route in self.routes if route.name == route_name), None)

    def _process_route(self, result: dict[str, Any]) -> RouteMatch | None:
        """Process resulting route objects and metadata.

        Returns None for a row missing ``route_name``/``distance`` — e.g. a doc
        that expired mid-search on Redis 8.8+ (the background-search expiry
        race) — so the caller can drop it rather than raise a KeyError. Note
        this is a stricter rule than the core ``process_aggregate_results``,
        which only drops entirely-empty rows; the router applies it because it
        knows its exact aggregate schema. The caller aggregates the warning.
        """
        route_dict = make_dict(convert_bytes(result))
        if "route_name" not in route_dict or "distance" not in route_dict:
            return None
        return RouteMatch(
            name=route_dict["route_name"], distance=float(route_dict["distance"])
        )

    def _distance_threshold_filter(self) -> str:
        """Apply distance threshold on a route by route basis."""
        filter = ""
        for i, route in enumerate(self.routes):
            # The name sits in a single-quoted string literal, so a quote in it
            # has to be escaped. Backslashes are not escaped: the parser reads a
            # run of them as one, and a trailing one escapes the closing quote.
            route_name = route.name.replace("'", "\\'")
            filter_str = f"(@route_name == '{route_name}' && @distance <= {route.distance_threshold})"
            if i > 0:
                filter += " || "
            filter += filter_str

        return filter

    def _build_aggregate_request(
        self,
        vector_range_query: VectorRangeQuery,
        aggregation_method: DistanceAggregationMethod,
        max_k: int,
    ) -> AggregateRequest:
        """Build the Redis aggregation request."""
        aggregation_func: type[Reducer]

        if aggregation_method == DistanceAggregationMethod.min:
            aggregation_func = reducers.min
        elif aggregation_method == DistanceAggregationMethod.sum:
            aggregation_func = reducers.sum
        else:
            aggregation_func = reducers.avg

        aggregate_query = str(vector_range_query).split(" RETURN")[0]
        # FT.AGGREGATE runs its steps in the order given, and redis-py emits them
        # in call order. FILTER must precede SORTBY ... MAX, or the max_k closest
        # routes are kept before their thresholds are checked.
        return (
            AggregateRequest(aggregate_query)
            .group_by(
                "@route_name",  # type: ignore
                aggregation_func("vector_distance").alias("distance"),
            )
            .filter(self._distance_threshold_filter())
            .sort_by("@distance", max=max_k)  # type: ignore
            .dialect(2)
        )

    def _get_route_matches(
        self,
        vector: list[float],
        aggregation_method: DistanceAggregationMethod,
        max_k: int = 1,
    ) -> list[RouteMatch]:
        """Get route response from vector db"""
        aggregate_request, params = self._route_matches_request(
            vector, aggregation_method, max_k
        )
        try:
            aggregation_result: AggregateResult = self._index.aggregate(
                aggregate_request, params
            )
        except ResponseError as e:
            self._raise_aggregate_error(e)
        return self._route_matches_from_result(aggregation_result)

    def _route_matches_request(
        self,
        vector: list[float],
        aggregation_method: DistanceAggregationMethod,
        max_k: int,
    ) -> tuple[AggregateRequest, dict[str, Any]]:
        """Build the aggregate request and query params for a routing lookup."""

        if not self.routes:
            # Otherwise max() below raises "max() arg is an empty sequence",
            # which says nothing about the actual problem.
            raise ValueError(
                f"Router {self.name!r} has no routes, so there is nothing to match "
                "against. Add routes with add_route(), or construct the router "
                "with a non-empty routes list."
            )

        # what's interesting about this is that we only provide one distance_threshold for a range query not multiple
        # therefore you might take the max_threshold and further refine from there.
        distance_threshold = max(route.distance_threshold for route in self.routes)

        vector_range_query = VectorRangeQuery(
            vector=vector,
            vector_field_name=ROUTE_VECTOR_FIELD_NAME,
            distance_threshold=float(distance_threshold),
            return_fields=["route_name"],
            dtype=self.vectorizer.dtype,
        )

        aggregate_request = self._build_aggregate_request(
            vector_range_query, aggregation_method, max_k=max_k
        )
        return aggregate_request, vector_range_query.params

    @staticmethod
    def _raise_aggregate_error(e: ResponseError) -> NoReturn:
        if "VSS is not yet supported on FT.AGGREGATE" in str(e):
            raise RuntimeError(
                "Semantic routing is only available on Redis version 7.x.x or greater"
            )
        raise e

    def _route_matches_from_result(
        self, aggregation_result: AggregateResult
    ) -> list[RouteMatch]:
        # process aggregation results into route matches, dropping any row whose
        # field payload came back missing (the Redis 8.8+ expiry race)
        processed = [
            self._process_route(route_match) for route_match in aggregation_result.rows
        ]
        matches = [match for match in processed if match is not None]
        if len(matches) != len(processed):
            logger.warning(
                "Dropped %d route match(es) with missing field data (likely "
                "expired during a background search on Redis 8.8+).",
                len(processed) - len(matches),
            )
        return matches

    async def _aget_route_matches(
        self,
        vector: list[float],
        aggregation_method: DistanceAggregationMethod,
        max_k: int = 1,
    ) -> list[RouteMatch]:
        """Get route response from vector db without blocking the event loop."""
        aggregate_request, params = self._route_matches_request(
            vector, aggregation_method, max_k
        )
        aindex = self._get_async_index()
        try:
            aggregation_result: AggregateResult = await aindex.aggregate(
                aggregate_request, params
            )
        except ResponseError as e:
            self._raise_aggregate_error(e)
        return self._route_matches_from_result(aggregation_result)

    def _get_async_index(self) -> AsyncSearchIndex:
        """Lazily construct the async search index over the same Redis index."""
        if self._aindex is None:
            self._aindex = self._index._to_async()
        return self._aindex

    @property
    def aindex(self) -> AsyncSearchIndex | None:
        """The AsyncSearchIndex used by the async routing methods, once created.

        Returns:
            AsyncSearchIndex: The async search index, or None before the first
            async call.
        """
        return self._aindex

    async def adisconnect(self) -> None:
        """Close the async Redis connection opened by the async routing methods."""
        if self._aindex is not None:
            await self._aindex.disconnect()
            self._aindex = None

    @staticmethod
    def _top_route_match(
        route_matches: list[RouteMatch], router_name: str
    ) -> RouteMatch:
        if not route_matches:
            return RouteMatch()

        # process route matches
        top_route_match = route_matches[0]

        if top_route_match.name is not None:
            return top_route_match
        else:
            raise ValueError(
                f"{top_route_match.name} not a supported route for the {router_name} semantic router."
            )

    @staticmethod
    def _top_route_matches(
        route_matches: list[RouteMatch], router_name: str
    ) -> list[RouteMatch]:
        top_route_matches: list[RouteMatch] = []
        for route_match in route_matches:
            if route_match.name is not None:
                top_route_matches.append(route_match)
            else:
                raise ValueError(
                    f"{route_match.name} not a supported route for the {router_name} semantic router."
                )
        return top_route_matches

    def _classify_route(
        self,
        vector: list[float],
        aggregation_method: DistanceAggregationMethod,
    ) -> RouteMatch:
        """Classify to a single route using a vector."""

        # take max route as distance threshold
        route_matches = self._get_route_matches(vector, aggregation_method)
        return self._top_route_match(route_matches, self.name)

    def _classify_multi_route(
        self,
        vector: list[float],
        max_k: int,
        aggregation_method: DistanceAggregationMethod,
    ) -> list[RouteMatch]:
        """Classify to multiple routes, up to max_k (int), using a vector."""

        route_matches = self._get_route_matches(vector, aggregation_method, max_k=max_k)
        return self._top_route_matches(route_matches, self.name)

    @deprecated_argument("distance_threshold")
    def __call__(
        self,
        statement: str | None = None,
        vector: list[float] | None = None,
        aggregation_method: DistanceAggregationMethod | None = None,
        distance_threshold: float | None = None,
    ) -> RouteMatch:
        """Query the semantic router with a given statement or vector.

        Args:
            statement (Optional[str]): The input statement to be queried.
            vector (Optional[List[float]]): The input vector to be queried.
            distance_threshold (Optional[float]): The threshold for semantic distance.
            aggregation_method (Optional[DistanceAggregationMethod]): The aggregation method used for vector distances.

        Returns:
            RouteMatch: The matching route.
        """
        if not vector:
            if not statement:
                raise ValueError("Must provide a vector or statement to the router")
            vector = self.vectorizer.embed(statement)  # type: ignore

        aggregation_method = (
            aggregation_method or self.routing_config.aggregation_method
        )

        # perform route classification
        top_route_match = self._classify_route(vector, aggregation_method)  # type: ignore
        return top_route_match

    @deprecated_argument("distance_threshold")
    def route_many(
        self,
        statement: str | None = None,
        vector: list[float] | None = None,
        max_k: int | None = None,
        distance_threshold: float | None = None,
        aggregation_method: DistanceAggregationMethod | None = None,
    ) -> list[RouteMatch]:
        """Query the semantic router with a given statement or vector for multiple matches.

        Args:
            statement (Optional[str]): The input statement to be queried.
            vector (Optional[List[float]]): The input vector to be queried.
            max_k (Optional[int]): The maximum number of top matches to return.
            distance_threshold (Optional[float]): The threshold for semantic distance.
            aggregation_method (Optional[DistanceAggregationMethod]): The aggregation method used for vector distances.

        Returns:
            List[RouteMatch]: The matching routes and their details.
        """
        if not vector:
            if not statement:
                raise ValueError("Must provide a vector or statement to the router")
            vector = self.vectorizer.embed(statement)  # type: ignore

        max_k = max_k or self.routing_config.max_k
        aggregation_method = (
            aggregation_method or self.routing_config.aggregation_method
        )

        # classify routes
        top_route_matches = self._classify_multi_route(
            vector, max_k, aggregation_method  # type: ignore
        )

        return top_route_matches

    async def aroute(
        self,
        statement: str | None = None,
        vector: list[float] | None = None,
        *,
        aggregation_method: DistanceAggregationMethod | None = None,
    ) -> RouteMatch:
        """Async version of calling the router: match a statement or vector to
        its best route without blocking the event loop.

        Embedding uses the vectorizer's ``aembed`` and the lookup runs on an
        :class:`~redisvl.index.AsyncSearchIndex` over the same Redis index, so
        it returns the same match as ``router(statement)``.

        Pass ``redis_url`` rather than a client to the router if you need
        async routing over Sentinel or Redis Cluster: those clients cannot be
        converted to their async form. With a vectorizer that
        has no native ``aembed``, such as the default ``HFTextVectorizer``,
        embedding still blocks the loop; only the Redis call is non-blocking.
        The async client is bound to the event loop that made the first call,
        so call :meth:`adisconnect` before switching loops.

        Args:
            statement (Optional[str]): The input statement to be queried.
            vector (Optional[List[float]]): The input vector to be queried.
            aggregation_method (Optional[DistanceAggregationMethod]): The aggregation method used for vector distances.

        Returns:
            RouteMatch: The matching route.

        .. code-block:: python

            match = await router.aroute("hi there")
        """
        if not vector:
            if not statement:
                raise ValueError("Must provide a vector or statement to the router")
            vector = await self.vectorizer.aembed(statement)  # type: ignore

        aggregation_method = (
            aggregation_method or self.routing_config.aggregation_method
        )

        route_matches = await self._aget_route_matches(
            vector, aggregation_method  # type: ignore
        )
        return self._top_route_match(route_matches, self.name)

    async def aroute_many(
        self,
        statement: str | None = None,
        vector: list[float] | None = None,
        *,
        max_k: int | None = None,
        aggregation_method: DistanceAggregationMethod | None = None,
    ) -> list[RouteMatch]:
        """Async version of :meth:`route_many`: return up to ``max_k`` matching
        routes without blocking the event loop. See :meth:`aroute` for the
        connection and vectorizer caveats.

        Args:
            statement (Optional[str]): The input statement to be queried.
            vector (Optional[List[float]]): The input vector to be queried.
            max_k (Optional[int]): The maximum number of top matches to return.
            aggregation_method (Optional[DistanceAggregationMethod]): The aggregation method used for vector distances.

        Returns:
            List[RouteMatch]: The matching routes and their details.

        .. code-block:: python

            matches = await router.aroute_many("hi there", max_k=2)
        """
        if not vector:
            if not statement:
                raise ValueError("Must provide a vector or statement to the router")
            vector = await self.vectorizer.aembed(statement)  # type: ignore

        max_k = max_k or self.routing_config.max_k
        aggregation_method = (
            aggregation_method or self.routing_config.aggregation_method
        )

        route_matches = await self._aget_route_matches(
            vector, aggregation_method, max_k=max_k  # type: ignore
        )
        return self._top_route_matches(route_matches, self.name)

    def add_route(self, route: Route) -> str:
        """Add a new route to the SemanticRouter.

        Note that this replaces the router's stored config with this instance's
        route list, so a router constructed with a subset of the indexed routes
        will drop the rest from the config that :meth:`from_existing` reads.

        Embeds the route's references, writes them to the Redis index,
        appends the route to ``self.routes``, and persists the updated router
        config so the route survives :meth:`SemanticRouter.from_existing`.

        Args:
            route (Route): A fully-formed Route (name, references,
                distance_threshold, optional metadata).

        Returns:
            str: The added route's name.

        Raises:
            ValueError: If a route with this name already exists on the router.
                Use :meth:`add_route_references` to extend an existing route.
        """
        if self.get(route.name) is not None:
            raise ValueError(
                f"Route {route.name!r} already exists on router {self.name!r}; "
                f"use add_route_references() to add references to it"
            )
        self._add_routes([route])
        self._update_router_state()
        return route.name

    def remove_route(self, route_name: str) -> None:
        """Remove a route and all references from the semantic router.

        Like :meth:`add_route`, this replaces the router's stored config with
        this instance's route list, so removing one route from a router holding
        only a subset drops the rest from the config :meth:`from_existing`
        reads.

        Args:
            route_name (str): Name of the route to remove.

        Raises:
            PartialDeletionError: If some of the route's reference keys could not
                be unlinked. The route is then kept with exactly those references
                and the config persisted before raising, so the router keeps
                describing what the index can still match and a retry removes the
                remainder.
        """
        route = self.get(route_name)
        if route is None:
            logger.warning(f"Route {route_name} is not found in the SemanticRouter")
            return

        # Pairs, not a dict: references are not deduplicated on the way in, and
        # collapsing two identical references here would silently drop one.
        keyed_references = [
            (
                self._route_ref_key(self._index, route.name, hashify(reference)),
                reference,
            )
            for reference in route.references
        ]
        keys = list({key for key, _ in keyed_references})
        deleted, failed_keys = self._index._drop_keys(keys)
        failed = set(failed_keys)
        remaining = [ref for key, ref in keyed_references if key in failed]

        if remaining:
            route.references = remaining
        else:
            self.routes = [r for r in self.routes if r.name != route_name]
        self._update_router_state()

        if failed:
            raise PartialDeletionError(
                f"Failed to unlink {len(failed)} reference key(s) for route "
                f"{route_name!r}, so the route was kept with those references. "
                f"Retry to remove it.",
                failed_keys=sorted(failed),
                deleted=deleted,
            )

    def delete(self) -> None:
        """Delete the semantic router index and its persisted route config.

        Raises:
            ValueError: If ``create_index=False``. Use :meth:`clear` to
                remove the route references and leave the index standing.
        """
        if not self._create_index:
            raise ValueError(EXTERNAL_INDEX_DROP_CONFLICT)
        self._index.delete(drop=True)
        # The route config is stored as a standalone JSON key that is not
        # tracked by the search index, so it must be removed explicitly.
        self._index._redis_client.delete(f"{self.name}:route_config")

    def clear(self) -> None:
        """Delete every route reference, leaving the index in place.

        Clears by index membership. Available under ``create_index=False``;
        dropping the index is :meth:`delete`.

        Warning:
            The stored ``route_config`` is left as it was, here and on the
            default path. A separate process calling :meth:`from_existing`
            afterwards will report routes whose reference vectors are gone.
            :meth:`remove_route` keeps the two in step.
        """
        self._index.clear()
        self.routes = []

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        **kwargs,
    ) -> Self:
        """Create a SemanticRouter from a dictionary.

        Args:
            data (Dict[str, Any]): The dictionary containing the semantic router data.

        Returns:
            SemanticRouter: The semantic router instance.

        Raises:
            ValueError: If required data is missing or invalid.

        .. code-block:: python

            from redisvl.extensions.router import SemanticRouter
            router_data = {
                "name": "example_router",
                "routes": [{"name": "route1", "references": ["ref1"], "distance_threshold": 0.5}],
                "vectorizer": {"type": "openai", "model": "text-embedding-ada-002"},
            }
            router = SemanticRouter.from_dict(router_data)
        """
        from redisvl.utils.vectorize import vectorizer_from_dict

        try:
            name = data["name"]
            routes_data = data["routes"]
            vectorizer_data = data["vectorizer"]
            routing_config_data = data["routing_config"]
        except KeyError as e:
            raise ValueError(f"Unable to load semantic router from dict: {str(e)}")

        try:
            vectorizer = vectorizer_from_dict(vectorizer_data)
        except Exception as e:
            raise ValueError(f"Unable to load vectorizer: {str(e)}")

        if not vectorizer:
            raise ValueError(f"Unable to load vectorizer: {vectorizer_data}")

        routes = [Route(**route) for route in routes_data]
        routing_config = RoutingConfig(**routing_config_data)

        return cls(
            name=name,
            routes=routes,
            vectorizer=vectorizer,
            routing_config=routing_config,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the SemanticRouter instance to a dictionary.

        Returns:
            Dict[str, Any]: The dictionary representation of the SemanticRouter.

        .. code-block:: python

            from redisvl.extensions.router import SemanticRouter
            from redisvl.utils.vectorize import HFTextVectorizer

            router = SemanticRouter(
                name="example_router",
                routes=[],
                vectorizer=HFTextVectorizer(
                    model="sentence-transformers/all-mpnet-base-v2"
                ),
                redis_url="redis://localhost:6379",
            )
            router_dict = router.to_dict()
        """
        return {
            "name": self.name,
            "routes": [model_to_dict(route) for route in self.routes],
            "vectorizer": {
                "type": self.vectorizer.type,
                "model": self.vectorizer.model,
                "dtype": self.vectorizer.dtype,
            },
            "routing_config": model_to_dict(self.routing_config),
        }

    @classmethod
    def from_yaml(
        cls,
        file_path: str,
        **kwargs,
    ) -> Self:
        """Create a SemanticRouter from a YAML file.

        Args:
            file_path (str): The path to the YAML file.

        Returns:
            SemanticRouter: The semantic router instance.

        Raises:
            ValueError: If the file path is invalid.
            FileNotFoundError: If the file does not exist.

        .. code-block:: python

            from redisvl.extensions.router import SemanticRouter
            router = SemanticRouter.from_yaml("router.yaml", redis_url="redis://localhost:6379")
        """
        try:
            fp = Path(file_path).resolve()
        except OSError as e:
            raise ValueError(f"Invalid file path: {file_path}") from e

        if not fp.exists():
            raise FileNotFoundError(f"File {file_path} does not exist")

        with open(fp, "r") as f:
            yaml_data = yaml.safe_load(f)
            return cls.from_dict(
                yaml_data,
                **kwargs,
            )

    def to_yaml(self, file_path: str, overwrite: bool = True) -> None:
        """Write the semantic router to a YAML file.

        Args:
            file_path (str): The path to the YAML file.
            overwrite (bool): Whether to overwrite the file if it already exists.

        Raises:
            FileExistsError: If the file already exists and overwrite is False.

        .. code-block:: python

            from redisvl.extensions.router import SemanticRouter
            from redisvl.utils.vectorize import HFTextVectorizer

            router = SemanticRouter(
                name="example_router",
                routes=[],
                vectorizer=HFTextVectorizer(
                    model="sentence-transformers/all-mpnet-base-v2"
                ),
                redis_url="redis://localhost:6379",
            )
            router.to_yaml("router.yaml")
        """
        fp = Path(file_path).resolve()
        if fp.exists() and not overwrite:
            raise FileExistsError(f"Schema file {file_path} already exists.")

        with open(fp, "w") as f:
            yaml_data = self.to_dict()
            yaml.dump(yaml_data, f, sort_keys=False)

    # reference methods
    def add_route_references(
        self,
        route_name: str,
        references: str | list[str],
    ) -> list[str]:
        """Add a reference(s) to an existing route.

        Args:
            router_name (str): The name of the router.
            references (Union[str, List[str]]): The reference or list of references to add.

        Returns:
            List[str]: The list of added references keys.
        """

        if isinstance(references, str):
            references = [references]

        route_references: list[dict[str, Any]] = []
        keys: list[str] = []

        # embed route references as a single batch
        reference_vectors = self.vectorizer.embed_many(references, as_buffer=True)

        # set route references
        for i, reference in enumerate(references):
            reference_hash = hashify(reference)

            route_references.append(
                {
                    "reference_id": reference_hash,
                    "route_name": route_name,
                    "reference": reference,
                    "vector": reference_vectors[i],
                }
            )
            keys.append(self._route_ref_key(self._index, route_name, reference_hash))

        keys = self._index.load(route_references, keys=keys)

        route = self.get(route_name)
        if not route:
            raise ValueError(f"Route {route_name} not found in the SemanticRouter")
        route.references.extend(references)
        self._update_router_state()
        return keys

    @staticmethod
    def _make_filter_queries(ids: list[str]) -> list[FilterQuery]:
        """Create a filter query for the given ids."""

        queries = []

        for id in ids:
            if not id:
                # `None` renders as the match-all `*` and would match every
                # reference; `""` renders `@reference_id:{""}`, which this index
                # cannot answer reliably without `INDEXEMPTY`. Callers take the
                # first row of each query's results, so a match-all returns --
                # and, from delete_route_references, deletes -- an arbitrary
                # reference the caller never named.
                raise ValueError(
                    "reference ids must be non-empty strings; received an empty id"
                )
            fe = Tag("reference_id") == id
            fq = FilterQuery(return_fields=_REFERENCE_FIELDS, filter_expression=fe)
            queries.append(fq)

        return queries

    def get_route_references(
        self,
        route_name: str = "",
        reference_ids: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Get the stored references of a route, by route name, ids or keys.

        Args:
            route_name (str): Selects exactly the references of this route: a
                route named ``billing:refunds`` is not part of ``billing``.
            reference_ids (Optional[List[str]]): Reference ids to look up. Two
                routes holding the same reference text share an id, so prefer
                ``route_name`` or ``keys`` when routes may overlap.
            keys (Optional[List[str]]): Full reference keys
                (``<router>:<route>:<reference_hash>``), with or without
                ``route_name``.

        Returns:
            List[Dict[str, Any]]: The stored references found, which is empty
            when nothing matches.

        Raises:
            ValueError: If none of ``route_name``, ``reference_ids`` or ``keys``
                is given.
        """

        if reference_ids:
            queries = self._make_filter_queries(reference_ids)
        elif route_name or keys:
            if not keys:
                keys = self._route_reference_keys(route_name)
            # Two routes holding the same reference text share a reference id,
            # so each query is pinned to its own key rather than run by id.
            queries = []
            for key in convert_bytes(list(keys)):
                query = FilterQuery(return_fields=_REFERENCE_FIELDS)
                query.limit_ids(key)
                queries.append(query)
        else:
            raise ValueError(
                "Must provide a route name, reference ids, or keys to get references"
            )

        res = self._index.batch_query(queries)

        return [r[0] for r in res if len(r) > 0]

    def delete_route_references(
        self,
        route_name: str = "",
        reference_ids: list[str] | None = None,
        keys: list[str] | None = None,
    ) -> int:
        """Delete references from a route, by route name, ids or keys.

        Args:
            route_name (str): Deletes exactly the references of this route: a
                route named ``billing:refunds`` is not part of ``billing``.
            reference_ids (Optional[List[str]]): Reference ids to delete.
            keys (Optional[List[str]]): Full reference keys
                (``<router>:<route>:<reference_hash>``) to delete.

        Returns:
            int: Number of objects deleted

        Raises:
            ValueError: If no references match the given route/ids/keys.
            PartialDeletionError: If some keys could not be unlinked. Raised only
                after the surviving references have been reconciled and persisted,
                so a retry picks up exactly what is left.

        Note:
            Deleting every reference of a route removes the route itself, matching
            :meth:`remove_route`. A route with no references cannot match anything,
            and :class:`~redisvl.extensions.router.schema.Route` rejects an empty
            reference list, so persisting one would produce a config that
            :meth:`from_existing` can no longer load.

        Note:
            On Redis Cluster keys are unlinked one at a time and a per-key failure
            is logged rather than raised. References whose key failed to unlink are
            deliberately *kept* in the persisted route config: the hash is still in
            the index and the router would keep matching it, so dropping it from
            the config would leave the router claiming a reference is gone while
            still routing to it.
        """

        if reference_ids and not keys:
            queries = self._make_filter_queries(reference_ids)
            res = self._index.batch_query(queries)
            keys = [r[0]["id"] for r in res if len(r) > 0]
        elif not keys:
            keys = self._route_reference_keys(route_name)

        if not keys:
            raise ValueError(f"No references found for route {route_name}")

        # Read each hash before deleting, so the in-memory routes can be reconciled
        # against whichever keys actually go away. The hash stores its own
        # route_name, which beats recovering it from the key: route names may
        # themselves contain the key separator. Keying by key also collapses a
        # caller-supplied duplicate, which would otherwise be removed twice.
        stored_by_key = {
            key: convert_bytes(self._index._redis_client.hgetall(key))  # type: ignore
            for key in convert_bytes(list(keys))
        }

        # A hash already gone (removed by another client, say) has nothing to read,
        # so its reference is recovered from the config instead. Left in place, it
        # could never be deleted: no index entry and no key would point to it.
        configured_by_key = {
            self._route_ref_key(self._index, route.name, hashify(reference)): (
                route.name,
                reference,
            )
            for route in self.routes
            for reference in route.references
        }

        deleted, failed_keys = self._index._drop_keys(list(stored_by_key))
        failed = set(failed_keys)

        # Past this point the keys are gone, so nothing here may raise before the
        # config is persisted -- that would leave the config advertising references
        # whose hashes no longer exist, the very divergence this reconciles.
        for key, stored in stored_by_key.items():
            if key in failed:
                continue
            if not stored and key in configured_by_key:
                ref_route_name, reference = configured_by_key[key]
            else:
                ref_route_name = stored.get("route_name", "")
                reference = stored.get("reference")
            route = self.get(ref_route_name)
            if route is None or reference not in route.references:
                logger.warning(
                    f"Deleted route reference {key!r} but found no matching "
                    f"reference in the router config; the config may be stale."
                )
                continue
            # Duplicate references share one hash, so every copy went with it.
            # Edited in place: the list may empty here, which `Route` rejects on
            # assignment, and emptied routes are dropped just below.
            route.references[:] = [ref for ref in route.references if ref != reference]

        # A route whose last reference was just deleted has nothing left to match,
        # and `Route` rejects an empty reference list -- persisting one would write a
        # config that `from_existing`/`from_dict` can no longer load, bricking the
        # router. Deleting every reference of a route removes the route, which is
        # what `remove_route` does when all of its keys unlink.
        self.routes = [route for route in self.routes if route.references]

        self._update_router_state()

        if failed:
            raise PartialDeletionError(
                f"Unlinked {deleted} route reference(s) but {len(failed)} failed; "
                f"those references remain both in the index and in the router "
                f"config. Retry to remove them.",
                failed_keys=sorted(failed),
                deleted=deleted,
            )

        return deleted

    def _update_router_state(self) -> None:
        """Update the router configuration in Redis."""
        self._index._redis_client.json().set(
            f"{self.name}:route_config", f".", self.to_dict()
        )

    def _save_config_change(self, patch: Callable[[dict[str, Any]], None]) -> None:
        """Apply ``patch`` to the stored router config and save the result.

        Patching the stored config, rather than this router's own
        :meth:`to_dict`, keeps routes and settings that other clients saved
        after this router loaded. Without a stored config, the patch applies
        to :meth:`to_dict`. A credential or replica that cannot write gets a
        warning instead of an error.
        """
        key = f"{self.name}:route_config"
        client = self._index._redis_client
        try:
            stored = client.json().get(key)
            config = stored if isinstance(stored, dict) else self.to_dict()
            patch(config)
            client.json().set(key, ".", config)
        except (NoPermissionError, ReadOnlyError):
            logger.warning(
                f"Cannot write {key} with this connection; the change applies "
                f"only to this router in this process, and from_existing() "
                f"will still load the old values."
            )
