import pathlib
import warnings
from contextlib import suppress

import numpy as np
import pytest
from redis.exceptions import ConnectionError

from redisvl.extensions.router import SemanticRouter
from redisvl.extensions.router.schema import (
    DistanceAggregationMethod,
    Route,
    RoutingConfig,
)
from redisvl.redis.connection import is_version_gte
from redisvl.redis.utils import convert_bytes
from redisvl.utils.vectorize import HFTextVectorizer
from tests.conftest import skip_if_no_redis_search, skip_if_redis_version_below

pytestmark = pytest.mark.requires_hf


def get_base_path():
    return pathlib.Path(__file__).parent.resolve()


@pytest.fixture
def routes():
    return [
        Route(
            name="greeting",
            references=["hello", "hi"],
            metadata={"type": "greeting"},
            distance_threshold=0.3,
        ),
        Route(
            name="farewell",
            references=["bye", "goodbye"],
            metadata={"type": "farewell"},
            distance_threshold=0.2,
        ),
    ]


@pytest.fixture
def semantic_router(client, routes, hf_vectorizer, redis_test_name):
    skip_if_no_redis_search(client)
    router = SemanticRouter(
        name=redis_test_name("test_router"),
        routes=routes,
        routing_config=RoutingConfig(max_k=2),
        redis_client=client,
        overwrite=False,
        vectorizer=hf_vectorizer,
    )
    yield router
    router.clear()
    router.delete()


@pytest.fixture(autouse=True)
def disable_deprecation_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_initialize_router(semantic_router):
    assert semantic_router.name == semantic_router.name
    assert len(semantic_router.routes) == 2
    assert semantic_router.routing_config.max_k == 2


def test_router_properties(semantic_router):
    route_names = semantic_router.route_names
    assert "greeting" in route_names
    assert "farewell" in route_names

    thresholds = semantic_router.route_thresholds
    assert thresholds["greeting"] == 0.3
    assert thresholds["farewell"] == 0.2


def test_get_route(semantic_router):
    route = semantic_router.get("greeting")
    assert route is not None
    assert route.name == "greeting"
    assert "hello" in route.references


def test_get_non_existing_route(semantic_router):
    route = semantic_router.get("non_existent_route")
    assert route is None


def test_single_query(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    match = semantic_router("hello")
    assert match.name == "greeting"
    assert match.distance <= semantic_router.route_thresholds["greeting"]


def test_single_query_no_match(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    match = semantic_router("unknown_phrase")
    assert match.name is None


def test_multiple_query(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    matches = semantic_router.route_many("hello", max_k=2)
    assert len(matches) > 0
    assert matches[0].name == "greeting"


def test_update_routing_config(semantic_router, client):
    new_config = RoutingConfig(max_k=27, aggregation_method="min")
    semantic_router.update_routing_config(new_config)
    assert semantic_router.routing_config.max_k == 27
    assert (
        semantic_router.routing_config.aggregation_method
        == DistanceAggregationMethod.min
    )
    reloaded = SemanticRouter.from_existing(
        name=semantic_router.name, redis_client=client
    )
    assert reloaded.routing_config.max_k == 27
    assert reloaded.routing_config.aggregation_method == DistanceAggregationMethod.min


def test_update_route_thresholds_survives_from_existing(semantic_router, client):
    semantic_router.update_route_thresholds({"greeting": 0.7, "nope": 0.1})
    reloaded = SemanticRouter.from_existing(
        name=semantic_router.name, redis_client=client
    )
    assert reloaded.route_thresholds == {"greeting": 0.7, "farewell": 0.2}


@pytest.mark.parametrize(
    "update",
    [
        lambda r: r.update_route_thresholds({"greeting": 0.6}),
        lambda r: r.update_routing_config(RoutingConfig(max_k=3)),
    ],
    ids=["thresholds", "routing_config"],
)
def test_config_update_keeps_routes_saved_by_another_router(
    semantic_router, client, update
):
    stale = SemanticRouter.from_existing(name=semantic_router.name, redis_client=client)
    semantic_router.add_route(Route(name="thanks", references=["thank you"]))
    update(stale)
    reloaded = SemanticRouter.from_existing(
        name=semantic_router.name, redis_client=client
    )
    assert set(reloaded.route_names) == {"greeting", "farewell", "thanks"}


def test_vector_query(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    vector = semantic_router.vectorizer.embed("goodbye")
    match = semantic_router(vector=vector)
    assert match.name == "farewell"


def test_vector_query_no_match(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    vector = [
        0.0
    ] * semantic_router.vectorizer.dims  # Random vector unlikely to match any route
    match = semantic_router(vector=vector)
    assert match.name is None


def test_add_route(semantic_router):
    new_routes = [
        Route(
            name="politics",
            references=[
                "are you liberal or conservative?",
                "who will you vote for?",
                "political speech",
            ],
            metadata={"type": "greeting"},
        )
    ]
    semantic_router._add_routes(new_routes)

    route = semantic_router.get("politics")
    assert route is not None
    assert route.name == "politics"
    assert "political speech" in route.references

    redis_version = semantic_router._index.client.info()["redis_version"]
    if is_version_gte(redis_version, "7.0.0"):
        match = semantic_router("political speech")
        print(match, flush=True)
        assert match is not None
        assert match.name == "politics"


def test_add_route_public(semantic_router):
    new_route = Route(
        name="politics",
        references=[
            "are you liberal or conservative?",
            "who will you vote for?",
            "political speech",
        ],
        metadata={"type": "politics"},
        distance_threshold=0.3,
    )
    added_name = semantic_router.add_route(new_route)
    assert added_name == "politics"

    route = semantic_router.get("politics")
    assert route is not None
    assert route.name == "politics"
    assert "political speech" in route.references

    redis_version = semantic_router._index.client.info()["redis_version"]
    if is_version_gte(redis_version, "7.0.0"):
        match = semantic_router("political speech")
        assert match is not None
        assert match.name == "politics"


def test_add_route_survives_from_existing(
    client, redis_url, routes, redis_test_name, hf_vectorizer
):
    skip_if_no_redis_search(client)
    skip_if_redis_version_below(client, "7.0.0")

    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_add_route_persist"),
            routes=routes,
            routing_config=RoutingConfig(max_k=2),
            redis_client=client,
            overwrite=True,
            vectorizer=hf_vectorizer,
        )

        new_route = Route(
            name="politics",
            references=["political speech", "who will you vote for?"],
            metadata={"type": "politics"},
            distance_threshold=0.3,
        )
        router.add_route(new_route)

        reloaded = SemanticRouter.from_existing(
            name=router.name,
            redis_client=client,
        )
        reloaded_route = reloaded.get("politics")
        assert reloaded_route is not None
        assert "political speech" in reloaded_route.references
        assert {r.name for r in reloaded.routes} == {
            "greeting",
            "farewell",
            "politics",
        }
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_add_route_duplicate_raises(semantic_router):
    duplicate = Route(
        name="greeting",
        references=["howdy"],
        distance_threshold=0.3,
    )
    with pytest.raises(ValueError):
        semantic_router.add_route(duplicate)


def test_remove_routes(semantic_router):
    semantic_router.remove_route("greeting")
    assert semantic_router.get("greeting") is None

    semantic_router.remove_route("unknown_route")
    assert semantic_router.get("unknown_route") is None


def test_remove_route_survives_from_existing(
    client, redis_url, routes, redis_test_name, hf_vectorizer
):
    skip_if_no_redis_search(client)
    skip_if_redis_version_below(client, "7.0.0")

    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_remove_route_persist"),
            routes=routes,
            routing_config=RoutingConfig(max_k=2),
            redis_client=client,
            overwrite=True,
            vectorizer=hf_vectorizer,
        )

        router.remove_route("greeting")
        assert router.get("greeting") is None

        reloaded = SemanticRouter.from_existing(
            name=router.name,
            redis_client=client,
        )
        assert reloaded.get("greeting") is None
        assert {r.name for r in reloaded.routes} == {"farewell"}
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_to_dict(semantic_router):
    router_dict = semantic_router.to_dict()
    assert router_dict["name"] == semantic_router.name
    assert len(router_dict["routes"]) == len(semantic_router.routes)
    assert router_dict["vectorizer"]["type"] == semantic_router.vectorizer.type


def test_from_dict(semantic_router):
    router_dict = semantic_router.to_dict()
    new_router = SemanticRouter.from_dict(
        router_dict, redis_client=semantic_router._index.client, overwrite=True
    )
    assert new_router.to_dict() == router_dict


def test_to_yaml(semantic_router):
    yaml_file = str(get_base_path().joinpath("../../schemas/semantic_router.yaml"))
    semantic_router.name = "test-router"
    semantic_router.to_yaml(yaml_file, overwrite=True)
    assert pathlib.Path(yaml_file).exists()


def test_from_yaml(semantic_router):
    yaml_file = str(get_base_path().joinpath("../../schemas/semantic_router.yaml"))
    new_router = SemanticRouter.from_yaml(
        yaml_file, redis_client=semantic_router._index.client, overwrite=True
    )
    nr = new_router.to_dict()
    nr.pop("name")
    sr = semantic_router.to_dict()
    sr.pop("name")
    assert nr == sr


def test_to_dict_missing_fields():
    data = {
        "name": "incomplete-router",
        "routes": [],
        "vectorizer": {"type": "HFTextVectorizer", "model": "bert-base-uncased"},
    }
    with pytest.raises(ValueError):
        SemanticRouter.from_dict(data)


def test_invalid_vectorizer():
    data = {
        "name": "invalid-router",
        "routes": [],
        "vectorizer": {"type": "InvalidVectorizer", "model": "invalid-model"},
        "routing_config": {},
    }
    with pytest.raises(ValueError):
        SemanticRouter.from_dict(data)


def test_yaml_invalid_file_path():
    with pytest.raises(FileNotFoundError):
        SemanticRouter.from_yaml("invalid_path.yaml", redis_client=None)


def test_idempotent_to_dict(semantic_router):
    router_dict = semantic_router.to_dict()
    new_router = SemanticRouter.from_dict(
        router_dict, redis_client=semantic_router._index.client, overwrite=True
    )
    assert new_router.to_dict() == router_dict


def test_bad_connection_info(routes, redis_test_name):
    with pytest.raises(ConnectionError):
        SemanticRouter(
            name=redis_test_name("test_router"),
            routes=routes,
            routing_config=RoutingConfig(distance_threshold=0.3, max_k=2),
            redis_url="redis://localhost:6389",  # bad connection url
            overwrite=False,
        )


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32", "float64"])
async def test_different_vector_dtypes(
    client, redis_url, routes, redis_test_name, dtype
):
    skip_if_no_redis_search(client)
    router = SemanticRouter(
        name=redis_test_name(f"{dtype}_router"),
        routes=routes,
        dtype=dtype,
        redis_url=redis_url,
    )
    try:
        # The query vector must be packed in the index's dtype, or Redis
        # rejects it with a blob-size mismatch.
        assert [m.name for m in router.route_many("hello", max_k=5)] == ["greeting"]
        matches = await router.aroute_many("hello", max_k=5)
        assert [m.name for m in matches] == ["greeting"]
    finally:
        router.delete()
        await router.adisconnect()


def test_reopened_router_keeps_vectorizer_dtype(
    client, redis_url, routes, redis_test_name, tmp_path
):
    skip_if_no_redis_search(client)
    skip_if_redis_version_below(client, "7.0.0")

    router = SemanticRouter(
        name=redis_test_name("reopen_router"),
        routes=routes,
        vectorizer=HFTextVectorizer(dtype="float16"),
        redis_url=redis_url,
        overwrite=True,
    )
    try:
        yaml_file = str(tmp_path / "router.yaml")
        router.to_yaml(yaml_file)
        reopened_routers = [
            SemanticRouter.from_existing(router.name, redis_url=redis_url),
            # Attaching skips the schema check, so a wrong dtype would only
            # surface when the router is queried.
            SemanticRouter.from_existing(
                router.name, redis_url=redis_url, create_index=False
            ),
            SemanticRouter.from_yaml(yaml_file, redis_url=redis_url),
        ]
        for reopened in reopened_routers:
            assert reopened.vectorizer.dtype == "float16"
            assert reopened("hello").name == "greeting"
    finally:
        router.delete()


def test_stored_config_without_dtype_opens_as_float32(semantic_router, client):
    key = f"{semantic_router.name}:route_config"
    client.json().delete(key, "$.vectorizer.dtype")

    reopened = SemanticRouter.from_existing(semantic_router.name, redis_client=client)
    assert reopened.vectorizer.dtype == "float32"


def test_bad_dtype_connecting_to_exiting_router(
    client, redis_url, routes, redis_test_name
):
    skip_if_no_redis_search(client)
    # Skip this test for Redis 6.2.x as FT.INFO doesn't return dims properly
    redis_version = client.info()["redis_version"]
    if redis_version.startswith("6.2"):
        pytest.skip(
            "Redis 6.2.x FT.INFO doesn't properly return vector dims for reconnection"
        )
    router_name = redis_test_name("float64_router")
    router = None

    try:
        router = SemanticRouter(
            name=router_name,
            routes=routes,
            dtype="float64",
            redis_url=redis_url,
        )

        same_type = SemanticRouter(
            name=router_name,
            routes=routes,
            dtype="float64",
            redis_url=redis_url,
        )
        assert same_type.name == router.name

        with pytest.raises(ValueError):
            SemanticRouter(
                name=router_name,
                routes=routes,
                dtype="float16",
                redis_url=redis_url,
            )
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_vectorizer_dtype_mismatch(
    client, routes, redis_url, hf_vectorizer_float16, redis_test_name
):
    skip_if_no_redis_search(client)
    with pytest.raises(ValueError):
        SemanticRouter(
            name=redis_test_name("test_dtype_mismatch"),
            routes=routes,
            dtype="float32",
            vectorizer=hf_vectorizer_float16,
            redis_url=redis_url,
            overwrite=True,
        )


def test_invalid_vectorizer(client, redis_url, redis_test_name):
    skip_if_no_redis_search(client)
    with pytest.raises(TypeError):
        SemanticRouter(
            name=redis_test_name("test_invalid_vectorizer"),
            vectorizer="invalid_vectorizer",  # type: ignore
            redis_url=redis_url,
            overwrite=True,
        )


def test_passes_through_dtype_to_default_vectorizer(
    client, routes, redis_url, redis_test_name
):
    skip_if_no_redis_search(client)
    # The default is float32, so we should see float64 if we pass it in.
    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_pass_through_dtype"),
            routes=routes,
            dtype="float64",
            redis_url=redis_url,
            overwrite=True,
        )
        assert router.vectorizer.dtype == "float64"
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_deprecated_dtype_argument(client, routes, redis_url, redis_test_name):
    skip_if_no_redis_search(client)
    router = None
    try:
        with pytest.warns(DeprecationWarning):
            router = SemanticRouter(
                name=redis_test_name("test_deprecated_dtype"),
                routes=routes,
                dtype="float32",
                redis_url=redis_url,
                overwrite=True,
            )
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_deprecated_distance_threshold_argument(
    semantic_router, client, routes, redis_url, redis_test_name
):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")
    skip_if_no_redis_search(client)

    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_pass_through_dtype"),
            routes=routes,
            redis_url=redis_url,
            overwrite=True,
        )
        with pytest.warns(DeprecationWarning):
            router("hello", distance_threshold=0.3)
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_routes_different_distance_thresholds_get_two(
    semantic_router, client, routes, redis_url, redis_test_name
):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")
    skip_if_no_redis_search(client)
    routes[0].distance_threshold = 0.5
    routes[1].distance_threshold = 0.7

    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_routes_different_distance_thresholds"),
            routes=routes,
            redis_url=redis_url,
            overwrite=True,
        )

        matches = router.route_many("hello", max_k=2)
        assert len(matches) == 2
        assert matches[0].name == "greeting"
        assert matches[1].name == "farewell"
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_routes_different_distance_thresholds_get_one(
    semantic_router, client, routes, redis_url, redis_test_name
):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")
    skip_if_no_redis_search(client)

    routes[0].distance_threshold = 0.5

    # don't match on second
    routes[1].distance_threshold = 0.3

    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_routes_different_distance_thresholds"),
            routes=routes,
            redis_url=redis_url,
            overwrite=True,
        )

        matches = router.route_many("hello", max_k=2)
        assert len(matches) == 1
        assert matches[0].name == "greeting"
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_threshold_filter_applies_before_max_k_truncation(
    client, routes, hf_vectorizer, redis_test_name
):
    """A closer route that misses its own threshold must not crowd out a
    farther one that meets its threshold."""
    skip_if_no_redis_search(client)
    # With all-mpnet-base-v2 and avg aggregation, "hello" sits ~0.07 from
    # greeting and ~0.60 from farewell. (Under min, greeting would be ~0.)
    routes[0].distance_threshold = 0.01
    routes[1].distance_threshold = 0.8

    router = SemanticRouter(
        name=redis_test_name("test_threshold_filter_before_max_k"),
        routes=routes,
        routing_config=RoutingConfig(
            max_k=1, aggregation_method=DistanceAggregationMethod.avg
        ),
        redis_client=client,
        overwrite=True,
        vectorizer=hf_vectorizer,
    )
    try:
        assert router("hello").name == "farewell"

        # max_k comes from the routing config; route() always uses max_k=1.
        assert [match.name for match in router.route_many("hello")] == ["farewell"]
    finally:
        with suppress(Exception):
            router.clear()
        with suppress(Exception):
            router.delete()


def test_distance_threshold_is_inclusive(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    def greeting_match(threshold: float):
        semantic_router.update_route_thresholds({"greeting": threshold})
        matches = semantic_router.route_many(
            "hey", max_k=2, aggregation_method=DistanceAggregationMethod.min
        )
        return next((m for m in matches if m.name == "greeting"), None)

    reported = greeting_match(2.0).distance

    # Redis reports the distance to 12 significant digits but compares the
    # float32 it computed, so round back to float32 to land exactly on it.
    at_threshold = float(np.float32(reported))
    assert greeting_match(at_threshold) is not None
    assert greeting_match(float(np.nextafter(at_threshold, 0))) is None


def test_add_delete_route_references(semantic_router):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")

    # Add new references to an existing route
    added_refs = semantic_router.add_route_references(
        route_name="greeting", references=["good morning", "hey there"]
    )

    # Verify references were added
    assert len(added_refs) == 2

    # Test that we can match against the new references
    match = semantic_router("hey there")
    assert match.name == "greeting"

    # delete by route
    deleted_count = semantic_router.delete_route_references(
        route_name="farewell",
    )

    assert deleted_count == 2

    # delete by ref_id
    deleted = semantic_router.delete_route_references(
        reference_ids=[added_refs[0].split(":")[-1]]
    )

    assert deleted == 1

    # delete by key
    deleted = semantic_router.delete_route_references(keys=[added_refs[1]])

    assert deleted == 1

    # "greeting" keeps the 2 of its 4 references that were not deleted. "farewell"
    # lost all of its references, so the route itself is gone -- a route with none
    # can never match, and Route rejects an empty list, so persisting one would make
    # the config unloadable by from_existing.
    router_dict = semantic_router.to_dict()
    assert [r["name"] for r in router_dict["routes"]] == ["greeting"]
    assert len(router_dict["routes"][0]["references"]) == 2


def test_from_existing(client, redis_url, routes, redis_test_name):
    skip_if_no_redis_search(client)
    skip_if_redis_version_below(client, "7.0.0")

    # connect separately
    router = None
    try:
        router = SemanticRouter(
            name=redis_test_name("test_router"),
            routes=routes,
            routing_config=RoutingConfig(max_k=2),
            redis_url=redis_url,
            overwrite=False,
        )

        router2 = SemanticRouter.from_existing(
            name=router.name,
            redis_url=redis_url,
        )

        assert router.to_dict() == router2.to_dict()
    finally:
        if router is not None:
            with suppress(Exception):
                router.clear()
            with suppress(Exception):
                router.delete()


def test_delete_removes_route_config_key(
    client, routes, hf_vectorizer, redis_test_name
):
    """delete() must remove the persisted {name}:route_config key (issue #634)."""
    skip_if_no_redis_search(client)

    router = SemanticRouter(
        name=redis_test_name("test_router_delete"),
        routes=routes,
        routing_config=RoutingConfig(max_k=2),
        redis_client=client,
        overwrite=True,
        vectorizer=hf_vectorizer,
    )
    config_key = f"{router.name}:route_config"

    # The config key is written when the router is constructed.
    assert client.exists(config_key)

    router.delete()

    # delete() must drop the index AND remove the standalone config key, so a
    # subsequent from_existing() finds no stale config to load.
    assert not client.exists(config_key)
    with pytest.raises(ValueError):
        SemanticRouter.from_existing(name=router.name, redis_client=client)


def test_from_existing_after_deleting_every_reference_of_a_route(
    client, routes, hf_vectorizer, redis_test_name
):
    """Emptying a route must leave a config from_existing can still load.

    delete_route_references(route_name=...) removes a route's last reference, and
    Route rejects references=[], so persisting the emptied route made the config
    unparsable -- from_existing failed with "References must not be empty" and the
    router could not be reloaded or repaired through the API.
    """
    skip_if_no_redis_search(client)

    router = SemanticRouter(
        name=redis_test_name("test_router_empty_refs"),
        routes=routes,
        routing_config=RoutingConfig(max_k=2),
        redis_client=client,
        overwrite=True,
        vectorizer=hf_vectorizer,
    )
    try:
        router.delete_route_references(route_name="greeting")

        reloaded = SemanticRouter.from_existing(
            name=router.name, redis_client=client, vectorizer=hf_vectorizer
        )
        assert "greeting" not in [route.name for route in reloaded.routes]
        assert reloaded.to_dict() == router.to_dict()
    finally:
        with suppress(Exception):
            router.delete()


def test_get_route_references(semantic_router):
    # Get references for a specific route
    refs = semantic_router.get_route_references(route_name="greeting")

    # Should return at least the initial references
    assert len(refs) == 2

    # Reference IDs should be present
    reference_id = refs[0]["reference_id"]
    # Get references by ID
    id_refs = semantic_router.get_route_references(reference_ids=[reference_id])
    assert len(id_refs) == 1

    with pytest.raises(ValueError):
        semantic_router.get_route_references()


def test_empty_reference_id_deletes_nothing(semantic_router):
    # An empty id used to render the match-all `*`, and because the caller reads
    # the first row of each query's results it removed an arbitrary reference
    # rather than the one asked for.
    prefix = semantic_router._index.schema.index.prefix
    keys_before = set(
        convert_bytes(semantic_router._index._redis_client.keys(f"{prefix}*"))
    )

    with pytest.raises(ValueError):
        semantic_router.delete_route_references(reference_ids=[""])
    with pytest.raises(ValueError):
        semantic_router.get_route_references(reference_ids=[""])

    keys_after = set(
        convert_bytes(semantic_router._index._redis_client.keys(f"{prefix}*"))
    )
    assert keys_after == keys_before


def test_delete_route_references(semantic_router):
    # Get references for a specific route
    deleted = semantic_router.delete_route_references(route_name="greeting")

    assert deleted == 2

    # Deleting every reference of a route removes the route: it can no longer match
    # anything, and a persisted route with references=[] fails Route validation on
    # the way back in, so from_existing could not reload the config.
    router_dict = semantic_router.to_dict()
    assert [r["name"] for r in router_dict["routes"]] == ["farewell"]


async def test_async_routing_matches_sync(semantic_router, monkeypatch):
    skip_if_redis_version_below(semantic_router._index.client, "7.0.0")
    # Loose enough that both routes match, so the max_k default is observable.
    semantic_router.update_route_thresholds({"greeting": 2.0, "farewell": 2.0})
    vector = semantic_router.vectorizer.embed("goodbye")
    inputs = [{"statement": s} for s in ("hello", "unknown_phrase")]
    inputs.append({"vector": vector})
    expected = [(semantic_router(**i), semantic_router.route_many(**i)) for i in inputs]

    def blocking(*args, **kwargs):
        raise AssertionError("the async path made a blocking call")

    # The async path must embed with aembed and query the async index.
    monkeypatch.setattr(type(semantic_router.vectorizer), "embed", blocking)
    monkeypatch.setattr(semantic_router._index, "aggregate", blocking)
    try:
        actual = [
            (await semantic_router.aroute(**i), await semantic_router.aroute_many(**i))
            for i in inputs
        ]
        with pytest.raises(ValueError, match="Must provide a vector or statement"):
            await semantic_router.aroute()
    finally:
        await semantic_router.adisconnect()
    assert actual == expected
    assert semantic_router.aindex is None


async def test_aroute_from_existing_url_connects_from_url(
    redis_url, routes, hf_vectorizer, redis_test_name
):
    name = redis_test_name("test_router_async_from_existing")
    router = SemanticRouter(
        name=name,
        routes=routes,
        redis_url=redis_url,
        overwrite=True,
        vectorizer=hf_vectorizer,
    )
    loaded = SemanticRouter.from_existing(name, redis_url=redis_url)
    try:
        skip_if_no_redis_search(router._index.client)
        skip_if_redis_version_below(router._index.client, "7.0.0")
        assert (await loaded.aroute("hello")).name == "greeting"
        # Built from the caller's URL, not converted from the client that
        # from_existing created, so URL-only setups (unix, sentinel) work too.
        assert loaded.aindex._redis_url == redis_url
    finally:
        await loaded.adisconnect()
        router.delete()
