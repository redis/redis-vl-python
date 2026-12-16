import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from redis.exceptions import ConnectionError, NoPermissionError, ReadOnlyError

from redisvl.extensions.router.schema import (
    DistanceAggregationMethod,
    Route,
    RouteMatch,
    RoutingConfig,
)


def test_route_valid():
    route = Route(
        name="Test Route",
        references=["reference1", "reference2"],
        metadata={"key": "value"},
        distance_threshold=0.3,
    )
    assert route.name == "Test Route"
    assert route.references == ["reference1", "reference2"]
    assert route.metadata == {"key": "value"}
    assert route.distance_threshold == 0.3


def test_route_empty_name():
    with pytest.raises(ValidationError) as excinfo:
        Route(
            name="",
            references=["reference1", "reference2"],
            metadata={"key": "value"},
            distance_threshold=0.3,
        )
    assert "Route name must not be empty" in str(excinfo.value)


def test_route_empty_references():
    with pytest.raises(ValidationError) as excinfo:
        Route(
            name="Test Route",
            references=[],
            metadata={"key": "value"},
            distance_threshold=0.3,
        )
    assert "References must not be empty" in str(excinfo.value)


def test_route_non_empty_references():
    with pytest.raises(ValidationError) as excinfo:
        Route(
            name="Test Route",
            references=["reference1", ""],
            metadata={"key": "value"},
            distance_threshold=0.3,
        )
    assert "All references must be non-empty strings" in str(excinfo.value)


def test_route_valid_no_threshold():
    route = Route(
        name="Test Route",
        references=["reference1", "reference2"],
        metadata={"key": "value"},
    )
    assert route.name == "Test Route"
    assert route.references == ["reference1", "reference2"]
    assert route.metadata == {"key": "value"}


def test_route_invalid_threshold_zero():
    with pytest.raises(ValidationError) as excinfo:
        Route(
            name="Test Route",
            references=["reference1", "reference2"],
            metadata={"key": "value"},
            distance_threshold=0,
        )
    assert "Input should be greater than 0" in str(excinfo.value)


def test_route_threshold_assignment_is_validated():
    route = Route(name="Test Route", references=["reference1"])
    with pytest.raises(ValidationError):
        route.distance_threshold = float("nan")
    assert route.distance_threshold == 0.5


def test_update_route_thresholds_applies_nothing_when_any_value_is_invalid():
    from redisvl.extensions.router.semantic import SemanticRouter

    # Validation fails before the config is saved, so skip the index setup;
    # vectorizer=None keeps model_construct from loading the default model.
    router = SemanticRouter.model_construct(
        routes=[
            Route(name="greeting", references=["hello"]),
            Route(name="farewell", references=["bye"]),
        ],
        vectorizer=None,
    )
    with pytest.raises(ValidationError):
        router.update_route_thresholds({"greeting": 0.9, "farewell": float("nan")})
    assert router.route_thresholds == {"greeting": 0.5, "farewell": 0.5}


# Each update method saves through its own call, so both are exercised.
_CONFIG_UPDATES = [
    pytest.param(
        lambda r: r.update_route_thresholds({"greeting": 0.9}),
        lambda r: r.route_thresholds["greeting"],
        0.9,
        id="thresholds",
    ),
    pytest.param(
        lambda r: r.update_routing_config(RoutingConfig(max_k=3)),
        lambda r: r.routing_config.max_k,
        3,
        id="routing_config",
    ),
    pytest.param(
        lambda r: r.update_routing_config({"max_k": 3}),
        lambda r: r.routing_config.max_k,
        3,
        id="routing_config_dict",
    ),
]


def _router_whose_config_save_raises(error):
    from redisvl.extensions.router.semantic import SemanticRouter

    router = SemanticRouter.model_construct(
        name="r",
        routes=[Route(name="greeting", references=["hello"])],
        vectorizer=SimpleNamespace(type="hf", model="m", dtype="float32"),
        routing_config=RoutingConfig(),
    )
    router._index = MagicMock()
    router._index._redis_client.json.return_value.get.return_value = None
    router._index._redis_client.json.return_value.set.side_effect = error
    return router


@pytest.mark.parametrize(
    "command, error",
    [
        ("set", NoPermissionError("no json.set")),
        ("get", NoPermissionError("no json.get")),
        ("set", ReadOnlyError("read only replica")),
    ],
    ids=["acl_set", "acl_get", "replica"],
)
@pytest.mark.parametrize("update, observe, updated", _CONFIG_UPDATES)
def test_config_update_without_write_access_warns_and_applies_locally(
    update, observe, updated, command, error, caplog
):
    router = _router_whose_config_save_raises(None)
    getattr(router._index._redis_client.json.return_value, command).side_effect = error
    with caplog.at_level(logging.WARNING):
        update(router)
    assert observe(router) == updated
    assert "r:route_config" in caplog.text


@pytest.mark.parametrize("update, observe, updated", _CONFIG_UPDATES)
def test_config_update_leaves_router_unchanged_when_save_fails(
    update, observe, updated
):
    router = _router_whose_config_save_raises(ConnectionError("down"))
    before = observe(router)
    with pytest.raises(ConnectionError):
        update(router)
    assert observe(router) == before


def test_update_routing_config_revalidates_a_mutated_instance():
    router = _router_whose_config_save_raises(ConnectionError("down"))
    config = RoutingConfig(max_k=3)
    config.max_k = 0  # RoutingConfig does not validate assignment
    with pytest.raises(ValidationError):
        router.update_routing_config(config)
    assert router.routing_config.max_k == 1


def test_update_routing_config_rejects_unknown_dict_keys():
    router = _router_whose_config_save_raises(ConnectionError("down"))
    with pytest.raises(ValueError, match="maxk"):
        router.update_routing_config({"maxk": 3})
    assert router.routing_config.max_k == 1


def test_threshold_for_a_route_missing_from_the_stored_config_warns(caplog):
    router = _router_whose_config_save_raises(None)
    json_client = router._index._redis_client.json.return_value
    json_client.get.return_value = {"routes": [], "routing_config": {}}
    with caplog.at_level(logging.WARNING):
        router.update_route_thresholds({"greeting": 0.9})
    assert router.route_thresholds == {"greeting": 0.9}
    assert "greeting" in caplog.text


def test_threshold_for_a_route_unknown_to_this_router_is_not_saved():
    router = _router_whose_config_save_raises(None)
    json_client = router._index._redis_client.json.return_value
    json_client.get.return_value = {
        "routes": [
            {"name": "greeting", "distance_threshold": 0.5},
            {"name": "thanks", "distance_threshold": 0.5},
        ],
        "routing_config": {},
    }
    router.update_route_thresholds({"greeting": 0.7, "thanks": 0.9})
    saved = json_client.set.call_args.args[2]["routes"]
    assert {r["name"]: r["distance_threshold"] for r in saved} == {
        "greeting": 0.7,
        "thanks": 0.5,
    }


def test_route_invalid_threshold_negative():
    with pytest.raises(ValidationError) as excinfo:
        Route(
            name="Test Route",
            references=["reference1", "reference2"],
            metadata={"key": "value"},
            distance_threshold=-0.1,
        )
    assert "Input should be greater than 0" in str(excinfo.value)


def test_route_match():
    route_match = RouteMatch(name="test", distance=0.25)
    assert route_match.name == "test"
    assert route_match.distance == 0.25


def test_route_match_no_route():
    route_match = RouteMatch()
    assert route_match.name is None
    assert route_match.distance is None


def test_distance_aggregation_method():
    assert DistanceAggregationMethod.avg == DistanceAggregationMethod("avg")
    assert DistanceAggregationMethod.min == DistanceAggregationMethod("min")
    assert DistanceAggregationMethod.sum == DistanceAggregationMethod("sum")


def test_routing_config_valid():
    config = RoutingConfig(aggregation_method=DistanceAggregationMethod.min, max_k=5)
    assert config.aggregation_method == DistanceAggregationMethod("min")
    assert config.max_k == 5


def test_routing_config_invalid_max_k():
    with pytest.raises(ValidationError) as excinfo:
        RoutingConfig(max_k=0)
    assert "Input should be greater than 0" in str(excinfo.value)


def test_threshold_update_naming_no_route_writes_nothing():
    router = _router_whose_config_save_raises(ConnectionError("down"))
    router.update_route_thresholds({"nope": 0.4})
    assert router.route_thresholds == {"greeting": 0.5}
