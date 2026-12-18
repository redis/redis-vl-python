import pytest

from redisvl.extensions.router import Route, SemanticRouter
from redisvl.redis.utils import hashify
from redisvl.utils.vectorize import CustomVectorizer
from tests.conftest import skip_if_no_redis_search


@pytest.mark.parametrize("route_name", ["what's up", "users'", "''", 'it\'s a "quote"'])
def test_route_name_with_apostrophe(client, redis_test_name, route_name):
    skip_if_no_redis_search(client)
    router = SemanticRouter(
        name=redis_test_name("test_router_route_names"),
        routes=[Route(name=route_name, references=["hello"])],
        redis_client=client,
        vectorizer=CustomVectorizer(embed=lambda text: [0.1, 0.2, 0.3]),
        overwrite=True,
    )
    try:
        match = router("hello")

        assert match.name == route_name
        assert [m.name for m in router.route_many("hello")] == [route_name]
    finally:
        router.delete()


@pytest.fixture
def overlapping_routes_router(client, redis_test_name):
    skip_if_no_redis_search(client)
    router = SemanticRouter(
        name=redis_test_name("overlapping_route_names"),
        routes=[
            Route(name="billing", references=["help", "invoice"]),
            Route(name="billing:refunds", references=["help", "refund"]),
        ],
        redis_client=client,
        vectorizer=CustomVectorizer(embed=lambda text: [0.1, 0.2, 0.3]),
        overwrite=True,
    )
    yield router
    router.delete()


def test_get_route_references_selects_exactly_the_named_route(
    overlapping_routes_router,
):
    # "help" is in both routes, so both references share one reference id.
    router = overlapping_routes_router
    for route in router.routes:
        references = router.get_route_references(route_name=route.name)
        assert sorted((r["route_name"], r["reference"]) for r in references) == [
            (route.name, reference) for reference in sorted(route.references)
        ]

    # A key alone reads that key, even when the reference text is shared.
    key = router._route_ref_key(router._index, "billing:refunds", hashify("help"))
    assert [
        (r["route_name"], r["reference"])
        for r in router.get_route_references(keys=[key])
    ] == [("billing:refunds", "help")]


def test_delete_route_references_keeps_a_route_nested_under_the_name(
    overlapping_routes_router, client
):
    router = overlapping_routes_router

    assert router.delete_route_references(route_name="billing") == 2

    assert router.route_names == ["billing:refunds"]
    stored = client.json().get(f"{router.name}:route_config")
    assert [route["name"] for route in stored["routes"]] == ["billing:refunds"]


def test_delete_route_references_skips_a_nested_router(client, redis_test_name):
    skip_if_no_redis_search(client)
    vectorizer = CustomVectorizer(embed=lambda text: [0.1, 0.2, 0.3])
    name = redis_test_name("nested_router")
    outer = SemanticRouter(
        name=name,
        routes=[Route(name="billing", references=["invoice"])],
        redis_client=client,
        vectorizer=vectorizer,
        overwrite=True,
    )
    # Its keys, route_config included, sit under "<name>:billing:".
    inner = SemanticRouter(
        name=f"{name}:billing",
        routes=[Route(name="other", references=["refund"])],
        redis_client=client,
        vectorizer=vectorizer,
        overwrite=True,
    )
    try:
        assert outer.delete_route_references(route_name="billing") == 1
        assert [r["reference"] for r in inner.get_route_references("other")] == [
            "refund"
        ]
    finally:
        inner.delete()
        outer.delete()
