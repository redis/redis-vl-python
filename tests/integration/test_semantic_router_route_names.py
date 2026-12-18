import pytest

from redisvl.extensions.router import Route, SemanticRouter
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
def router_with_overlapping_route_names(client, redis_test_name):
    skip_if_no_redis_search(client)
    router = SemanticRouter(
        name=redis_test_name("overlapping_route_names"),
        routes=[
            Route(name="billing:refunds", references=["payment", "refund"]),
            Route(name="billing", references=["payment", "invoice"]),
        ],
        redis_client=client,
        vectorizer=CustomVectorizer(embed=lambda text: [0.1, 0.2, 0.3]),
        overwrite=True,
    )
    yield router
    router.delete()


def test_get_route_references_with_overlapping_route_names(
    router_with_overlapping_route_names,
):
    router = router_with_overlapping_route_names
    for route in router.routes:
        refs = router.get_route_references(route_name=route.name)
        assert sorted((ref["route_name"], ref["reference"]) for ref in refs) == sorted(
            (route.name, reference) for reference in route.references
        )


def test_delete_route_references_with_overlapping_route_names(
    router_with_overlapping_route_names, client
):
    router = router_with_overlapping_route_names
    assert router.delete_route_references(route_name="billing") == 2
    assert router.route_names == ["billing:refunds"]
    assert sorted(
        ref["reference"]
        for ref in router.get_route_references(route_name="billing:refunds")
    ) == ["payment", "refund"]

    stored = client.json().get(f"{router.name}:route_config")
    assert stored["routes"] == router.to_dict()["routes"]
