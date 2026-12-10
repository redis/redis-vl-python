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
