import logging

import pytest

from redisvl.extensions.cache.llm import SemanticCache
from redisvl.extensions.message_history import MessageHistory, SemanticMessageHistory
from redisvl.extensions.router import Route, SemanticRouter
from redisvl.index import SearchIndex
from redisvl.query import CountQuery
from redisvl.query.filter import FilterExpression
from redisvl.utils.vectorize import CustomVectorizer
from tests.conftest import skip_if_no_redis_search

VECTORIZER = CustomVectorizer(embed=lambda text: [0.1, 0.2, 0.3])


def make_router(name, client):
    return SemanticRouter(
        name=name,
        routes=[Route(name="greeting", references=["hello"])],
        vectorizer=VECTORIZER,
        redis_client=client,
    )


def make_cache(name, client):
    cache = SemanticCache(name=name, vectorizer=VECTORIZER, redis_client=client)
    cache.store("hello", "world")
    return cache


def make_history(name, client):
    history = MessageHistory(name=name, session_tag="s1", redis_client=client)
    history.add_message({"role": "user", "content": "hello"})
    return history


def make_semantic_history(name, client):
    history = SemanticMessageHistory(
        name=name, session_tag="s1", vectorizer=VECTORIZER, redis_client=client
    )
    history.add_message({"role": "user", "content": "hello"})
    return history


EXTENSIONS = {
    "router": make_router,
    "cache": make_cache,
    "history": make_history,
    "semantic_history": make_semantic_history,
}


def count(extension):
    return extension._index.query(CountQuery(FilterExpression("*")))


@pytest.mark.parametrize("make", EXTENSIONS.values(), ids=EXTENSIONS.keys())
def test_instance_whose_name_shares_a_start_is_isolated(make, client, redis_test_name):
    skip_if_no_redis_search(client)
    name = redis_test_name("isolated")
    sibling = make(f"{name}10", client)
    try:
        own = make(name, client)
        try:
            assert count(own) == 1
        finally:
            own.delete()

        assert count(sibling) == 1
    finally:
        sibling.delete()


def make_sibling_index(client, name):
    """An index whose name starts with ``name``, like a ``cache_10`` next to ``cache_1``."""
    client.execute_command(
        "FT.CREATE", name, "ON", "HASH", "PREFIX", "1", f"{name}:", "SCHEMA", "t", "TAG"
    )  # fmt: skip


@pytest.mark.parametrize("make", EXTENSIONS.values(), ids=EXTENSIONS.keys())
def test_index_with_legacy_prefix_is_accepted_and_warns_only_on_overlap(
    make, client, redis_test_name, caplog
):
    skip_if_no_redis_search(client)
    name = redis_test_name("legacy")
    # Build the index an earlier release would have created: the same schema
    # over the bare name.
    extension = make(name, client)
    schema = extension._index.schema
    extension._index.delete(drop=False)
    schema.index.prefix = name
    SearchIndex(schema, redis_client=client).create()

    try:
        with caplog.at_level(logging.WARNING):
            make(name, client)
        assert "created over the prefix" not in caplog.text

        make_sibling_index(client, f"{name}10")
        with caplog.at_level(logging.WARNING):
            make(name, client)
        assert f"covers the keys of {[f'{name}10']!r}" in caplog.text
    finally:
        client.execute_command("FT.DROPINDEX", f"{name}10")
        extension.delete()


def test_history_warns_on_a_legacy_index_it_cannot_parse(
    client, redis_test_name, caplog
):
    # An old MessageHistory index: bare prefix, no metadata field, plus a field
    # type RedisVL does not parse. Construction must still succeed and warn.
    skip_if_no_redis_search(client)
    name = redis_test_name("legacy_unparsed")
    client.execute_command(
        "FT.CREATE", name, "ON", "HASH", "PREFIX", "1", name, "SCHEMA",
        "role", "TAG", "content", "TEXT", "shape", "GEOSHAPE",
    )  # fmt: skip
    make_sibling_index(client, f"{name}10")
    try:
        with caplog.at_level(logging.WARNING):
            MessageHistory(name=name, redis_client=client)

        assert f"created over the prefix {name!r}" in caplog.text
    finally:
        client.execute_command("FT.DROPINDEX", f"{name}10")
        client.execute_command("FT.DROPINDEX", name)
