"""
Unit tests for how SearchIndex.search() and AsyncSearchIndex.search() return a
RESP3 FT.SEARCH reply on a cluster client.

A client on RESP3 gets the reply back as a dict rather than a Result, and
query() reads it as a Result. The integration suite covers standalone clients
on every response format; these tests cover the cluster branch, which the
integration suite runs only with --run-cluster-tests and CI does not run.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.cluster import RedisCluster
from redis.commands.search import AsyncSearch, Search

from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import CountQuery, FilterQuery
from redisvl.query.filter import FilterExpression
from redisvl.schema import IndexSchema

INDEX_NAME = "my_index"

# An FT.SEARCH reply for one document, as a RESP3 client returns it.
RESP3_REPLY = {
    "attributes": [],
    "format": "STRING",
    "results": [{"id": "test:1", "extra_attributes": {"t": "foo"}, "values": []}],
    "total_results": 1,
    "warning": [],
}


def _resp3_cluster_index(index_cls, client_cls, search_cls):
    """Build an index on a RESP3 cluster client whose FT.SEARCH returns RESP3_REPLY.

    The client is mocked, but ft() returns a real Search or AsyncSearch, so the
    reply goes through cluster_search() and redis-py's own parsers.
    """
    schema = IndexSchema.from_dict(
        {
            "index": {"name": INDEX_NAME, "prefix": "test"},
            "fields": [{"name": "t", "type": "tag"}],
        }
    )
    client = MagicMock(spec=client_cls)
    client.nodes_manager = MagicMock(connection_kwargs={"protocol": 3})
    client.get_default_node.return_value = MagicMock()
    client.execute_command.return_value = RESP3_REPLY
    client.ft.return_value = search_cls(client, index_name=INDEX_NAME)
    return index_cls(schema=schema, redis_client=client)


def test_cluster_query_on_resp3():
    index = _resp3_cluster_index(SearchIndex, RedisCluster, Search)

    assert index.query(FilterQuery(filter_expression="@t:{foo}")) == [
        {"id": "test:1", "t": "foo"}
    ]
    assert index.query(CountQuery(FilterExpression("*"))) == 1


@pytest.mark.asyncio
async def test_async_cluster_query_on_resp3():
    index = _resp3_cluster_index(AsyncSearchIndex, AsyncRedisCluster, AsyncSearch)

    assert await index.query(FilterQuery(filter_expression="@t:{foo}")) == [
        {"id": "test:1", "t": "foo"}
    ]
    assert await index.query(CountQuery(FilterExpression("*"))) == 1


def test_cluster_search_never_decodes_on_resp3():
    from redis.client import NEVER_DECODE

    index = _resp3_cluster_index(SearchIndex, RedisCluster, Search)
    index.query(FilterQuery(filter_expression="@t:{foo}"))

    kwargs = index._redis_client.execute_command.call_args.kwargs
    assert kwargs.get(NEVER_DECODE) is True


@pytest.mark.asyncio
async def test_async_cluster_search_never_decodes_on_resp3():
    from redis.client import NEVER_DECODE

    index = _resp3_cluster_index(AsyncSearchIndex, AsyncRedisCluster, AsyncSearch)
    client = await index._get_client()
    await index.query(FilterQuery(filter_expression="@t:{foo}"))

    kwargs = client.execute_command.call_args.kwargs
    assert kwargs.get(NEVER_DECODE) is True


def _resp3_standalone_index(index_cls, client_cls, search_cls, pipe):
    """Build an index on a RESP3 standalone client whose pipeline is `pipe`."""
    schema = IndexSchema.from_dict(
        {
            "index": {"name": INDEX_NAME, "prefix": "test"},
            "fields": [{"name": "t", "type": "tag"}],
        }
    )
    client = MagicMock(spec=client_cls)
    client.connection_pool = MagicMock(connection_kwargs={"protocol": 3})
    client.ft.return_value = search_cls(client, index_name=INDEX_NAME)
    client.pipeline.return_value = pipe
    return index_cls(schema=schema, redis_client=client)


def test_batch_search_never_decodes_on_resp3():
    from redis import Redis
    from redis.client import NEVER_DECODE

    pipe = MagicMock()
    pipe.__enter__.return_value = pipe
    pipe.execute.return_value = [RESP3_REPLY]
    index = _resp3_standalone_index(SearchIndex, Redis, Search, pipe)

    index.batch_search(["@t:{foo}"])

    assert pipe.execute_command.call_args.args[0] == "FT.SEARCH"
    assert pipe.execute_command.call_args.kwargs.get(NEVER_DECODE) is True


@pytest.mark.asyncio
async def test_async_batch_search_never_decodes_on_resp3():
    from redis.asyncio import Redis as AsyncRedis
    from redis.client import NEVER_DECODE

    pipe = MagicMock()
    pipe.__aenter__ = AsyncMock(return_value=pipe)
    pipe.__aexit__ = AsyncMock(return_value=False)
    pipe.execute = AsyncMock(return_value=[RESP3_REPLY])
    index = _resp3_standalone_index(AsyncSearchIndex, AsyncRedis, AsyncSearch, pipe)

    await index.batch_search(["@t:{foo}"])

    assert pipe.execute_command.call_args.args[0] == "FT.SEARCH"
    assert pipe.execute_command.call_args.kwargs.get(NEVER_DECODE) is True
