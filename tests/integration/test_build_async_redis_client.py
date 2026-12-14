"""Integration tests for RedisConnectionFactory.build_async_redis_client.

It is the synchronous, non-warning way to get an async client from a URL, for
callers such as synchronous constructors that cannot await. These tests run
against a real Redis and pin the contract it shares with the other async
factories: RESP2 by default, the REDIS_URL fallback, stripping of the
``cluster`` parameter, and the TypeError for removed keywords.
"""

import asyncio
import warnings

import pytest
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster

from redisvl.redis.connection import RedisConnectionFactory
from redisvl.version import __version__

# Every test here builds through the non-warning path, so any
# DeprecationWarning -- at build time or when a connection first opens --
# is a failure.
pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")


def _build_without_warnings(*args, **kwargs):
    """Build a client, failing if any warning at all is emitted."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return RedisConnectionFactory.build_async_redis_client(*args, **kwargs)


async def _resp_version(client) -> str:
    info = await client.client_info()
    return str(info["resp"])


async def test_client_works_against_redis_and_emits_no_warning(redis_url):
    client = _build_without_warnings(redis_url)
    try:
        assert isinstance(client, AsyncRedis)
        await client.set("build_async_redis_client:roundtrip", "value")
        assert await client.get("build_async_redis_client:roundtrip") == b"value"
    finally:
        await client.delete("build_async_redis_client:roundtrip")
        await client.aclose()


async def test_client_speaks_resp2_by_default(redis_url):
    client = _build_without_warnings(redis_url)
    try:
        assert await _resp_version(client) == "2"
    finally:
        await client.aclose()


async def test_explicit_protocol_is_honoured(redis_url):
    client = _build_without_warnings(redis_url, protocol=3)
    try:
        assert await _resp_version(client) == "3"
    finally:
        await client.aclose()


async def test_falls_back_to_redis_url_env_var(redis_url, monkeypatch):
    monkeypatch.setenv("REDIS_URL", redis_url)
    client = _build_without_warnings()
    try:
        assert await client.ping()
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "url_suffix, extra_kwargs",
    [("?cluster=false", {}), ("", {"cluster": False})],
    ids=["cluster-in-url", "cluster-keyword"],
)
async def test_cluster_parameter_is_stripped_for_a_standalone_server(
    redis_url, url_suffix, extra_kwargs
):
    """Neither async client accepts 'cluster'; left in, connecting fails."""
    client = _build_without_warnings(f"{redis_url}{url_suffix}", **extra_kwargs)
    try:
        assert isinstance(client, AsyncRedis)
        assert await client.ping()
    finally:
        await client.aclose()


def test_client_can_be_built_where_no_event_loop_is_running(redis_url):
    """The case it exists for: a synchronous constructor, used later in a loop."""

    class Wrapper:
        def __init__(self, url: str) -> None:
            self.client = _build_without_warnings(url)

    wrapper = Wrapper(redis_url)

    async def use() -> bool:
        try:
            return await wrapper.client.ping()
        finally:
            await wrapper.client.aclose()

    assert asyncio.run(use())


async def test_lib_name_keyword_reaches_the_server_without_a_warning(redis_url):
    """redis-py 8.1+ warns when a connection is opened with lib_name.

    The builder sends the wrapper's name through the connection handshake
    instead, so the server sees it and nothing warns.
    """
    client = _build_without_warnings(redis_url, lib_name="mylib_v1.0")
    try:
        info = await client.client_info()
        assert info["lib-name"] == f"redis-py(redisvl_v{__version__};mylib_v1.0)"
    finally:
        await client.aclose()


@pytest.mark.requires_cluster
async def test_cluster_url_gives_a_cluster_client(redis_cluster_url):
    client = _build_without_warnings(f"{redis_cluster_url}?cluster=true")
    try:
        assert isinstance(client, AsyncRedisCluster)
        assert await client.ping()
    finally:
        await client.aclose()


async def _lib_names_of_concurrent_connections(client, n: int = 4) -> list[dict]:
    """Run n CLIENT INFO calls at once, so the pool opens several connections."""
    return list(await asyncio.gather(*(client.client_info() for _ in range(n))))


@pytest.mark.parametrize(
    "lib_name, expected_suffix",
    [(None, ""), ("mylib_v1.0", ";mylib_v1.0")],
    ids=["no-wrapper", "wrapper"],
)
async def test_every_pooled_connection_reports_redisvl_and_the_wrapper(
    redis_url, lib_name, expected_suffix
):
    """CLIENT SETINFO after the fact labels one connection; the handshake
    labels all of them, including those opened by pool growth or reconnects."""
    expected = f"redis-py(redisvl_v{__version__}{expected_suffix})"
    kwargs = {"lib_name": lib_name} if lib_name else {}
    client = _build_without_warnings(redis_url, **kwargs)
    try:
        infos = await _lib_names_of_concurrent_connections(client)
        assert len({info["id"] for info in infos}) > 1, "pool did not grow"
        assert [info["lib-name"] for info in infos] == [expected] * len(infos)

        await client.connection_pool.disconnect()

        infos = await _lib_names_of_concurrent_connections(client)
        assert [info["lib-name"] for info in infos] == [expected] * len(infos)
    finally:
        await client.aclose()


async def test_async_search_index_connections_keep_the_wrapper_name(redis_url):
    """AsyncSearchIndex builds through _get_aredis_connection, which delegates
    to the builder, so its pooled connections must carry the wrapper too."""
    from redisvl.index import AsyncSearchIndex

    index = AsyncSearchIndex.from_dict(
        {
            "index": {"name": "build_async_lib_name", "prefix": "build_async_lib"},
            "fields": [{"name": "tag", "type": "tag"}],
        },
        redis_url=redis_url,
        lib_name="mylib_v1.0",
    )
    expected = f"redis-py(redisvl_v{__version__};mylib_v1.0)"
    try:
        client = await index._get_client()
        infos = await _lib_names_of_concurrent_connections(client)
        assert [info["lib-name"] for info in infos] == [expected] * len(infos)

        await client.connection_pool.disconnect()

        infos = await _lib_names_of_concurrent_connections(client)
        assert [info["lib-name"] for info in infos] == [expected] * len(infos)
    finally:
        await index.disconnect()


def test_caller_supplied_driver_info_is_respected(redis_url):
    driver_info_module = pytest.importorskip("redis.driver_info")
    info = driver_info_module.DriverInfo(name="custom-name")

    client = _build_without_warnings(redis_url, driver_info=info, lib_name="ignored")

    async def lib_name() -> str:
        try:
            return (await client.client_info())["lib-name"]
        finally:
            await client.aclose()

    assert asyncio.run(lib_name()) == "custom-name"


@pytest.mark.parametrize(
    "url_suffix, extra_kwargs, expected",
    [
        ("", {"lib_version": "custom"}, "custom"),
        ("?lib_version=from-url", {"lib_version": "kw"}, "from-url"),
    ],
    ids=["keyword", "url-wins"],
)
async def test_an_explicit_lib_version_reaches_every_connection(
    redis_url, url_suffix, extra_kwargs, expected
):
    """The handshake identity carries the caller's lib_version rather than
    redis-py's own. (redis-py 8.1 deprecates the lib_version keyword itself.)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client = RedisConnectionFactory.build_async_redis_client(
            f"{redis_url}{url_suffix}", lib_name="mylib_v1.0", **extra_kwargs
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            infos = await _lib_names_of_concurrent_connections(client)
        assert [info["lib-ver"] for info in infos] == [expected] * len(infos)
        assert {info["lib-name"] for info in infos} == {
            f"redis-py(redisvl_v{__version__};mylib_v1.0)"
        }
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "build",
    ["builder", "awaited-factory"],
)
async def test_a_lib_name_in_the_url_reaches_every_connection(redis_url, build):
    """A wrapper named in the URL is reported, composed, on every connection,
    including the one the awaited factory labels with CLIENT SETINFO."""
    url = f"{redis_url}?lib_name=mylib_v1.0"
    if build == "builder":
        client = _build_without_warnings(url, lib_name="ignored")
    else:
        client = await RedisConnectionFactory._get_aredis_connection(
            url, lib_name="ignored"
        )
    expected = f"redis-py(redisvl_v{__version__};mylib_v1.0)"
    try:
        infos = await _lib_names_of_concurrent_connections(client)
        assert [info["lib-name"] for info in infos] == [expected] * len(infos)
    finally:
        await client.aclose()
