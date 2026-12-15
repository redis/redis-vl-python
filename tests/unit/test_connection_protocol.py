import warnings
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from redisvl.redis.connection import (
    RedisConnectionFactory,
    is_version_gte,
    make_lib_name,
)
from redisvl.utils.utils import assert_no_warnings


def _handshake_name(kwargs):
    """The LIB-NAME a connection built from these kwargs sends on connect.

    redis-py 7.2+ takes a DriverInfo, so lib_name must not be passed there
    (8.1 deprecates it); older redis-py only has lib_name.
    """
    if "driver_info" in kwargs:
        assert "lib_name" not in kwargs
        return kwargs["driver_info"].formatted_name
    return kwargs["lib_name"]


def test_sync_connection_defaults_to_resp2():
    client = MagicMock()

    with patch(
        "redisvl.redis.connection.Redis.from_url", return_value=client
    ) as from_url:
        RedisConnectionFactory.get_redis_connection("redis://localhost:6379")

    from_url.assert_called_once_with("redis://localhost:6379", protocol=2)


def test_sync_connection_preserves_explicit_protocol():
    client = MagicMock()

    with patch(
        "redisvl.redis.connection.Redis.from_url", return_value=client
    ) as from_url:
        RedisConnectionFactory.get_redis_connection(
            "redis://localhost:6379", protocol=3
        )

    from_url.assert_called_once_with("redis://localhost:6379", protocol=3)


def test_sync_cluster_connection_defaults_to_resp2():
    with patch("redisvl.redis.connection.RedisCluster.from_url") as from_url:
        RedisConnectionFactory.get_redis_cluster_connection("redis://localhost:6379")

    from_url.assert_called_once_with("redis://localhost:6379", protocol=2)


def test_sync_cluster_connection_preserves_explicit_protocol():
    with patch("redisvl.redis.connection.RedisCluster.from_url") as from_url:
        RedisConnectionFactory.get_redis_cluster_connection(
            "redis://localhost:6379", protocol=3
        )

    from_url.assert_called_once_with("redis://localhost:6379", protocol=3)


@pytest.mark.asyncio
async def test_async_connection_defaults_to_resp2():
    client = AsyncMock()

    with patch(
        "redisvl.redis.connection.AsyncRedis.from_url", return_value=client
    ) as from_url:
        await RedisConnectionFactory._get_aredis_connection("redis://localhost:6379")

    from_url.assert_called_once()
    assert from_url.call_args.args == ("redis://localhost:6379",)
    assert from_url.call_args.kwargs["protocol"] == 2


@pytest.mark.asyncio
async def test_async_connection_preserves_explicit_protocol():
    client = AsyncMock()

    with patch(
        "redisvl.redis.connection.AsyncRedis.from_url", return_value=client
    ) as from_url:
        await RedisConnectionFactory._get_aredis_connection(
            "redis://localhost:6379", protocol=3
        )

    from_url.assert_called_once()
    assert from_url.call_args.args == ("redis://localhost:6379",)
    assert from_url.call_args.kwargs["protocol"] == 3


def test_deprecated_async_connection_defaults_to_resp2():
    with (
        pytest.warns(DeprecationWarning),
        patch("redisvl.redis.connection.AsyncRedis.from_url") as from_url,
    ):
        RedisConnectionFactory.get_async_redis_connection("redis://localhost:6379")

    from_url.assert_called_once()
    assert from_url.call_args.args == ("redis://localhost:6379",)
    assert from_url.call_args.kwargs["protocol"] == 2


def test_deprecated_async_connection_preserves_explicit_protocol():
    with (
        pytest.warns(DeprecationWarning),
        patch("redisvl.redis.connection.AsyncRedis.from_url") as from_url,
    ):
        RedisConnectionFactory.get_async_redis_connection(
            "redis://localhost:6379", protocol=3
        )

    from_url.assert_called_once()
    assert from_url.call_args.args == ("redis://localhost:6379",)
    assert from_url.call_args.kwargs["protocol"] == 3


def test_async_cluster_connection_defaults_to_resp2():
    with patch("redisvl.redis.connection.AsyncRedisCluster.from_url") as from_url:
        RedisConnectionFactory.get_async_redis_cluster_connection(
            "redis://localhost:6379"
        )

    from_url.assert_called_once_with("redis://localhost:6379", protocol=2)


def test_async_cluster_connection_preserves_explicit_protocol():
    with patch("redisvl.redis.connection.AsyncRedisCluster.from_url") as from_url:
        RedisConnectionFactory.get_async_redis_cluster_connection(
            "redis://localhost:6379", protocol=3
        )

    from_url.assert_called_once_with("redis://localhost:6379", protocol=3)


@pytest.mark.asyncio
async def test_aredis_connection_emits_no_warning_on_the_modern_spelling():
    """The main async factory must stay warning-free.

    Carried over from the deleted url-deprecation tests, and load-bearing:
    BaseCache builds its async client through this factory specifically to
    avoid warning users about an API they never called.
    """
    with patch(
        "redisvl.redis.connection.AsyncRedis.from_url", return_value=AsyncMock()
    ):
        with assert_no_warnings():
            await RedisConnectionFactory._get_aredis_connection(
                redis_url="redis://localhost:6379"
            )


@pytest.mark.parametrize(
    "factory",
    [
        RedisConnectionFactory.get_redis_connection,
        RedisConnectionFactory.get_async_redis_connection,
        RedisConnectionFactory.build_async_redis_client,
        RedisConnectionFactory.get_redis_cluster_connection,
        RedisConnectionFactory.get_async_redis_cluster_connection,
    ],
    ids=["sync", "async", "async-build", "sync-cluster", "async-cluster"],
)
def test_factories_reject_the_removed_url_keyword(factory):
    """url= now names its replacement instead of failing obscurely.

    Left unguarded it reaches is_cluster_url or from_url, both of which take
    url positionally, and raises "got multiple values for argument 'url'" --
    an error naming neither RedisVL nor the rename.

    A Redis URL routinely embeds a password, so this also pins that the
    message names the keyword without echoing the value.
    """
    with warnings.catch_warnings():
        # Rejected before get_async_redis_connection's notice, so a stale
        # keyword raises without also warning.
        warnings.simplefilter("error")
        with pytest.raises(TypeError) as excinfo:
            factory(url="redis://user:s3cr3t-do-not-log@x:6379")

    message = str(excinfo.value)
    assert "url" in message and "redis_url" in message
    assert "s3cr3t-do-not-log" not in message


@pytest.mark.asyncio
async def test_private_async_factory_rejects_the_removed_url_keyword():
    """The guard on the factory every internal async path actually uses.

    AsyncSearchIndex and BaseCache both build their client through this one,
    so a regression here is the one that would reach users.
    """
    with pytest.raises(TypeError) as excinfo:
        await RedisConnectionFactory._get_aredis_connection(url="redis://x:6379")

    assert "redis_url" in str(excinfo.value)


def test_get_async_redis_connection_still_warns_about_becoming_async():
    """The signature-change notice is this function's only user-facing signal.

    Its previous assertion went out with the url-deprecation tests, so the
    warn() could have been deleted or reworded with the suite still green.
    """
    with patch(
        "redisvl.redis.connection.AsyncRedis.from_url", return_value=MagicMock()
    ):
        with pytest.warns(DeprecationWarning, match="will become a coroutine"):
            RedisConnectionFactory.get_async_redis_connection(
                redis_url="redis://localhost:6379"
            )


@pytest.mark.parametrize(
    "url, extra_kwargs, expected_url",
    [
        ("redis://h1:7001,h2:7002", {}, "redis://h1:7001,h2:7002"),
        (
            "redis://h1:7001?cluster=true&db=0",
            {"cluster": True},
            "redis://h1:7001?db=0",
        ),
    ],
    ids=["comma-in-host-list", "cluster-flag-stripped-other-params-kept"],
)
def test_build_async_redis_client_routes_cluster_urls_to_the_cluster_client(
    url, extra_kwargs, expected_url
):
    with (
        patch("redisvl.redis.connection.AsyncRedisCluster.from_url") as cluster,
        patch("redisvl.redis.connection.AsyncRedis.from_url") as standalone,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        RedisConnectionFactory.build_async_redis_client(url, **extra_kwargs)

    standalone.assert_not_called()
    cluster.assert_called_once()
    assert cluster.call_args.args == (expected_url,)
    assert cluster.call_args.kwargs["protocol"] == 2


def test_build_async_redis_client_requires_a_url_or_env_var(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    with pytest.raises(ValueError):
        RedisConnectionFactory.build_async_redis_client()


def test_build_async_redis_client_sends_lib_name_through_the_handshake():
    """Every connection reports the wrapper, and redis-py 8.1+ does not warn.

    lib_name becomes the composed RedisVL name, passed as a DriverInfo where
    redis-py has one rather than as its deprecated lib_name keyword.
    """
    with patch("redisvl.redis.connection.AsyncRedis.from_url") as from_url:
        RedisConnectionFactory.build_async_redis_client(
            "redis://localhost:6379", lib_name="mylib_v1.0"
        )

    assert _handshake_name(from_url.call_args.kwargs) == make_lib_name("mylib_v1.0")


def test_get_async_redis_connection_warning_names_the_replacement():
    """Attributed to the caller, and tells them how to stay synchronous."""
    with (
        patch("redisvl.redis.connection.AsyncRedis.from_url"),
        pytest.warns(DeprecationWarning) as record,
    ):
        RedisConnectionFactory.get_async_redis_connection("redis://localhost:6379")

    assert "RedisConnectionFactory.build_async_redis_client" in str(record[0].message)
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "url, extra_kwargs, expected_class",
    [
        ("redis://localhost:6379", {}, "AsyncRedis"),
        ("redis://localhost:7001", {"cluster": True}, "AsyncRedisCluster"),
        ("redis+sentinel://localhost:26379/mymaster", {}, "AsyncRedis"),
    ],
    ids=["standalone", "cluster-keyword", "sentinel"],
)
def test_build_async_redis_client_constructs_every_client_kind_unmocked(
    url, extra_kwargs, expected_class
):
    """Real constructors, no server: each client class accepts the identity
    keyword it is given on the installed redis-py.

    redis-py 7.2-7.4 take driver_info on AsyncRedis and on connections but
    not on AsyncRedisCluster, so a single choice for all of them breaks one.
    """
    from redis.asyncio import Redis as AsyncRedis
    from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster

    classes = {"AsyncRedis": AsyncRedis, "AsyncRedisCluster": AsyncRedisCluster}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client = RedisConnectionFactory.build_async_redis_client(
            url, lib_name="mylib_v1.0", **extra_kwargs
        )

    assert isinstance(client, classes[expected_class])
    if isinstance(client, AsyncRedis):
        assert _handshake_name(
            client.connection_pool.connection_kwargs
        ) == make_lib_name("mylib_v1.0")


_AS_REDIS_PY_DOES = object()


def _sent_lib_version(connection_kwargs_or_connection):
    """The LIB-VER a connection will send, on any supported redis-py."""
    obj = connection_kwargs_or_connection
    get = obj.get if isinstance(obj, dict) else lambda k, d=None: getattr(obj, k, d)
    driver_info = get("driver_info")
    if driver_info is not None:
        return driver_info.lib_version
    return get("lib_version")


@pytest.mark.parametrize(
    "url, extra_kwargs, expected",
    [
        ("redis://localhost:6379", {"lib_version": "custom"}, "custom"),
        # redis-py 8.1 sends no LIB-VER for None; 7.2-7.4 send their own.
        ("redis://localhost:6379", {"lib_version": None}, _AS_REDIS_PY_DOES),
        (
            "redis://localhost:6379?lib_version=from-url",
            {"lib_version": "kw"},
            "from-url",
        ),
        (
            "redis+sentinel://localhost:26379/mymaster",
            {"lib_version": "custom"},
            "custom",
        ),
        (
            "redis://localhost:7001",
            {"cluster": True, "lib_version": "custom"},
            "custom",
        ),
    ],
    ids=["keyword", "none", "url-wins", "sentinel", "cluster"],
)
def test_an_explicit_lib_version_survives_the_handshake_identity(
    url, extra_kwargs, expected
):
    """The composed name must not replace the caller's lib_version: a
    generated DriverInfo would otherwise send redis-py's own version."""
    with warnings.catch_warnings():
        # redis-py 8.1 deprecates the lib_version keyword itself.
        warnings.simplefilter("ignore", DeprecationWarning)
        client = RedisConnectionFactory.build_async_redis_client(
            url, lib_name="mylib_v1.0", **extra_kwargs
        )
        pool = getattr(client, "connection_pool", None)
        target = pool.make_connection() if pool else client.connection_kwargs
        if expected is _AS_REDIS_PY_DOES:
            from redis.asyncio import Redis as AsyncRedis

            plain = AsyncRedis.from_url(url, **extra_kwargs)
            expected = _sent_lib_version(plain.connection_pool.make_connection())

    assert _sent_lib_version(target) == expected


@pytest.mark.parametrize(
    "url, extra_kwargs, wrapper",
    [
        ("redis://localhost:6379?lib_name=mylib_v1.0", {}, "mylib_v1.0"),
        ("redis://localhost:6379?lib_name=url_v1&db=0", {"lib_name": "kw"}, "url_v1"),
        ("redis://localhost:7001?cluster=true&lib_name=mylib_v1.0", {}, "mylib_v1.0"),
    ],
    ids=["url-only", "url-wins", "cluster"],
)
def test_a_lib_name_in_the_url_names_the_wrapper(url, extra_kwargs, wrapper):
    """from_url lets the URL win, so its lib_name goes into the composed name,
    and is not also sent raw (or flagged as deprecated) by redis-py."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client = RedisConnectionFactory.build_async_redis_client(url, **extra_kwargs)

    pool = getattr(client, "connection_pool", None)
    kwargs = pool.connection_kwargs if pool else client.connection_kwargs
    assert _handshake_name(kwargs) == make_lib_name(wrapper)


@pytest.mark.parametrize(
    "version1, version2, expected",
    [
        ("8.2.0", "8.2.0", True),
        ("8.2.1", "8.2.0", True),
        ("8.2.0", "8.2.1", False),
        ("8.10.0", "8.2.0", True),
        ("7.4.0", "8.2.0", False),
        ("8.2", "8.2.0", True),
        ("8.2.0", "8.2", True),
        ("8.2", "8.2.1", False),
        ("8.2.0.1", "8.2.0", True),
    ],
)
def test_is_version_gte(version1, version2, expected):
    assert is_version_gte(version1, version2) is expected
