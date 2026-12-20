"""Tests for Redis Sentinel URL connection handling.

This module tests the RedisConnectionFactory's ability to create Redis clients
from Sentinel URLs (redis+sentinel://...). It verifies:

1. Correct Sentinel class selection (AsyncSentinel for async, Sentinel for sync)
2. URL parsing (hosts, ports, service name, database, authentication)
3. Proper kwargs passthrough to Sentinel and master_for()
4. Error handling for connection failures

These tests use mocking to avoid requiring a real Sentinel deployment.

Related: GitHub Issue #465 - Async Sentinel connections were incorrectly using
the sync SentinelConnectionPool, causing runtime failures.
"""

from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import pytest
from redis.exceptions import ConnectionError

from redisvl.redis.connection import RedisConnectionFactory, make_lib_name


@pytest.mark.parametrize(
    "hosts, expected",
    [
        ("localhost:26380", [("localhost", 26380)]),
        ("127.0.0.1,host2:26380", [("127.0.0.1", 26379), ("host2", 26380)]),
        ("[::1]:26380", [("::1", 26380)]),
        ("[2001:db8::1]", [("2001:db8::1", 26379)]),
        (
            "[2001:db8::1]:26380,[::1]:26381",
            [("2001:db8::1", 26380), ("::1", 26381)],
        ),
        ("host1:26380,[::1]", [("host1", 26380), ("::1", 26379)]),
        ("[::1],127.0.0.1:26380", [("::1", 26379), ("127.0.0.1", 26380)]),
        ("host1,[::1]:0", [("host1", 26379), ("::1", 0)]),
        ("[fe80::1%25lo0]", [("fe80::1%lo0", 26379)]),
        ("[fe80::1%lo0]", [("fe80::1%lo0", 26379)]),
    ],
)
def test_parse_sentinel_hosts(hosts, expected):
    assert RedisConnectionFactory._parse_sentinel_url(
        f"redis+sentinel://{hosts}/service/2"
    ) == (expected, "service", "2", None, None)


def test_sentinel_query_and_fragment_do_not_become_hosts_or_path():
    assert RedisConnectionFactory._parse_sentinel_url(
        "redis+sentinel://host1,[::1]?ignored=/wrong/9#x@other"
    ) == ([("host1", 26379), ("::1", 26379)], "mymaster", None, None, None)


@pytest.mark.parametrize(
    "hosts",
    [
        "[::1",
        "host1,[::1",
        "[::1]suffix:26380",
        "[::1]:not-a-port",
        "[::1]:65536",
        "[::1]:-1",
        "[::1]:",
        "::1",
        "host1,",
        ",host1",
        ":26379",
        "",
    ],
)
def test_parse_invalid_sentinel_hosts(hosts):
    with pytest.raises(ValueError):
        RedisConnectionFactory._parse_sentinel_url(f"redis+sentinel://{hosts}/mymaster")


@pytest.mark.parametrize("factory", ["sync", "async", "legacy_async"])
async def test_sentinel_ipv6_factory_preserves_url_components(factory):
    username, password = "user@name", "pass:,/#?word"
    sentinel_url = (
        f"redis+sentinel://{quote(username, safe='')}:"
        f"{quote(password, safe='')}@host1:26380,[::1]/service/2"
    )
    target = "Sentinel" if factory == "sync" else "AsyncSentinel"
    client = MagicMock() if factory == "sync" else AsyncMock()
    with patch(f"redisvl.redis.connection.{target}") as sentinel:
        sentinel.return_value.master_for.return_value = client
        if factory == "sync":
            result = RedisConnectionFactory.get_redis_connection(sentinel_url)
        elif factory == "async":
            result = await RedisConnectionFactory._get_aredis_connection(sentinel_url)
        else:
            with pytest.warns(DeprecationWarning):
                result = RedisConnectionFactory.get_async_redis_connection(sentinel_url)

        assert result is client
        assert sentinel.call_args.args[0] == [("host1", 26380), ("::1", 26379)]
        assert sentinel.call_args.kwargs["sentinel_kwargs"] == {
            "username": username,
            "password": password,
        }
        master_call = sentinel.return_value.master_for.call_args
        assert master_call.args == ("service",)
        assert master_call.kwargs["db"] == "2"
        assert master_call.kwargs["username"] == username
        assert master_call.kwargs["password"] == password
        assert master_call.kwargs["protocol"] == 2


@pytest.mark.parametrize("use_async", [False, True])
def test_sentinel_url_connection(use_async):
    sentinel_url = (
        "redis+sentinel://username:password@host1:26379,host2:26380/mymaster/0"
    )

    # Use appropriate Sentinel class based on sync/async
    sentinel_patch_target = (
        "redisvl.redis.connection.AsyncSentinel"
        if use_async
        else "redisvl.redis.connection.Sentinel"
    )

    with patch(sentinel_patch_target) as mock_sentinel:
        mock_master = MagicMock()
        mock_sentinel.return_value.master_for.return_value = mock_master

        if use_async:
            with pytest.warns(DeprecationWarning):
                client = RedisConnectionFactory.get_async_redis_connection(sentinel_url)
        else:
            client = RedisConnectionFactory.get_redis_connection(sentinel_url)

        mock_sentinel.assert_called_once()
        call_args = mock_sentinel.call_args
        assert call_args[0][0] == [("host1", 26379), ("host2", 26380)]
        assert call_args[1]["sentinel_kwargs"] == {
            "username": "username",
            "password": "password",
        }

        mock_sentinel.return_value.master_for.assert_called_once()
        master_for_args = mock_sentinel.return_value.master_for.call_args
        assert master_for_args[0][0] == "mymaster"
        assert master_for_args[1]["db"] == "0"

        assert client == mock_master


@pytest.mark.parametrize("use_async", [False, True])
def test_sentinel_url_connection_no_auth_no_db(use_async):
    sentinel_url = "redis+sentinel://host1:26379,host2:26380/mymaster"

    # Use appropriate Sentinel class based on sync/async
    sentinel_patch_target = (
        "redisvl.redis.connection.AsyncSentinel"
        if use_async
        else "redisvl.redis.connection.Sentinel"
    )

    with patch(sentinel_patch_target) as mock_sentinel:
        mock_master = MagicMock()
        mock_sentinel.return_value.master_for.return_value = mock_master

        if use_async:
            with pytest.warns(DeprecationWarning):
                client = RedisConnectionFactory.get_async_redis_connection(sentinel_url)
        else:
            client = RedisConnectionFactory.get_redis_connection(sentinel_url)

        mock_sentinel.assert_called_once()
        call_args = mock_sentinel.call_args
        assert call_args[0][0] == [("host1", 26379), ("host2", 26380)]
        assert (
            "sentinel_kwargs" not in call_args[1]
            or call_args[1]["sentinel_kwargs"] == {}
        )

        mock_sentinel.return_value.master_for.assert_called_once()
        master_for_args = mock_sentinel.return_value.master_for.call_args
        assert master_for_args[0][0] == "mymaster"
        assert "db" not in master_for_args[1]

        assert client == mock_master


@pytest.mark.parametrize("use_async", [False, True])
def test_sentinel_url_connection_error(use_async):
    sentinel_url = "redis+sentinel://host1:26379,host2:26380/mymaster"

    # Use appropriate Sentinel class based on sync/async
    sentinel_patch_target = (
        "redisvl.redis.connection.AsyncSentinel"
        if use_async
        else "redisvl.redis.connection.Sentinel"
    )

    with patch(sentinel_patch_target) as mock_sentinel:
        mock_sentinel.return_value.master_for.side_effect = ConnectionError(
            "Test connection error"
        )

        with pytest.raises(ConnectionError):
            if use_async:
                with pytest.warns(DeprecationWarning):
                    RedisConnectionFactory.get_async_redis_connection(sentinel_url)
            else:
                RedisConnectionFactory.get_redis_connection(sentinel_url)

        mock_sentinel.assert_called_once()


def test_async_sentinel_uses_async_sentinel_class():
    """Test that async connections use AsyncSentinel (fix for issue #465)."""
    sentinel_url = "redis+sentinel://host1:26379/mymaster"

    # Track which Sentinel class is called
    sync_sentinel_called = False
    async_sentinel_called = False

    def track_sync_sentinel(*args, **kwargs):
        nonlocal sync_sentinel_called
        sync_sentinel_called = True
        mock = MagicMock()
        mock.master_for.return_value = MagicMock()
        return mock

    def track_async_sentinel(*args, **kwargs):
        nonlocal async_sentinel_called
        async_sentinel_called = True
        mock = MagicMock()
        mock.master_for.return_value = MagicMock()
        return mock

    with (
        patch("redisvl.redis.connection.Sentinel", side_effect=track_sync_sentinel),
        patch(
            "redisvl.redis.connection.AsyncSentinel", side_effect=track_async_sentinel
        ),
    ):
        with pytest.warns(DeprecationWarning):
            RedisConnectionFactory.get_async_redis_connection(sentinel_url)

    # Verify AsyncSentinel was called, not sync Sentinel
    assert async_sentinel_called, "AsyncSentinel should be called for async connections"
    assert (
        not sync_sentinel_called
    ), "Sync Sentinel should NOT be called for async connections"


def test_sync_sentinel_uses_sync_sentinel_class():
    """Test that sync connections use sync Sentinel."""
    sentinel_url = "redis+sentinel://host1:26379/mymaster"

    # Track which Sentinel class is called
    sync_sentinel_called = False
    async_sentinel_called = False

    def track_sync_sentinel(*args, **kwargs):
        nonlocal sync_sentinel_called
        sync_sentinel_called = True
        mock = MagicMock()
        mock.master_for.return_value = MagicMock()
        return mock

    def track_async_sentinel(*args, **kwargs):
        nonlocal async_sentinel_called
        async_sentinel_called = True
        mock = MagicMock()
        mock.master_for.return_value = MagicMock()
        return mock

    with (
        patch("redisvl.redis.connection.Sentinel", side_effect=track_sync_sentinel),
        patch(
            "redisvl.redis.connection.AsyncSentinel", side_effect=track_async_sentinel
        ),
    ):
        RedisConnectionFactory.get_redis_connection(sentinel_url)

    # Verify sync Sentinel was called, not AsyncSentinel
    assert sync_sentinel_called, "Sync Sentinel should be called for sync connections"
    assert (
        not async_sentinel_called
    ), "AsyncSentinel should NOT be called for sync connections"


# =============================================================================
# Additional Edge Case Tests for Sentinel URL Parsing
# =============================================================================


class TestSentinelUrlParsingEdgeCases:
    """Tests for Sentinel URL parsing edge cases not covered by main tests."""

    def test_sentinel_url_default_port_when_not_specified(self):
        """Verify default port 26379 is used when port is omitted."""
        sentinel_url = "redis+sentinel://host1/mymaster"

        with patch("redisvl.redis.connection.Sentinel") as mock_sentinel:
            mock_sentinel.return_value.master_for.return_value = MagicMock()
            RedisConnectionFactory.get_redis_connection(sentinel_url)

            call_args = mock_sentinel.call_args
            assert call_args[0][0] == [("host1", 26379)]

    def test_sentinel_url_default_service_name_when_path_empty(self):
        """Verify default service name 'mymaster' when path is empty."""
        sentinel_url = "redis+sentinel://host1:26379"

        with patch("redisvl.redis.connection.Sentinel") as mock_sentinel:
            mock_sentinel.return_value.master_for.return_value = MagicMock()
            RedisConnectionFactory.get_redis_connection(sentinel_url)

            master_for_args = mock_sentinel.return_value.master_for.call_args
            assert master_for_args[0][0] == "mymaster"

    def test_sentinel_url_password_only_auth(self):
        """Verify password-only auth works (empty username)."""
        sentinel_url = "redis+sentinel://:secretpass@host1:26379/mymaster"

        with patch("redisvl.redis.connection.Sentinel") as mock_sentinel:
            mock_sentinel.return_value.master_for.return_value = MagicMock()
            RedisConnectionFactory.get_redis_connection(sentinel_url)

            call_kwargs = mock_sentinel.call_args[1]
            assert call_kwargs["sentinel_kwargs"]["password"] == "secretpass"
            assert call_kwargs["password"] == "secretpass"

    def test_sentinel_custom_kwargs_passed_to_master_for(self):
        """Verify custom kwargs are passed through to master_for call."""
        sentinel_url = "redis+sentinel://host1:26379/mymaster"

        with patch("redisvl.redis.connection.AsyncSentinel") as mock_async_sentinel:
            mock_async_sentinel.return_value.master_for.return_value = MagicMock()

            with pytest.warns(DeprecationWarning):
                RedisConnectionFactory.get_async_redis_connection(
                    sentinel_url, decode_responses=True, socket_timeout=5.0
                )

            master_for_kwargs = mock_async_sentinel.return_value.master_for.call_args[1]
            assert master_for_kwargs["decode_responses"] is True
            assert master_for_kwargs["socket_timeout"] == 5.0

    def test_sentinel_url_parse_quoted_username_password(self):
        """Verify unquoted username and password are correctly passed to Sentinel."""
        unquoted_password = "test!$34"
        unquoted_username = "testUser#4"
        sentinel_url = (
            f"redis+sentinel://{quote(unquoted_username, safe='')}:"
            f"{quote(unquoted_password, safe='')}@host1:26379/mymaster"
        )

        with patch("redisvl.redis.connection.Sentinel") as mock_sentinel:
            mock_sentinel.return_value.master_for.return_value = MagicMock()
            RedisConnectionFactory.get_redis_connection(sentinel_url)

            call_kwargs = mock_sentinel.call_args[1]
            assert call_kwargs["sentinel_kwargs"] == {
                "username": unquoted_username,
                "password": unquoted_password,
            }
            assert call_kwargs["password"] == unquoted_password
            assert call_kwargs["username"] == unquoted_username


def test_build_async_redis_client_routes_sentinel_urls_without_warning():
    """The non-warning async builder uses AsyncSentinel, like its twins."""
    import warnings

    sentinel_url = "redis+sentinel://user:pass@host1:26379,host2:26380/mymaster/0"

    with (
        patch("redisvl.redis.connection.AsyncSentinel") as mock_async_sentinel,
        patch("redisvl.redis.connection.Sentinel") as mock_sync_sentinel,
    ):
        mock_master = MagicMock()
        mock_async_sentinel.return_value.master_for.return_value = mock_master

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            client = RedisConnectionFactory.build_async_redis_client(
                sentinel_url, cluster=False, lib_name="mylib_v1.0"
            )

        mock_sync_sentinel.assert_not_called()
        call_args = mock_async_sentinel.call_args
        assert call_args[0][0] == [("host1", 26379), ("host2", 26380)]
        assert call_args[1]["sentinel_kwargs"] == {
            "username": "user",
            "password": "pass",
        }
        master_for_args = mock_async_sentinel.return_value.master_for.call_args
        assert master_for_args[0][0] == "mymaster"
        assert master_for_args[1]["db"] == "0"
        assert master_for_args[1]["protocol"] == 2
        # 'cluster' would reach every pooled connection and fail the first
        # command. The wrapper name reaches them as the composed LIB-NAME.
        for passed in (call_args[1], master_for_args[1]):
            assert "cluster" not in passed
        identity = master_for_args[1].get("driver_info")
        name = identity.formatted_name if identity else master_for_args[1]["lib_name"]
        assert name == make_lib_name("mylib_v1.0")
        assert client is mock_master
