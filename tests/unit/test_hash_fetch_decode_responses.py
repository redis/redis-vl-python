from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.client import NEVER_DECODE

from redisvl.index.storage import HashStorage
from redisvl.redis.utils import convert_bytes


def test_hash_storage_get_uses_never_decode_when_decode_responses_true():
    binary_vec = b"\x00\x00\x80\xbf\xff\xfe\x80\x81"
    raw_hash = {b"text": b"hello", b"embedding": binary_vec}
    client = MagicMock()
    client.connection_pool = SimpleNamespace(connection_kwargs={"decode_responses": True})
    client.execute_command.return_value = raw_hash

    res = HashStorage._get(client, "doc:1")
    client.execute_command.assert_called_once_with("HGETALL", "doc:1", **{NEVER_DECODE: True})
    client.hgetall.assert_not_called()

    converted = convert_bytes(res)
    assert converted["text"] == "hello"
    assert converted["embedding"] == binary_vec


def test_hash_storage_get_uses_hgetall_when_decode_responses_false():
    client = MagicMock()
    client.connection_pool = SimpleNamespace(connection_kwargs={"decode_responses": False})
    client.hgetall.return_value = {b"text": b"hello"}

    res = HashStorage._get(client, "doc:1")
    client.hgetall.assert_called_once_with("doc:1")
    client.execute_command.assert_not_called()
    assert res == {b"text": b"hello"}


@pytest.mark.asyncio
async def test_hash_storage_aget_uses_never_decode_when_decode_responses_true():
    binary_vec = b"\x00\x00\x80\xbf\xff\xfe\x80\x81"
    raw_hash = {b"text": b"hello", b"embedding": binary_vec}
    client = MagicMock()
    client.connection_pool = SimpleNamespace(connection_kwargs={"decode_responses": True})
    client.execute_command = AsyncMock(return_value=raw_hash)

    res = await HashStorage._aget(client, "doc:1")
    client.execute_command.assert_awaited_once_with("HGETALL", "doc:1", **{NEVER_DECODE: True})
    converted = convert_bytes(res)
    assert converted["text"] == "hello"
    assert converted["embedding"] == binary_vec
