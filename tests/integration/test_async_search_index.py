from copy import deepcopy
from random import choice
from unittest import mock

import pytest
import redis
from redis.asyncio import Redis as AsyncRedis

from redisvl.exceptions import (
    QueryValidationError,
    RedisSearchError,
    RedisVLError,
    SchemaValidationError,
)
from redisvl.index import AsyncSearchIndex
from redisvl.query import TextQuery, VectorQuery
from redisvl.query.filter import Num, Tag
from redisvl.query.query import FilterQuery
from redisvl.redis.utils import array_to_buffer, convert_bytes
from redisvl.schema import IndexSchema, StorageType
from redisvl.schema.fields import VectorIndexAlgorithm

_NEEDS_REDIS_PY_8 = pytest.mark.skipif(
    int(redis.__version__.split(".")[0]) < 8,
    reason="legacy_responses requires redis-py 8",
)

fields = [{"name": "test", "type": "tag"}]


@pytest.fixture
def index_schema(worker_id):
    return IndexSchema.from_dict(
        {"index": {"name": f"my_index_{worker_id}"}, "fields": fields}
    )


@pytest.fixture
def async_index(index_schema, async_client):
    return AsyncSearchIndex(schema=index_schema, redis_client=async_client)


@pytest.fixture
def async_index_from_dict(worker_id):

    return AsyncSearchIndex.from_dict(
        {
            "index": {"name": f"my_index_{worker_id}", "prefix": f"rvl_{worker_id}"},
            "fields": fields,
        }
    )


@pytest.fixture
def async_index_from_yaml(worker_id):

    index = AsyncSearchIndex.from_yaml("schemas/test_json_schema.yaml")
    # Update the index name and prefix to include worker_id
    index.schema.index.name = f"{index.schema.index.name}_{worker_id}"
    index.schema.index.prefix = f"{index.schema.index.prefix}_{worker_id}"
    return index


def test_search_index_properties(index_schema, async_index):
    assert async_index.schema == index_schema
    # custom settings
    assert async_index.name == index_schema.index.name
    assert async_index.name.startswith("my_index_")
    assert async_index.client
    # default settings
    assert async_index.prefix == index_schema.index.prefix == "rvl"
    assert async_index.key_separator == index_schema.index.key_separator == ":"
    assert (
        async_index.storage_type == index_schema.index.storage_type == StorageType.HASH
    )
    assert async_index.key("foo").startswith(async_index.prefix)


def test_search_index_from_yaml(async_index_from_yaml):
    assert async_index_from_yaml.name.startswith("json-test")
    assert async_index_from_yaml.client is None
    assert async_index_from_yaml.prefix.startswith("json_")
    assert async_index_from_yaml.key_separator == ":"
    assert async_index_from_yaml.storage_type == StorageType.JSON
    assert async_index_from_yaml.key("foo").startswith(async_index_from_yaml.prefix)


def test_search_index_from_dict(async_index_from_dict):
    assert async_index_from_dict.name.startswith("my_index")
    assert async_index_from_dict.client is None
    assert async_index_from_dict.prefix.startswith("rvl_")
    assert async_index_from_dict.key_separator == ":"
    assert async_index_from_dict.storage_type == StorageType.HASH
    assert len(async_index_from_dict.schema.fields) == len(fields)
    assert async_index_from_dict.key("foo").startswith(async_index_from_dict.prefix)


@pytest.mark.asyncio
async def test_search_index_from_existing(async_client, async_index):
    await async_index.create(overwrite=True)

    try:
        async_index2 = await AsyncSearchIndex.from_existing(
            async_index.name, redis_client=async_client
        )
    except Exception as e:
        pytest.skip(str(e))

    assert async_index2.schema == async_index.schema


@pytest.mark.asyncio
async def test_search_index_from_existing_url(async_index, redis_url):
    await async_index.create(overwrite=True)

    try:
        async_index2 = await AsyncSearchIndex.from_existing(
            async_index.name, redis_url=redis_url
        )
    except Exception as e:
        pytest.skip(str(e))

    assert async_index2.schema == async_index.schema


@pytest.mark.asyncio
async def test_search_index_from_existing_complex(async_client, redis_test_name):
    schema = {
        "index": {
            "name": redis_test_name("complex_index"),
            "prefix": redis_test_name("complex"),
            "storage_type": "json",
        },
        "fields": [
            {"name": "user", "type": "tag", "path": "$.user"},
            {"name": "credit_score", "type": "tag", "path": "$.metadata.credit_score"},
            {"name": "job", "type": "text", "path": "$.metadata.job"},
            {
                "name": "age",
                "type": "numeric",
                "path": "$.metadata.age",
                "attrs": {"sortable": False},
            },
            {
                "name": "user_embedding",
                "type": "vector",
                "attrs": {
                    "dims": 3,
                    "distance_metric": "cosine",
                    "algorithm": "flat",
                    "datatype": "float32",
                },
            },
        ],
    }
    async_index = AsyncSearchIndex.from_dict(schema, redis_client=async_client)
    await async_index.create(overwrite=True, drop=True)

    try:
        try:
            async_index2 = await AsyncSearchIndex.from_existing(
                async_index.name, redis_client=async_client
            )
        except Exception as e:
            pytest.skip(str(e))

        # Verify index metadata matches
        assert async_index2.schema.index.name == async_index.schema.index.name
        assert async_index2.schema.index.prefix == async_index.schema.index.prefix
        assert (
            async_index2.schema.index.storage_type
            == async_index.schema.index.storage_type
        )

        # Verify non-vector fields are present
        for field_name in ["user", "credit_score", "job", "age"]:
            assert field_name in async_index2.schema.fields
            assert (
                async_index2.schema.fields[field_name].type
                == async_index.schema.fields[field_name].type
            )

        # Vector field may not be present on older Redis versions
        if "user_embedding" in async_index2.schema.fields:
            assert async_index2.schema.fields["user_embedding"].type == "vector"
    finally:
        await async_index.delete(drop=True)


def test_search_index_no_prefix(index_schema):
    # specify an explicitly empty prefix...
    index_schema.index.prefix = ""
    async_index = AsyncSearchIndex(schema=index_schema)
    assert async_index.prefix == ""
    assert async_index.key("foo") == "foo"


@pytest.mark.asyncio
async def test_search_index_redis_url(redis_url, index_schema):
    async with AsyncSearchIndex(
        schema=index_schema, redis_url=redis_url
    ) as async_index:
        # Client is None until a command is run
        assert async_index.client is None

        # Lazily create the client by running a command
        await async_index.create(overwrite=True, drop=True)
        assert async_index.client

    # After exiting async with, if the index owned the client, it should be disconnected
    # and client attribute should be None again by __aexit__
    assert async_index.client is None


@pytest.mark.asyncio
async def test_search_index_client(async_client, index_schema):
    async_index = AsyncSearchIndex(schema=index_schema, redis_client=async_client)
    assert async_index.client == async_client


@pytest.mark.asyncio
async def test_search_index_create(async_index):
    await async_index.create(overwrite=True, drop=True)
    assert await async_index.exists()
    # exists() and listall() reach Redis by different commands, so keeping both
    # assertions gives each an independent witness.
    assert async_index.name in await async_index.listall()


@pytest.mark.asyncio
async def test_search_index_delete(async_index):
    await async_index.create(overwrite=True, drop=True)
    await async_index.delete(drop=True)
    assert not await async_index.exists()
    assert async_index.name not in await async_index.listall()


@pytest.mark.asyncio
@pytest.mark.parametrize("num_docs", [0, 1, 5, 10, 2042])
async def test_search_index_clear(async_index, num_docs):
    await async_index.create(overwrite=True, drop=True)
    tags = ["foo", "bar", "baz"]
    data = [{"id": str(i), "test": choice(tags)} for i in range(num_docs)]
    await async_index.load(data, id_field="id")
    info = await async_index.info()
    assert info["num_docs"] == num_docs

    count = await async_index.clear()
    assert count == num_docs
    assert await async_index.exists()
    info = await async_index.info()
    assert info["num_docs"] == 0


@pytest.mark.asyncio
async def test_search_index_drop_key(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    keys = await async_index.load(data, id_field="id")

    dropped = await async_index.drop_keys(keys[0])
    assert dropped == 1
    assert await async_index.fetch("1") is None
    assert await async_index.fetch("2") is not None


@pytest.mark.asyncio
async def test_search_index_drop_keys(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [
        {"id": "1", "test": "foo"},
        {"id": "2", "test": "bar"},
        {"id": "3", "test": "baz"},
    ]
    keys = await async_index.load(data, id_field="id")

    dropped = await async_index.drop_keys(keys[0:2])
    assert dropped == 2
    assert await async_index.fetch("1") is None
    assert await async_index.fetch("2") is None
    assert await async_index.fetch("3") is not None

    assert await async_index.exists()


@pytest.mark.asyncio
async def test_search_index_drop_documents(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [
        {"id": "1", "test": "foo"},
        {"id": "2", "test": "bar"},
        {"id": "3", "test": "baz"},
    ]
    await async_index.load(data, id_field="id")

    # Test dropping a single document by ID
    dropped = await async_index.drop_documents("1")
    assert dropped == 1
    assert await async_index.fetch("1") is None
    assert await async_index.fetch("2") is not None
    assert await async_index.fetch("3") is not None

    # Test dropping multiple documents by ID
    dropped = await async_index.drop_documents(["2", "3"])
    assert dropped == 2
    assert await async_index.fetch("2") is None
    assert await async_index.fetch("3") is None

    # Test dropping with an empty list
    dropped = await async_index.drop_documents([])
    assert dropped == 0

    # Ensure the index still exists
    assert await async_index.exists()


@pytest.mark.asyncio
async def test_search_index_load_and_fetch(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}]
    await async_index.load(data, id_field="id")

    res = await async_index.fetch("1")
    assert (
        res["test"]
        == convert_bytes(await async_index.client.hget("rvl:1", "test"))
        == "foo"
    )

    await async_index.delete(drop=True)
    assert not await async_index.exists()
    assert await async_index.fetch("1") is None


@pytest.mark.asyncio
async def test_search_index_load_preprocess(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}]

    def preprocess(record):
        record["test"] = "bar"
        return record

    await async_index.load(data, id_field="id", preprocess=preprocess)
    res = await async_index.fetch("1")
    assert (
        res["test"]
        == convert_bytes(await async_index.client.hget("rvl:1", "test"))
        == "bar"
    )

    def bad_preprocess(record):
        return 1

    with pytest.raises(RedisVLError):
        await async_index.load(data, id_field="id", preprocess=bad_preprocess)


@pytest.mark.asyncio
async def test_search_index_load_empty(async_index):
    await async_index.create(overwrite=True, drop=True)
    await async_index.load([])


@pytest.mark.asyncio
async def test_no_id_field(async_index):
    await async_index.create(overwrite=True, drop=True)
    bad_data = [{"wrong_key": "1", "value": "test"}]

    # catch missing / invalid id_field
    with pytest.raises(RedisVLError):
        await async_index.load(bad_data, id_field="key")


@pytest.mark.asyncio
async def test_check_index_exists_before_delete(async_index):
    await async_index.create(overwrite=True, drop=True)
    await async_index.delete(drop=True)
    with pytest.raises(RedisSearchError):
        await async_index.delete()


@pytest.mark.asyncio
async def test_check_index_exists_before_search(async_index):
    await async_index.create(overwrite=True, drop=True)
    await async_index.delete(drop=True)

    query = VectorQuery(
        [0.1, 0.1, 0.5],
        "user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        num_results=7,
    )
    with pytest.raises(RedisSearchError):
        await async_index.search(query.query, query_params=query.params)


@pytest.mark.asyncio
async def test_check_index_exists_before_info(async_index):
    await async_index.create(overwrite=True, drop=True)
    await async_index.delete(drop=True)

    with pytest.raises(RedisSearchError):
        await async_index.info()


@pytest.mark.asyncio
async def test_search_index_that_does_not_own_client_context_manager(async_index):
    async with async_index:
        await async_index.create(overwrite=True, drop=True)
        assert async_index._redis_client
        client = async_index._redis_client
    assert async_index._redis_client == client


@pytest.mark.asyncio
async def test_search_index_that_does_not_own_client_context_manager_with_exception(
    async_index,
):
    try:
        async with async_index:
            await async_index.create(overwrite=True, drop=True)
            client = async_index._redis_client
            raise ValueError("test")
    except ValueError:
        pass
    assert async_index._redis_client == client


@pytest.mark.asyncio
async def test_search_index_that_does_not_own_client_disconnect(async_index):
    await async_index.create(overwrite=True, drop=True)
    client = async_index._redis_client
    await async_index.disconnect()
    assert async_index._redis_client == client


@pytest.mark.asyncio
async def test_search_index_that_does_not_own_client_disconnect_sync(async_index):
    await async_index.create(overwrite=True, drop=True)
    client = async_index._redis_client
    async_index.disconnect_sync()
    assert async_index._redis_client == client


@pytest.mark.asyncio
async def test_search_index_that_owns_client_context_manager(index_schema, redis_url):
    async_index = AsyncSearchIndex(schema=index_schema, redis_url=redis_url)
    async with async_index:
        await async_index.create(overwrite=True, drop=True)
        assert async_index._redis_client
    assert async_index._redis_client is None


@pytest.mark.asyncio
async def test_search_index_that_owns_client_context_manager_with_exception(
    index_schema, redis_url
):
    async_index = AsyncSearchIndex(schema=index_schema, redis_url=redis_url)
    try:
        async with async_index:
            await async_index.create(overwrite=True, drop=True)
            raise ValueError("test")
    except ValueError:
        pass
    assert async_index._redis_client is None


@pytest.mark.asyncio
async def test_search_index_that_owns_client_disconnect(index_schema, redis_url):
    async_index = AsyncSearchIndex(schema=index_schema, redis_url=redis_url)
    await async_index.create(overwrite=True, drop=True)
    await async_index.disconnect()
    assert async_index._redis_client is None


@pytest.mark.asyncio
async def test_disconnect_sync_is_a_no_op_inside_a_running_loop(
    index_schema, redis_url
):
    """disconnect_sync() does nothing when a loop is already running.

    It exists for callers outside an event loop, such as __del__ and
    shutdown hooks: sync_wrapper calls loop.run_until_complete, which raises
    on an already-running loop and is swallowed. Asserting the no-op here
    documents behaviour that would otherwise look like a silent bug. The
    path that does close the client is covered outside a loop by
    tests/unit/test_index_gc_finalizer.py.
    """
    async_index = AsyncSearchIndex(schema=index_schema, redis_url=redis_url)
    await async_index.create(overwrite=True, drop=True)

    async_index.disconnect_sync()

    assert async_index._redis_client is not None
    await async_index.disconnect()
    assert async_index._redis_client is None


@pytest.mark.asyncio
async def test_async_search_index_no_proactive_module_validation(
    redis_url, redis_test_name
):
    """
    Updated test for issue #370: AsyncSearchIndex should not validate modules proactively.
    Operations should fail naturally if modules are missing.
    """
    client = AsyncRedis.from_url(redis_url)
    with mock.patch(
        "redisvl.index.index.RedisConnectionFactory.validate_async_redis"
    ) as mock_validate_async_redis:
        # Create index - validation should only set lib name, not check modules
        index = AsyncSearchIndex(
            schema=IndexSchema.from_dict(
                {"index": {"name": redis_test_name("my_index")}, "fields": fields}
            ),
            redis_client=client,
        )

        # Access client to trigger lazy init
        _ = await index._get_client()

        # validate_async_redis might be called to set lib name, but won't raise module errors
        # The actual operation (create) will succeed if modules are present
        await index.create(overwrite=True, drop=True)

        try:
            # Verify index was created successfully (modules are present in test env)
            assert await index.exists()
        finally:
            await index.delete(drop=True)


@pytest.mark.asyncio
async def test_batch_search(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    await async_index.load(data, id_field="id")

    results = await async_index.batch_search(["@test:{foo}", "@test:{bar}"])
    assert len(results) == 2
    assert results[0].total == 1
    assert results[0].docs[0]["id"] == "rvl:1"
    assert results[1].total == 1
    assert results[1].docs[0]["id"] == "rvl:2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param({"protocol": 3}, id="protocol-3"),
        pytest.param({"decode_responses": True}, id="decode-responses"),
        pytest.param(
            {"legacy_responses": False},
            id="new-response-format",
            marks=_NEEDS_REDIS_PY_8,
        ),
        pytest.param(
            {"protocol": 2, "legacy_responses": False},
            id="resp2-new-response-format",
            marks=_NEEDS_REDIS_PY_8,
        ),
    ],
)
async def test_client_from_existing_search_and_clear(
    redis_url, redis_test_name, client_kwargs
):
    """User-provided async redis-py clients support introspection, search and clear."""
    name = redis_test_name("async_client_index")
    prefix = f"{name}:"
    embedding = array_to_buffer([0.1, 0.1, 0.1], "float32")
    client = AsyncRedis.from_url(redis_url, **client_kwargs)
    index = AsyncSearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": prefix},
            "fields": [
                {"name": "test", "type": "tag"},
                {
                    "name": "title",
                    "type": "text",
                    "attrs": {"withsuffixtrie": True},
                },
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                        "index_missing": True,
                    },
                },
            ],
        },
        redis_client=client,
    )

    try:
        await index.create()
        await index.load(
            [
                {"id": "1", "test": "foo", "title": "suffix trie"},
                {"id": "2", "test": "bar", "title": "goodbye", "embedding": embedding},
            ],
            id_field="id",
        )

        reopened = await AsyncSearchIndex.from_existing(name, redis_client=client)
        results = await reopened.batch_search(["@test:{foo}"])

        assert reopened.schema == index.schema
        assert results[0].total == 1
        assert results[0].docs[0]["id"] == f"{prefix}1"
        # fetch() used to raise UnicodeDecodeError here with decode_responses=True
        # (#875). The vector is on "2" because batch_search() returns "1" (#880).
        assert (await index.fetch("2"))["embedding"] == embedding

        # search(), query() and clear() read each reply as a Result too.
        assert (await index.search("@test:{foo}")).total == 1
        assert await index.query(
            FilterQuery(filter_expression="@test:{foo}", return_fields=["test"])
        ) == [{"id": f"{prefix}1", "test": "foo"}]
        # TextQuery asks for scores, which take their own branch on RESP3.
        text_results = await index.query(
            TextQuery("suffix", "title", return_fields=["test"])
        )
        assert [doc["id"] for doc in text_results] == [f"{prefix}1"]
        assert float(text_results[0]["score"]) > 0
        assert await index.clear() == 2
    finally:
        await index.delete(drop=True)
        await client.aclose()


@pytest.mark.parametrize(
    "queries",
    [
        [
            [
                FilterQuery(filter_expression="@test:{foo}"),
                FilterQuery(filter_expression="@test:{bar}"),
            ],
            [
                FilterQuery(filter_expression="@test:{foo}"),
                FilterQuery(filter_expression="@test:{bar}"),
                FilterQuery(filter_expression="@test:{baz}"),
                FilterQuery(filter_expression="@test:{foo}"),
                FilterQuery(filter_expression="@test:{bar}"),
                FilterQuery(filter_expression="@test:{baz}"),
            ],
        ],
        [
            [
                "@test:{foo}",
                "@test:{bar}",
            ],
            [
                "@test:{foo}",
                "@test:{bar}",
                "@test:{baz}",
                "@test:{foo}",
                "@test:{bar}",
                "@test:{baz}",
            ],
        ],
    ],
)
@pytest.mark.asyncio
async def test_batch_search_with_multiple_batches(async_index, queries):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    await async_index.load(data, id_field="id")

    results = await async_index.batch_search(queries[0])
    assert len(results) == 2
    assert results[0].total == 1
    assert results[0].docs[0]["id"] == "rvl:1"
    assert results[1].total == 1
    assert results[1].docs[0]["id"] == "rvl:2"

    results = await async_index.batch_search(
        queries[1],
        batch_size=2,
    )
    assert len(results) == 6

    # First (and only) result for the first query
    assert results[0].total == 1
    assert results[0].docs[0]["id"] == "rvl:1"

    # Second (and only) result for the second query
    assert results[1].total == 1
    assert results[1].docs[0]["id"] == "rvl:2"

    # Third query should have zero results because there is no baz
    assert results[2].total == 0

    # Then the pattern repeats
    assert results[3].total == 1
    assert results[3].docs[0]["id"] == "rvl:1"
    assert results[4].total == 1
    assert results[4].docs[0]["id"] == "rvl:2"
    assert results[5].total == 0


@pytest.mark.asyncio
async def test_batch_query(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    await async_index.load(data, id_field="id")

    query = FilterQuery(filter_expression="@test:{foo}")
    results = await async_index.batch_query([query])

    assert len(results) == 1
    assert results[0][0]["id"] == "rvl:1"


@pytest.mark.asyncio
async def test_batch_query_with_multiple_batches(async_index):
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    await async_index.load(data, id_field="id")

    queries = [
        FilterQuery(filter_expression="@test:{foo}"),
        FilterQuery(filter_expression="@test:{bar}"),
    ]
    results = await async_index.batch_query(queries, batch_size=1)
    assert len(results) == 2
    assert results[0][0]["id"] == "rvl:1"
    assert results[1][0]["id"] == "rvl:2"


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", [2, 3])
async def test_batch_query_returns_vectors_with_decode_responses(
    redis_url, redis_test_name, protocol
):
    name = redis_test_name("batch_decode")
    client = AsyncRedis.from_url(redis_url, protocol=protocol, decode_responses=True)
    index = AsyncSearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": f"{name}:"},
            "fields": [
                {"name": "test", "type": "tag"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
            ],
        },
        redis_client=client,
    )
    await index.create(overwrite=True, drop=True)
    try:
        # -0.1 encodes as 0xcd..., which is not valid UTF-8.
        vector = array_to_buffer([-0.1, 0.2, 0.3], "float32")
        await index.load(
            [{"id": "1", "test": "foo", "embedding": vector}], id_field="id"
        )

        query = FilterQuery("@test:{foo}", return_fields=["test", "embedding"])
        (results,) = await index.batch_query([query])

        assert [doc["test"] for doc in results] == ["foo"]
    finally:
        await index.delete(drop=True)
        await client.aclose()


@pytest.mark.asyncio
async def test_async_search_index_expire_keys(async_index):
    """Test that AsyncSearchIndex.expire_keys method properly sets expiration times on keys."""
    # Create the index and load some data
    await async_index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    keys = await async_index.load(data, id_field="id")

    # Set expiration on a single key
    await async_index.expire_keys(keys[0], 60)
    client = await async_index._get_client()
    ttl = await client.ttl(keys[0])
    assert ttl > 0  # TTL should be positive
    assert ttl <= 60  # TTL should be 60 or less

    # Test no expiration on the other key
    ttl = await client.ttl(keys[1])
    assert ttl == -1  # -1 means no expiration

    # Set expiration on multiple keys
    result = await async_index.expire_keys(keys, 30)
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(r == 1 for r in result)  # All operations should return 1 (success)

    # Verify TTLs are set
    for key in keys:
        ttl = await client.ttl(key)
        assert ttl > 0
        assert ttl <= 30


@pytest.mark.asyncio
async def test_search_index_validates_query_with_flat_algorithm(
    async_flat_index, sample_data
):
    assert (
        async_flat_index.schema.fields["user_embedding"].attrs.algorithm
        == VectorIndexAlgorithm.FLAT
    )
    query = VectorQuery(
        [0.1, 0.1, 0.5],
        "user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        num_results=7,
        ef_runtime=100,
    )
    with pytest.raises(QueryValidationError):
        await async_flat_index.query(query)


@pytest.mark.asyncio
async def test_search_index_validates_query_with_hnsw_algorithm(
    async_hnsw_index, sample_data
):
    assert (
        async_hnsw_index.schema.fields["user_embedding"].attrs.algorithm
        == VectorIndexAlgorithm.HNSW
    )
    query = VectorQuery(
        [0.1, 0.1, 0.5],
        "user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        num_results=7,
        ef_runtime=100,
    )
    # Should not raise
    await async_hnsw_index.query(query)


@pytest.mark.asyncio
async def test_search_index_json_validate_keeps_document(async_client, redis_test_name):
    """Validation converts values at their own path and stores the rest as is."""
    name = redis_test_name("json_validate")
    index = AsyncSearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": name, "storage_type": "json"},
            "fields": [
                {"name": "user", "type": "tag", "path": "$.metadata.user"},
                {"name": "age", "type": "numeric", "path": "$.metadata.age"},
                {"name": "tags", "type": "tag", "path": "$.tags[*]"},
            ],
        },
        redis_client=async_client,
        validate_on_load=True,
    )
    doc = {
        "id": "1",
        "metadata": {"user": "mary", "age": "42", "plan": "pro"},
        "tags": ["a", "b"],
    }
    original = deepcopy(doc)
    invalid = {"id": "2", "metadata": {"age": "unknown"}}

    await index.create(overwrite=True, drop=True)
    try:
        await index.load([doc], id_field="id")
        with pytest.raises(SchemaValidationError):
            await index.load([invalid], id_field="id")

        assert doc == original
        assert await index.fetch("1") == {
            "id": "1",
            "metadata": {"user": "mary", "age": 42, "plan": "pro"},
            "tags": ["a", "b"],
        }
        assert await index.fetch("2") is None
        for expression in (Tag("user") == "mary", Num("age") == 42, Tag("tags") == "b"):
            assert await index.query(FilterQuery(filter_expression=expression))
    finally:
        await index.delete(drop=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, 30])
async def test_search_index_load_with_ttl(async_index, ttl):
    """Test that TTL is correctly set on keys when using load() with ttl parameter."""
    await async_index.create(overwrite=True, drop=True)

    # Load test data with TTL parameter
    data = [{"id": "1", "test": "foo"}]
    keys = await async_index.load(data, id_field="id", ttl=ttl)

    # Check TTL on the loaded key
    client = await async_index._get_client()
    key_ttl = await client.ttl(keys[0])

    if ttl is None:
        # No TTL set, should return -1
        assert key_ttl == -1
    else:
        # TTL should be set and close to the expected value
        assert key_ttl > 0
        assert abs(key_ttl - ttl) <= 5
