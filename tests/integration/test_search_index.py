from copy import deepcopy
from random import choice
from unittest import mock

import pytest
import redis
from redis import Redis
from redis.exceptions import NoPermissionError

from redisvl.exceptions import (
    QueryValidationError,
    RedisSearchError,
    RedisVLError,
    SchemaValidationError,
)
from redisvl.index import SearchIndex
from redisvl.query import TextQuery, VectorQuery
from redisvl.query.filter import Num, Text
from redisvl.query.query import FilterQuery
from redisvl.redis.connection import RedisConnectionFactory
from redisvl.redis.utils import array_to_buffer, convert_bytes
from redisvl.schema import IndexSchema, StorageType
from redisvl.schema.fields import VectorIndexAlgorithm
from tests.conftest import skip_if_no_redis_search

_NEEDS_REDIS_PY_8 = pytest.mark.skipif(
    int(redis.__version__.split(".")[0]) < 8,
    reason="legacy_responses requires redis-py 8",
)

fields = [
    {"name": "test", "type": "tag"},
    {"name": "test_text", "type": "text"},
    {
        "name": "test_text_attrs",
        "type": "text",
        "attrs": {"no_stem": True, "sortable": True},
    },
    {"name": "test_tag", "type": "tag", "attrs": {"case_sensitive": True}},
    {"name": "test_numeric", "type": "numeric"},
    {"name": "test_numeric_attrs", "type": "numeric", "attrs": {"sortable": True}},
]


@pytest.fixture
def index_schema(worker_id):
    return IndexSchema.from_dict(
        {"index": {"name": f"my_index_{worker_id}"}, "fields": fields}
    )


@pytest.fixture
def index(index_schema, client):
    return SearchIndex(schema=index_schema, redis_client=client)


@pytest.fixture
def index_from_dict(worker_id):

    return SearchIndex.from_dict(
        {
            "index": {"name": f"my_index_{worker_id}", "prefix": f"rvl_{worker_id}"},
            "fields": fields,
        }
    )


@pytest.fixture
def index_from_yaml(worker_id):

    index = SearchIndex.from_yaml("schemas/test_json_schema.yaml")
    # Update the index name and prefix to include worker_id
    index.schema.index.name = f"{index.schema.index.name}_{worker_id}"
    index.schema.index.prefix = f"{index.schema.index.prefix}_{worker_id}"
    return index


def test_search_index_properties(index_schema, index):
    assert index.schema == index_schema
    # custom settings
    assert index.name == index_schema.index.name
    assert index.name.startswith("my_index_")

    # default settings
    assert index.prefix == index_schema.index.prefix == "rvl"
    assert index.key_separator == index_schema.index.key_separator == ":"
    assert index.storage_type == index_schema.index.storage_type == StorageType.HASH
    assert index.key("foo").startswith(index.prefix)


def test_search_index_from_yaml(index_from_yaml):
    assert index_from_yaml.name.startswith("json-test")
    assert index_from_yaml.client == None
    assert index_from_yaml.prefix.startswith("json_")
    assert index_from_yaml.key_separator == ":"
    assert index_from_yaml.storage_type == StorageType.JSON
    assert index_from_yaml.key("foo").startswith(index_from_yaml.prefix)


def test_search_index_from_dict(index_from_dict):
    assert index_from_dict.name.startswith("my_index")
    assert index_from_dict.client == None
    assert index_from_dict.prefix.startswith("rvl_")
    assert index_from_dict.key_separator == ":"
    assert index_from_dict.storage_type == StorageType.HASH
    assert len(index_from_dict.schema.fields) == len(fields)
    assert index_from_dict.key("foo").startswith(index_from_dict.prefix)


def test_search_index_from_existing(index, client):
    index.create(overwrite=True)

    try:
        index2 = SearchIndex.from_existing(index.name, redis_client=client)
    except Exception as e:
        pytest.skip(str(e))

    assert index2.schema == index.schema


def test_search_index_from_existing_url(redis_url, index):
    index.create(overwrite=True)

    try:
        index2 = SearchIndex.from_existing(index.name, redis_url=redis_url)
    except Exception as e:
        pytest.skip(str(e))

    assert index2.schema == index.schema


def test_search_index_from_existing_complex(client, redis_test_name):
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
                "attrs": {"sortable": True},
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
    index = SearchIndex.from_dict(schema, redis_client=client)
    index.create(overwrite=True, drop=True)

    try:
        try:
            index2 = SearchIndex.from_existing(index.name, redis_client=client)
        except Exception as e:
            pytest.skip(str(e))

        # Verify index metadata matches
        assert index2.schema.index.name == index.schema.index.name
        assert index2.schema.index.prefix == index.schema.index.prefix
        assert index2.schema.index.storage_type == index.schema.index.storage_type

        # Verify non-vector fields are present
        for field_name in ["user", "credit_score", "job", "age"]:
            assert field_name in index2.schema.fields
            assert (
                index2.schema.fields[field_name].type
                == index.schema.fields[field_name].type
            )

        # Vector field may not be present on older Redis versions
        if "user_embedding" in index2.schema.fields:
            assert index2.schema.fields["user_embedding"].type == "vector"
    finally:
        index.delete(drop=True)


def test_search_index_from_existing_aliased_hash_field(client, redis_test_name):
    """A hash field indexed as `sku AS sku_text` is queried as sku_text."""
    name = redis_test_name("aliased_hash")
    client.execute_command(
        "FT.CREATE", name, "ON", "HASH", "PREFIX", "1", f"{name}:",
        "SCHEMA", "sku", "AS", "sku_text", "TEXT",
    )  # fmt: skip
    client.hset(f"{name}:1", "sku", "widget")

    try:
        index = SearchIndex.from_existing(name, redis_client=client)

        assert index.schema.fields["sku_text"].path == "sku"
        query = FilterQuery(Text("sku_text") == "widget", return_fields=["id"])
        assert len(index.query(query)) == 1
    finally:
        client.ft(name).dropindex(delete_documents=True)


def test_search_index_from_existing_key_separator(client, redis_test_name):
    """Redis does not store the key separator, so the caller supplies it."""
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": redis_test_name("key_sep"),
                "prefix": redis_test_name("key_sep"),
                "key_separator": "|",
            },
            "fields": [{"name": "t", "type": "tag"}],
        },
        redis_client=client,
    )
    index.create(overwrite=True, drop=True)

    try:
        loaded = SearchIndex.from_existing(
            index.name, redis_client=client, key_separator="|"
        )
        assert loaded.key("1") == index.key("1")
    finally:
        index.delete(drop=True)


def test_search_index_from_existing_multiple_prefixes(client, redis_test_name):
    """Test that from_existing correctly handles indices with multiple prefixes (issue #258)."""
    from redis.commands.search.field import TextField, VectorField

    index_name = redis_test_name("test_multi_prefix")

    # Create index manually using redis-py with multiple prefixes
    # This simulates an index created with: FT.CREATE index ON HASH PREFIX 3 prefix_a: prefix_b: prefix_c: ...
    try:
        # Clean up any existing index
        try:
            client.ft(index_name).dropindex(delete_documents=True)
        except Exception:
            pass

        # Create index using raw FT.CREATE command with multiple prefixes
        # FT.CREATE index ON HASH PREFIX 3 prefix_a: prefix_b: prefix_c: SCHEMA user TAG text TEXT ...
        client.execute_command(
            "FT.CREATE",
            index_name,
            "ON",
            "HASH",
            "PREFIX",
            "3",
            "prefix_a:",
            "prefix_b:",
            "prefix_c:",
            "SCHEMA",
            "user",
            "TAG",
            "text",
            "TEXT",
            "embedding",
            "VECTOR",
            "FLAT",
            "6",
            "TYPE",
            "FLOAT32",
            "DIM",
            "3",
            "DISTANCE_METRIC",
            "COSINE",
        )

        # Now test from_existing - this is where the bug was
        loaded_index = SearchIndex.from_existing(index_name, redis_client=client)

        # Verify all prefixes are preserved (this was failing before fix)
        # Before the fix, only "prefix_a:" would be returned
        assert loaded_index.schema.index.prefix == [
            "prefix_a:",
            "prefix_b:",
            "prefix_c:",
        ], "Multiple prefixes should be preserved when loading existing index"

        # Verify the index name and storage type
        assert loaded_index.schema.index.name == index_name
        assert loaded_index.schema.index.storage_type.value == "hash"

        # Verify TAG and TEXT fields are present
        assert "user" in loaded_index.schema.fields
        assert "text" in loaded_index.schema.fields

        # Verify vector field if present
        if "embedding" in loaded_index.schema.fields:
            assert loaded_index.schema.fields["embedding"].type == "vector"

    finally:
        # Cleanup
        try:
            client.ft(index_name).dropindex(delete_documents=True)
        except Exception:
            pass


def test_search_index_no_prefix(index_schema):
    # specify an explicitly empty prefix...
    index_schema.index.prefix = ""
    index = SearchIndex(schema=index_schema)
    assert index.prefix == ""
    assert index.key("foo") == "foo"


def test_search_index_redis_url(redis_url, index_schema):
    index = SearchIndex(schema=index_schema, redis_url=redis_url)
    # Client is not set until a command runs
    assert index.client is None

    index.create(overwrite=True)
    assert index.client

    index.disconnect()
    assert index.client is None


def test_search_index_client(client, index_schema):
    index = SearchIndex(schema=index_schema, redis_client=client)
    assert index.client == client


def test_search_index_create(index):
    index.create(overwrite=True, drop=True)
    assert index.exists()
    # exists() and listall() reach Redis by different commands, so keeping both
    # assertions gives each an independent witness.
    assert index.name in index.listall()


def test_search_index_delete(index):
    index.create(overwrite=True, drop=True)
    index.delete(drop=True)
    assert not index.exists()
    assert index.name not in index.listall()


def test_exists_under_acl_without_admin_commands(index, client, acl_user):
    """exists() must work for a credential that grants search but drops @admin.

    Redis tags FT._LIST @admin as well as @search, so this ACL shape used to
    make exists() -- and therefore create() and every extension constructor --
    fail outright. Only a live server can confirm FT.INFO is not gated the same
    way, which is why this is an integration test.
    """
    # Probe with the unrestricted client: the module check itself uses FT._LIST.
    skip_if_no_redis_search(client)
    index.create(overwrite=True, drop=True)

    try:
        with acl_user("~*", "&*", "+@all", "-@admin", name="acl_no_admin") as user:
            restricted = user.connect()
            # Pin the premise so this test cannot quietly become vacuous: if a
            # future Redis stops gating FT._LIST behind @admin, the reason for
            # preferring FT.INFO is gone and we want to hear about it here.
            with pytest.raises(NoPermissionError):
                restricted.execute_command("FT._LIST")

            restricted_index = SearchIndex(schema=index.schema, redis_client=restricted)
            assert restricted_index.exists() is True
    finally:
        index.delete(drop=True)


def test_exists_false_for_alias_pointing_at_another_index(
    index, client, redis_test_name
):
    """An alias must not report as an existing index.

    FT.INFO accepts an alias and answers for its target, where FT._LIST never
    listed aliases at all. Left unhandled, that difference would make exists()
    return True for an alias, and create(overwrite=True, drop=True) acts on
    that answer by issuing FT.DROPINDEX <name> DD -- destroying the aliased
    index and its documents.
    """
    index.create(overwrite=True, drop=True)
    alias = redis_test_name("exists_alias")
    client.execute_command("FT.ALIASADD", alias, index.name)
    try:
        alias_index = SearchIndex(
            schema=IndexSchema.from_dict({"index": {"name": alias}, "fields": fields}),
            redis_client=client,
        )
        assert alias_index.exists() is False
        # And the guard must not be so strict that the real name breaks.
        assert index.exists() is True
    finally:
        # Only FT.ALIASDEL removes an alias. Never call delete() or
        # create(overwrite=True, drop=True) on alias_index here: FT.DROPINDEX
        # resolves the alias and would drop the real index's data, which is the
        # exact failure this test exists to catch.
        client.execute_command("FT.ALIASDEL", alias)
        index.delete(drop=True)


@pytest.mark.parametrize("num_docs", [0, 1, 5, 10, 2042])
def test_search_index_clear(index, num_docs):
    index.create(overwrite=True, drop=True)
    tags = ["foo", "bar", "baz"]
    data = [{"id": str(i), "test": choice(tags)} for i in range(num_docs)]
    index.load(data, id_field="id")
    info = index.info()
    assert info["num_docs"] == num_docs

    count = index.clear()
    assert count == len(data)
    assert index.exists()
    info = index.info()
    assert info["num_docs"] == 0


def test_search_index_drop_key(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    keys = index.load(data, id_field="id")

    # test passing a single string key removes only that key
    dropped = index.drop_keys(keys[0])
    assert dropped == 1
    assert index.fetch("1") is None
    assert index.fetch("2") is not None  # still have all other entries


def test_search_index_drop_keys(index):
    index.create(overwrite=True, drop=True)
    data = [
        {"id": "1", "test": "foo"},
        {"id": "2", "test": "bar"},
        {"id": "3", "test": "baz"},
    ]
    keys = index.load(data, id_field="id")

    # test passing a list of keys selectively removes only those keys
    dropped = index.drop_keys(keys[0:2])
    assert dropped == 2
    assert index.fetch("1") is None
    assert index.fetch("2") is None
    assert index.fetch("3") is not None

    assert index.exists()


def test_search_index_drop_documents(index):
    index.create(overwrite=True, drop=True)
    data = [
        {"id": "1", "test": "foo"},
        {"id": "2", "test": "bar"},
        {"id": "3", "test": "baz"},
    ]
    index.load(data, id_field="id")

    # Test dropping a single document by ID
    dropped = index.drop_documents("1")
    assert dropped == 1
    assert index.fetch("1") is None
    assert index.fetch("2") is not None
    assert index.fetch("3") is not None

    # Test dropping multiple documents by ID
    dropped = index.drop_documents(["2", "3"])
    assert dropped == 2
    assert index.fetch("2") is None
    assert index.fetch("3") is None

    # Test dropping with an empty list
    dropped = index.drop_documents([])
    assert dropped == 0

    # Ensure the index still exists
    assert index.exists()


def test_search_index_load_and_fetch(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}]
    index.load(data, id_field="id")

    res = index.fetch("1")
    assert res["test"] == convert_bytes(index.client.hget("rvl:1", "test")) == "foo"

    index.delete(drop=True)
    assert not index.exists()
    assert index.fetch("1") is None


def test_search_index_load_preprocess(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}]

    def preprocess(record):
        record["test"] = "bar"
        return record

    index.load(data, id_field="id", preprocess=preprocess)
    res = index.fetch("1")
    assert res["test"] == convert_bytes(index.client.hget("rvl:1", "test")) == "bar"

    def bad_preprocess(record):
        return 1

    with pytest.raises(RedisVLError):
        index.load(data, id_field="id", preprocess=bad_preprocess)


def test_no_id_field(index):
    index.create(overwrite=True, drop=True)
    bad_data = [{"wrong_key": "1", "value": "test"}]

    # catch missing / invalid id_field
    with pytest.raises(RedisVLError):
        index.load(bad_data, id_field="key")


def test_check_index_exists_before_delete(index):
    index.create(overwrite=True, drop=True)
    index.delete(drop=True)
    with pytest.raises(RedisSearchError):
        index.delete()


def test_check_index_exists_before_search(index):
    index.create(overwrite=True, drop=True)
    index.delete(drop=True)

    query = VectorQuery(
        [0.1, 0.1, 0.5],
        "user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        num_results=7,
    )
    with pytest.raises(RedisSearchError):
        index.search(query.query, query_params=query.params)


def test_check_index_exists_before_info(index):
    index.create(overwrite=True, drop=True)
    index.delete(drop=True)

    with pytest.raises(RedisSearchError):
        index.info()


def test_index_needs_valid_schema():
    with pytest.raises(ValueError, match=r"Must provide a valid IndexSchema object"):
        SearchIndex(schema="Not A Valid Schema")  # type: ignore


def test_search_index_that_does_not_own_client_context_manager(index):
    with index:
        index.create(overwrite=True, drop=True)
        assert index.client
        client = index.client
    # Client should not have changed outside of the context manager
    assert index.client == client


def test_search_index_that_does_not_own_client_context_manager_with_exception(index):
    with pytest.raises(ValueError):
        with index:
            index.create(overwrite=True, drop=True)
            client = index.client
            raise ValueError("test")
    # Client should not have changed outside of the context manager
    assert index.client == client


def test_search_index_that_does_not_own_client_disconnect(index):
    index.create(overwrite=True, drop=True)
    client = index.client
    index.disconnect()
    # Client should not have changed after disconnecting
    assert index.client == client


def test_search_index_that_owns_client_context_manager(index_schema, redis_url):
    index = SearchIndex(schema=index_schema, redis_url=redis_url)
    with index:
        index.create(overwrite=True, drop=True)
        assert index.client
    assert index.client is None


def test_search_index_that_owns_client_context_manager_with_exception(
    index_schema, redis_url
):
    index = SearchIndex(schema=index_schema, redis_url=redis_url)
    with pytest.raises(ValueError):
        with index:
            index.create(overwrite=True, drop=True)
            raise ValueError("test")
    assert index.client is None


def test_search_index_that_owns_client_disconnect(index_schema, redis_url):
    index = SearchIndex(schema=index_schema, redis_url=redis_url)
    index.create(overwrite=True, drop=True)
    index.disconnect()
    assert index.client is None


def test_search_index_no_proactive_module_validation(redis_url, redis_test_name):
    """
    Updated test for issue #370: SearchIndex should not validate modules proactively.
    Operations should fail naturally if modules are missing.
    """
    client = Redis.from_url(redis_url)
    with mock.patch(
        "redisvl.index.index.RedisConnectionFactory.validate_sync_redis"
    ) as mock_validate_sync_redis:
        # Create index - validation should only set lib name, not check modules
        index = SearchIndex(
            schema=IndexSchema.from_dict(
                {"index": {"name": redis_test_name("my_index")}, "fields": fields}
            ),
            redis_client=client,
        )

        # Access client to trigger lazy init
        _ = index._redis_client

        # validate_sync_redis might be called to set lib name, but won't raise module errors
        # The actual operation (create) will succeed if modules are present
        index.create(overwrite=True, drop=True)

        try:
            # Verify index was created successfully (modules are present in test env)
            assert index.exists()
        finally:
            index.delete(drop=True)


def test_batch_search(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    index.load(data, id_field="id")

    results = index.batch_search(["@test:{foo}", "@test:{bar}"])
    assert len(results) == 2
    assert results[0].total == 1
    assert results[0].docs[0]["id"] == "rvl:1"
    assert results[1].total == 1
    assert results[1].docs[0]["id"] == "rvl:2"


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
def test_client_from_existing_search_and_clear(
    redis_url, redis_test_name, client_kwargs
):
    """User-provided redis-py clients support introspection, search and clear."""
    name = redis_test_name("client_index")
    prefix = f"{name}:"
    embedding = array_to_buffer([0.1, 0.1, 0.1], "float32")
    client = Redis.from_url(redis_url, **client_kwargs)
    index = SearchIndex.from_dict(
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
        index.create()
        index.load(
            [
                {"id": "1", "test": "foo", "title": "suffix trie"},
                {"id": "2", "test": "bar", "title": "goodbye", "embedding": embedding},
            ],
            id_field="id",
        )

        reopened = SearchIndex.from_existing(name, redis_client=client)
        results = reopened.batch_search(["@test:{foo}"])

        assert reopened.schema == index.schema
        assert results[0].total == 1
        assert results[0].docs[0]["id"] == f"{prefix}1"
        # fetch() used to raise UnicodeDecodeError here with decode_responses=True
        # (#875). The vector is on "2" because batch_search() returns "1" (#880).
        assert index.fetch("2")["embedding"] == embedding

        # search(), query() and clear() read each reply as a Result too.
        assert index.search("@test:{foo}").total == 1
        assert index.query(
            FilterQuery(filter_expression="@test:{foo}", return_fields=["test"])
        ) == [{"id": f"{prefix}1", "test": "foo"}]
        # TextQuery asks for scores, which take their own branch on RESP3.
        text_results = index.query(TextQuery("suffix", "title", return_fields=["test"]))
        assert [doc["id"] for doc in text_results] == [f"{prefix}1"]
        assert float(text_results[0]["score"]) > 0
        assert index.clear() == 2
    finally:
        index.delete(drop=True)
        client.close()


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
def test_batch_search_with_multiple_batches(index, queries):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    index.load(data, id_field="id")

    results = index.batch_search(queries[0])
    assert len(results) == 2
    assert results[0].total == 1
    assert results[0].docs[0]["id"] == "rvl:1"
    assert results[1].total == 1
    assert results[1].docs[0]["id"] == "rvl:2"

    results = index.batch_search(
        queries[1],
        batch_size=2,
    )
    assert len(results) == 6

    # First (and only) result for the first query
    assert results[0].docs[0]["id"] == "rvl:1"

    # Second (and only) result for the second query
    assert results[1].docs[0]["id"] == "rvl:2"

    # Third query should have zero results because there is no baz
    assert results[2].total == 0

    # Then the pattern repeats
    assert results[3].docs[0]["id"] == "rvl:1"
    assert results[4].docs[0]["id"] == "rvl:2"
    assert results[5].total == 0


def test_batch_query(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    index.load(data, id_field="id")

    query = FilterQuery(filter_expression="@test:{foo}")
    results = index.batch_query([query])

    assert len(results) == 1
    assert results[0][0]["id"] == "rvl:1"


def test_batch_query_with_multiple_batches(index):
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    index.load(data, id_field="id")

    queries = [
        FilterQuery(filter_expression="@test:{foo}"),
        FilterQuery(filter_expression="@test:{bar}"),
    ]
    results = index.batch_query(queries, batch_size=1)
    assert len(results) == 2
    assert results[0][0]["id"] == "rvl:1"
    assert results[1][0]["id"] == "rvl:2"


@pytest.mark.parametrize("protocol", [2, 3])
def test_batch_query_returns_vectors_with_decode_responses(
    redis_url, redis_test_name, protocol
):
    name = redis_test_name("batch_decode")
    client = Redis.from_url(redis_url, protocol=protocol, decode_responses=True)
    index = SearchIndex.from_dict(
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
    index.create(overwrite=True, drop=True)
    try:
        # -0.1 encodes as 0xcd..., which is not valid UTF-8.
        vector = array_to_buffer([-0.1, 0.2, 0.3], "float32")
        index.load([{"id": "1", "test": "foo", "embedding": vector}], id_field="id")

        query = FilterQuery("@test:{foo}", return_fields=["test", "embedding"])
        (results,) = index.batch_query([query])

        assert [doc["test"] for doc in results] == ["foo"]
    finally:
        index.delete(drop=True)
        client.close()


def test_search_index_expire_keys(index):
    """Test that SearchIndex.expire_keys method properly sets expiration times on keys."""
    # Create the index and load some data
    index.create(overwrite=True, drop=True)
    data = [{"id": "1", "test": "foo"}, {"id": "2", "test": "bar"}]
    keys = index.load(data, id_field="id")

    # Set expiration on a single key
    index.expire_keys(keys[0], 60)
    ttl = index.client.ttl(keys[0])
    assert ttl > 0  # TTL should be positive
    assert ttl <= 60  # TTL should be 60 or less

    # Test no expiration on the other key
    ttl = index.client.ttl(keys[1])
    assert ttl == -1  # -1 means no expiration

    # Set expiration on multiple keys
    result = index.expire_keys(keys, 30)
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(r == 1 for r in result)  # All operations should return 1 (success)

    # Verify TTLs are set
    for key in keys:
        ttl = index.client.ttl(key)
        assert ttl > 0
        assert ttl <= 30


def test_search_index_validates_query_with_flat_algorithm(flat_index, sample_data):
    assert (
        flat_index.schema.fields["user_embedding"].attrs.algorithm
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
        flat_index.query(query)


def test_search_index_validates_query_with_hnsw_algorithm(hnsw_index, sample_data):
    assert (
        hnsw_index.schema.fields["user_embedding"].attrs.algorithm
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
    hnsw_index.query(query)


def test_search_index_json_validate_keeps_document(client, redis_test_name):
    """Validation converts values at their own path and stores the rest as is."""
    name = redis_test_name("json_validate")
    index = SearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": name, "storage_type": "json"},
            "fields": [
                {"name": "user", "type": "tag", "path": "$.metadata.user"},
                {"name": "age", "type": "numeric", "path": "$.metadata.age"},
                {"name": "tags", "type": "tag", "path": "$.tags[*]"},
            ],
        },
        redis_client=client,
        validate_on_load=True,
    )
    doc = {
        "id": "1",
        "metadata": {"user": "mary", "age": "42", "plan": "pro"},
        "tags": ["a", "b"],
    }
    original = deepcopy(doc)
    invalid = {"id": "2", "metadata": {"age": "unknown"}}

    index.create(overwrite=True, drop=True)
    try:
        index.load([doc], id_field="id")
        with pytest.raises(SchemaValidationError):
            index.load([invalid], id_field="id")

        assert doc == original
        assert index.fetch("1") == {
            "id": "1",
            "metadata": {"user": "mary", "age": 42, "plan": "pro"},
            "tags": ["a", "b"],
        }
        assert index.fetch("2") is None
        assert index.query(FilterQuery(filter_expression=Num("age") == 42))
    finally:
        index.delete(drop=True)


@pytest.mark.parametrize("ttl", [None, 30])
def test_search_index_load_with_ttl(index, ttl):
    """Test that TTL is correctly set on keys when using load() with ttl parameter."""
    index.create(overwrite=True, drop=True)

    # Load test data with TTL parameter
    data = [{"id": "1", "test": "foo"}]
    keys = index.load(data, id_field="id", ttl=ttl)

    # Check TTL on the loaded key
    key_ttl = index.client.ttl(keys[0])

    if ttl is None:
        # No TTL set, should return -1
        assert key_ttl == -1
    else:
        # TTL should be set and close to the expected value
        assert key_ttl > 0
        assert abs(key_ttl - ttl) <= 5
