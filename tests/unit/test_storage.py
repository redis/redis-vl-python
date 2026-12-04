from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from redisvl.exceptions import SchemaValidationError
from redisvl.index.storage import BaseStorage, HashStorage, JsonStorage
from redisvl.schema import IndexSchema


def test_hash_storage_builds_an_encodable_mapping():
    client = MagicMock()
    obj = {"text": "value", "count": 1, "vector": b"data"}

    HashStorage._set(client, "key", obj)

    client.hset.assert_called_once_with(name="key", mapping=obj)


def test_hash_storage_rejects_unencodable_values():
    with pytest.raises(TypeError, match="unsupported value type object"):
        HashStorage._mapping({"field": object()})


@pytest.fixture
def sample_hash_schema():
    """Create a sample schema with HASH storage for testing."""
    schema_dict = {
        "index": {
            "name": "test-hash-index",
            "prefix": "test",
            "key_separator": ":",
            "storage_type": "hash",
        },
        "fields": [
            {"name": "test_id", "type": "tag"},
            {"name": "title", "type": "text"},
            {"name": "user", "type": "tag"},
            {"name": "rating", "type": "numeric"},
            {"name": "location", "type": "geo"},
            {
                "name": "embedding",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": 4,
                    "datatype": "float32",
                    "distance_metric": "cosine",
                },
            },
            {
                "name": "int_vector",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": 3,
                    "datatype": "int8",
                    "distance_metric": "l2",
                },
            },
        ],
    }
    return IndexSchema.from_dict(schema_dict)


@pytest.fixture
def sample_json_schema():
    """Create a sample schema with JSON storage for testing."""
    schema_dict = {
        "index": {
            "name": "test-json-index",
            "prefix": "test",
            "key_separator": ":",
            "storage_type": "json",
        },
        "fields": [
            {"name": "test_id", "type": "tag"},
            {"name": "user", "type": "tag"},
            {"name": "title", "type": "text"},
            {"name": "rating", "type": "numeric"},
            {"name": "location", "type": "geo"},
            {
                "name": "embedding",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": 4,
                    "datatype": "float32",
                    "distance_metric": "cosine",
                },
            },
            {
                "name": "int_vector",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": 3,
                    "datatype": "int8",
                    "distance_metric": "l2",
                },
            },
        ],
    }
    return IndexSchema.from_dict(schema_dict)


@pytest.fixture(params=[JsonStorage, HashStorage])
def storage_instance(request, sample_hash_schema, sample_json_schema):
    StorageClass = request.param
    if isinstance(StorageClass, JsonStorage):
        return StorageClass(index_schema=sample_json_schema)
    return StorageClass(index_schema=sample_hash_schema)


def test_key_formatting(storage_instance):
    key = "1234"
    generated_key = storage_instance._key(key, "", "")
    assert generated_key == key, "The generated key does not match the expected format."
    generated_key = storage_instance._key(key, "", ":")
    assert generated_key == key, "The generated key does not match the expected format."
    generated_key = storage_instance._key(key, "test", ":")
    assert (
        generated_key == f"test:{key}"
    ), "The generated key does not match the expected format."


def test_create_key(storage_instance):
    id_field = "id"
    obj = {id_field: "1234"}
    expected_key = f"{storage_instance.index_schema.index.prefix}{storage_instance.index_schema.index.key_separator}{obj[id_field]}"
    generated_key = storage_instance._create_key(obj, id_field)
    assert (
        generated_key == expected_key
    ), "The generated key does not match the expected format."


def test_validate_success(storage_instance):
    try:
        storage_instance._validate(
            {"test_id": "1234", "rating": 5, "user": "john", "title": "engineer"}
        )
    except Exception as e:
        pytest.fail(f"_validate should not raise an exception here, but raised {e}")


def test_validate_failure(storage_instance):
    data = {"title": 5}
    with pytest.raises(ValidationError):
        storage_instance._validate(data)

    data = {"user": [1]}
    with pytest.raises(ValidationError):
        storage_instance._validate(data)


def test_validate_preprocess_and_validate_failure(storage_instance):
    data = {"title": 5}
    data == storage_instance._preprocess_and_validate_objects(
        objects=[data], validate=False
    )
    with pytest.raises(SchemaValidationError):
        storage_instance._preprocess_and_validate_objects(objects=[data], validate=True)

    data = {"user": [1]}
    data == storage_instance._preprocess_and_validate_objects(
        objects=[data], validate=False
    )
    with pytest.raises(SchemaValidationError):
        storage_instance._preprocess_and_validate_objects(objects=[data], validate=True)


def test_preprocess(storage_instance):
    data = {"key": "value"}
    preprocessed_data = storage_instance._preprocess(obj=data, preprocess=None)
    assert preprocessed_data == data

    def fn(d):
        d["foo"] = "bar"
        return d

    preprocessed_data = storage_instance._preprocess(obj=data, preprocess=fn)
    assert "foo" in preprocessed_data
    assert preprocessed_data["foo"] == "bar"


class _RecordingPipeline:
    """A pipeline that answers HGETALL from a dict, as redis-py would."""

    def __init__(self, store):
        self.store = store
        self.queued = []
        self.batches = []

    def _queue(self, key):
        self.queued.append(key)

    def _run(self):
        self.batches.append(list(self.queued))
        replies = [self.store.get(key, {}) for key in self.queued]
        self.queued.clear()
        return replies


class _SyncPipeline(_RecordingPipeline):
    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def hgetall(self, key):
        self._queue(key)

    def execute(self):
        return self._run()


class _AsyncPipeline(_RecordingPipeline):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def hgetall(self, key):
        self._queue(key)

    async def execute(self):
        return self._run()


@pytest.mark.parametrize("is_async", [False, True], ids=["get", "aget"])
async def test_hash_storage_get_keeps_a_none_placeholder_per_missing_key(
    is_async, sample_hash_schema
):
    store = {"k1": {b"f": b"1"}, "k2": {b"f": b"2"}}
    pipe = (_AsyncPipeline if is_async else _SyncPipeline)(store)
    client = MagicMock()
    client.pipeline.return_value = pipe
    keys = ["k1", "missing", "k1", "k2", "missing"]
    storage = HashStorage(index_schema=sample_hash_schema)

    if is_async:
        result = await storage.aget(client, keys, batch_size=2)
    else:
        result = storage.get(client, keys, batch_size=2)

    assert result == [{"f": "1"}, None, {"f": "1"}, {"f": "2"}, None]
    assert pipe.batches == [["k1", "missing"], ["k1", "k2"], ["missing"]]


ITERABLE_SCHEMA = IndexSchema.from_dict(
    {
        "index": {"name": "t", "prefix": "t"},
        "fields": [{"name": "title", "type": "text"}],
    }
)
ITERABLE_OBJS = [{"title": "a"}, {"title": "b"}]


async def test_write_accepts_single_pass_iterables():
    storage = HashStorage(index_schema=ITERABLE_SCHEMA)
    keys = ["t:1", "t:2"]
    assert storage.write(MagicMock(), iter(ITERABLE_OBJS), keys=iter(keys)) == keys
    client = MagicMock()
    client.pipeline.return_value.__aenter__.return_value = AsyncMock()
    assert await storage.awrite(client, iter(ITERABLE_OBJS), keys=iter(keys)) == keys


@pytest.mark.parametrize("keys", [[], ["t:1"], ["t:1", "t:2", "t:3"]])
async def test_write_rejects_mismatched_keys_before_writing(keys):
    storage, client = HashStorage(index_schema=ITERABLE_SCHEMA), MagicMock()
    with pytest.raises(ValueError, match="Length of keys"):
        storage.write(client, iter(ITERABLE_OBJS), keys=iter(keys))
    with pytest.raises(ValueError, match="Length of keys"):
        await storage.awrite(client, iter(ITERABLE_OBJS), keys=iter(keys))
    client.pipeline.assert_not_called()


async def _resolved():
    return None


class _WriteRecorder:
    """A pipeline that records each queued write and each execute, in order."""

    def __init__(self, is_async):
        self.is_async = is_async
        self.events = []

    def _record(self, event):
        self.events.append(event)
        return _resolved() if self.is_async else None

    def hset(self, *args, **kwargs):
        return self._record("set")

    def json(self):
        return SimpleNamespace(set=lambda *args, **kwargs: self._record("set"))

    def execute(self):
        return self._record("execute")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


@pytest.mark.parametrize("storage_cls", [HashStorage, JsonStorage])
@pytest.mark.parametrize("is_async", [False, True], ids=["write", "awrite"])
async def test_write_executes_every_batch_when_count_is_a_multiple(
    storage_cls, is_async
):
    pipe = _WriteRecorder(is_async)
    client = MagicMock()
    client.pipeline.return_value = pipe
    storage = storage_cls(index_schema=ITERABLE_SCHEMA)
    objects = [{"title": t} for t in "abcd"]
    keys = [f"t:{i}" for i in range(4)]

    if is_async:
        written = await storage.awrite(client, objects, keys=keys, batch_size=2)
    else:
        written = storage.write(client, objects, keys=keys, batch_size=2)

    assert written == keys
    # Each batch of two is executed once, with no trailing empty execute.
    assert pipe.events == ["set", "set", "execute"] * 2
