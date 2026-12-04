from types import SimpleNamespace
from typing import Any

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError

from redisvl.exceptions import RedisVLError, SchemaValidationError
from redisvl.mcp.config import MCPConfig
from redisvl.mcp.errors import MCPErrorCode, RedisVLMCPError
from redisvl.mcp.runtime import BindingRuntime
from redisvl.mcp.tools.upsert import register_upsert_tool, upsert_records
from redisvl.redis.utils import array_to_buffer
from redisvl.schema import IndexSchema


def _schema(
    storage_type: str = "hash", *, include_vector_field: bool = True
) -> IndexSchema:
    fields: list[dict[str, Any]] = [
        {"name": "content", "type": "text"},
        {"name": "category", "type": "tag"},
    ]
    if include_vector_field:
        fields.append(
            {
                "name": "embedding",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": 3,
                    "distance_metric": "cosine",
                    "datatype": "float32",
                },
            }
        )

    return IndexSchema.from_dict(
        {
            "index": {
                "name": "docs-index",
                "prefix": "doc",
                "storage_type": storage_type,
            },
            "fields": fields,
        }
    )


def _config(
    storage_type: str = "hash",
    *,
    search_type: str = "vector",
    include_vector_field: bool = True,
    include_vectorizer: bool = True,
    include_embed_source: bool = True,
    max_upsert_records: int = 5,
    skip_embedding_if_present: bool = True,
) -> MCPConfig:
    runtime = {
        "text_field_name": "content",
        "default_limit": 2,
        "max_limit": 5,
        "max_upsert_records": max_upsert_records,
        "skip_embedding_if_present": skip_embedding_if_present,
    }
    if include_vector_field:
        runtime["vector_field_name"] = "embedding"
    if include_embed_source:
        runtime["default_embed_text_field"] = "content"

    binding = {
        "redis_name": "docs-index",
        "search": {"type": search_type},
        "runtime": runtime,
    }
    if include_vectorizer:
        binding["vectorizer"] = {"class": "FakeVectorizer", "model": "test-model"}

    return MCPConfig.model_validate(
        {
            "server": {"redis_url": "redis://localhost:6379"},
            "indexes": {"knowledge": binding},
        }
    )


class FakeVectorizer:
    def __init__(self):
        self.aembed_many_calls = []
        self.embed_many_calls = []
        self.aembed_calls = []
        self.embed_calls = []

    async def aembed_many(self, contents: list[str], **kwargs):
        self.aembed_many_calls.append((contents, kwargs))
        return [
            [float(index), float(index), float(index)]
            for index, _ in enumerate(contents, start=1)
        ]

    def embed_many(self, contents: list[str], **kwargs):
        self.embed_many_calls.append((contents, kwargs))
        return [[9.0, 9.0, 9.0] for _ in contents]

    async def aembed(self, content: str, **kwargs):
        self.aembed_calls.append((content, kwargs))
        return [8.0, 8.0, 8.0]

    def embed(self, content: str, **kwargs):
        self.embed_calls.append((content, kwargs))
        return [7.0, 7.0, 7.0]


class FallbackBatchVectorizer(FakeVectorizer):
    async def aembed_many(self, contents: list[str], **kwargs):
        raise NotImplementedError


class FakeIndex:
    def __init__(
        self, storage_type: str = "hash", *, include_vector_field: bool = True
    ):
        self.schema = _schema(storage_type, include_vector_field=include_vector_field)
        self.load_calls = []
        self.keys_to_return = ["doc:1"]
        self.load_exception = None

    async def load(self, data, id_field=None, **kwargs):
        materialized = list(data)
        self.load_calls.append(
            {
                "data": materialized,
                "id_field": id_field,
                "kwargs": kwargs,
            }
        )
        if self.load_exception is not None:
            raise self.load_exception
        return self.keys_to_return


class FakeServer:
    def __init__(
        self,
        *,
        storage_type: str = "hash",
        search_type: str = "vector",
        include_vector_field: bool = True,
        include_vectorizer: bool = True,
        include_embed_source: bool = True,
        max_upsert_records: int = 5,
        skip_embedding_if_present: bool = True,
        vectorizer: FakeVectorizer | None = None,
        effective_read_only: bool = False,
    ):
        self.config = _config(
            storage_type,
            search_type=search_type,
            include_vector_field=include_vector_field,
            include_vectorizer=include_vectorizer,
            include_embed_source=include_embed_source,
            max_upsert_records=max_upsert_records,
            skip_embedding_if_present=skip_embedding_if_present,
        )
        self.mcp_settings = SimpleNamespace(tool_upsert_description=None)
        self.index = FakeIndex(storage_type, include_vector_field=include_vector_field)
        self.vectorizer = vectorizer or FakeVectorizer() if include_vectorizer else None
        self.registered_tools = []
        self.effective_read_only = effective_read_only
        self.resolved_index_ids: list[str | None] = []

    def resolve_binding(self, index_id=None):
        self.resolved_index_ids.append(index_id)
        if index_id is not None and index_id != "knowledge":
            raise RedisVLMCPError(
                f"Unknown index '{index_id}'; available: knowledge",
                code=MCPErrorCode.INVALID_REQUEST,
                retryable=False,
            )
        return BindingRuntime(
            binding_id="knowledge",
            binding=self.config.indexes["knowledge"],
            index=self.index,
            schema=self.index.schema,
            vectorizer=self.vectorizer,
            supports_native_hybrid_search=False,
            effective_read_only=self.effective_read_only,
        )

    async def run_guarded(
        self, operation_name: str, awaitable: Any, *, timeout_seconds=None
    ):
        return await awaitable

    def tool(self, name=None, description=None, **kwargs):
        def decorator(fn):
            self.registered_tools.append(
                {
                    "name": name,
                    "description": description,
                    "fn": fn,
                }
            )
            return fn

        return decorator


@pytest.mark.asyncio
async def test_upsert_records_generates_missing_vectors_and_serializes_hash_vectors():
    server = FakeServer(storage_type="hash")
    server.index.keys_to_return = ["doc:alpha", "doc:beta"]

    response = await upsert_records(
        server,
        records=[
            {"id": "alpha", "content": "alpha doc", "category": "science"},
            {"id": "beta", "content": "beta doc", "category": "health"},
        ],
        id_field="id",
    )

    assert response == {
        "index": "knowledge",
        "status": "success",
        "keys_upserted": 2,
        "keys": ["doc:alpha", "doc:beta"],
    }
    assert server.vectorizer.aembed_many_calls == [(["alpha doc", "beta doc"], {})]
    assert len(server.index.load_calls) == 1
    loaded_records = server.index.load_calls[0]["data"]
    assert loaded_records[0]["embedding"] == array_to_buffer([1.0, 1.0, 1.0], "float32")
    assert loaded_records[1]["embedding"] == array_to_buffer([2.0, 2.0, 2.0], "float32")
    assert server.index.load_calls[0]["id_field"] == "id"


@pytest.mark.asyncio
async def test_upsert_records_preserves_supplied_vectors_when_skip_embedding_if_present():
    server = FakeServer(storage_type="hash", skip_embedding_if_present=True)

    existing_vector = [0.1, 0.2, 0.3]
    await upsert_records(
        server,
        records=[
            {"id": "alpha", "content": "alpha doc", "embedding": existing_vector},
            {"id": "beta", "content": "beta doc"},
        ],
        id_field="id",
    )

    loaded_records = server.index.load_calls[0]["data"]
    assert loaded_records[0]["embedding"] == array_to_buffer(existing_vector, "float32")
    assert loaded_records[1]["embedding"] == array_to_buffer([1.0, 1.0, 1.0], "float32")
    assert server.vectorizer.aembed_many_calls == [(["beta doc"], {})]


@pytest.mark.asyncio
async def test_upsert_records_deep_copies_nested_values_before_loading():
    server = FakeServer(storage_type="json", skip_embedding_if_present=True)
    original_embedding = [0.1, 0.2, 0.3]
    records = [{"id": "alpha", "content": "alpha doc", "embedding": original_embedding}]

    await upsert_records(server, records=records, id_field="id")

    loaded_record = server.index.load_calls[0]["data"][0]
    assert loaded_record["embedding"] == original_embedding
    assert loaded_record["embedding"] is not original_embedding

    loaded_record["embedding"][0] = 9.9
    assert records[0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_upsert_records_supports_plain_writes_without_vector_configuration():
    server = FakeServer(
        storage_type="hash",
        search_type="fulltext",
        include_vector_field=False,
        include_vectorizer=False,
        include_embed_source=False,
    )

    response = await upsert_records(
        server,
        records=[{"id": "alpha", "content": "alpha doc", "category": "science"}],
        id_field="id",
    )

    assert response["keys_upserted"] == 1
    assert server.index.load_calls[0]["data"][0] == {
        "id": "alpha",
        "content": "alpha doc",
        "category": "science",
    }


@pytest.mark.asyncio
async def test_upsert_records_requires_supplied_vectors_without_server_side_embedding():
    server = FakeServer(
        storage_type="hash",
        search_type="fulltext",
        include_vectorizer=False,
        include_embed_source=False,
    )

    with pytest.raises(RedisVLMCPError, match="embedding") as exc_info:
        await upsert_records(
            server,
            records=[{"id": "alpha", "content": "alpha doc"}],
            id_field="id",
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.index.load_calls == []


@pytest.mark.asyncio
async def test_upsert_records_rejects_skip_embedding_false_without_server_side_embedding():
    server = FakeServer(
        storage_type="hash",
        search_type="fulltext",
        include_vectorizer=False,
        include_embed_source=False,
    )

    # The caller asks for vectors to be regenerated, which nothing here can do.
    # Keeping the supplied vector instead would silently ignore the request.
    with pytest.raises(
        RedisVLMCPError, match="skip_embedding_if_present=false requires"
    ) as exc_info:
        await upsert_records(
            server,
            records=[{"id": "alpha", "content": "alpha doc", "embedding": [0.1] * 3}],
            id_field="id",
            skip_embedding_if_present=False,
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.index.load_calls == []


@pytest.mark.asyncio
async def test_upsert_records_accepts_supplied_vectors_without_server_side_embedding():
    server = FakeServer(
        storage_type="hash",
        search_type="fulltext",
        include_vectorizer=False,
        include_embed_source=False,
    )

    response = await upsert_records(
        server,
        records=[
            {
                "id": "alpha",
                "content": "alpha doc",
                "category": "science",
                "embedding": [0.1, 0.2, 0.3],
            }
        ],
        id_field="id",
    )

    assert response["keys_upserted"] == 1
    loaded_record = server.index.load_calls[0]["data"][0]
    assert loaded_record["embedding"] == array_to_buffer([0.1, 0.2, 0.3], "float32")
    assert server.vectorizer is None


@pytest.mark.asyncio
async def test_upsert_records_rejects_invalid_hash_vector_dimensions_before_serializing():
    server = FakeServer(storage_type="hash", skip_embedding_if_present=True)

    with pytest.raises(
        RedisVLMCPError, match="must have 3 dimensions, got 2"
    ) as exc_info:
        await upsert_records(
            server,
            records=[{"id": "alpha", "content": "alpha doc", "embedding": [0.1, 0.2]}],
            id_field="id",
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.index.load_calls == []
    assert server.vectorizer.aembed_many_calls == []


@pytest.mark.asyncio
async def test_upsert_records_overwrites_supplied_vectors_when_skip_embedding_if_present_false():
    server = FakeServer(storage_type="hash", skip_embedding_if_present=True)

    await upsert_records(
        server,
        records=[{"id": "alpha", "content": "alpha doc", "embedding": [0.1, 0.2, 0.3]}],
        id_field="id",
        skip_embedding_if_present=False,
    )

    loaded_record = server.index.load_calls[0]["data"][0]
    assert loaded_record["embedding"] == array_to_buffer([1.0, 1.0, 1.0], "float32")
    assert server.vectorizer.aembed_many_calls == [(["alpha doc"], {})]


@pytest.mark.asyncio
async def test_upsert_records_uses_batch_fallback_when_aembed_many_is_not_implemented():
    server = FakeServer(vectorizer=FallbackBatchVectorizer())

    await upsert_records(
        server,
        records=[{"content": "alpha doc"}],
    )

    loaded_record = server.index.load_calls[0]["data"][0]
    assert loaded_record["embedding"] == array_to_buffer([9.0, 9.0, 9.0], "float32")
    assert server.vectorizer.embed_many_calls == [(["alpha doc"], {})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_kwargs", "message"),
    [
        ({"records": []}, "records must be a non-empty list"),
        ({"records": "bad"}, "records must be a non-empty list"),
        ({"records": [1]}, "records must contain only objects"),
        (
            {"records": [{"content": "alpha"}], "id_field": "id"},
            "id_field 'id' must exist",
        ),
        ({"records": [{"id": "a"}], "id_field": ""}, "id_field must be a non-empty"),
        ({"records": [{"id": "a"}], "id_field": 1}, "id_field must be a non-empty"),
        (
            {"records": [{"content": "alpha"}], "skip_embedding_if_present": "no"},
            "skip_embedding_if_present must be a boolean",
        ),
    ],
)
async def test_upsert_records_rejects_invalid_request_shapes(request_kwargs, message):
    server = FakeServer()

    with pytest.raises(RedisVLMCPError, match=message) as exc_info:
        await upsert_records(server, **request_kwargs)

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.index.load_calls == []


@pytest.mark.asyncio
async def test_upsert_records_rejects_batches_above_runtime_limit():
    server = FakeServer(max_upsert_records=1)

    with pytest.raises(
        RedisVLMCPError, match="must be less than or equal to 1"
    ) as exc_info:
        await upsert_records(
            server,
            records=[{"content": "alpha"}, {"content": "beta"}],
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST


@pytest.mark.asyncio
async def test_upsert_records_requires_configured_embed_source_when_embedding_needed():
    server = FakeServer()

    with pytest.raises(RedisVLMCPError, match="content") as exc_info:
        await upsert_records(
            server,
            records=[{"category": "science"}],
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST


@pytest.mark.asyncio
async def test_upsert_records_validates_non_vector_fields_before_embedding():
    server = FakeServer()

    with pytest.raises(RedisVLMCPError, match="category") as exc_info:
        await upsert_records(
            server,
            records=[{"content": "alpha doc", "category": ["science"]}],
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.vectorizer.aembed_many_calls == []
    assert server.index.load_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [b"binary", bytearray(b"binary")])
async def test_upsert_records_loads_binary_hash_values(value):
    server = FakeServer(storage_type="hash", skip_embedding_if_present=True)

    await upsert_records(
        server,
        records=[{"id": "doc-1", "content": "doc", "extra": value}],
        id_field="id",
    )

    assert server.index.load_calls[0]["data"][0]["extra"] == value


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, {"nested": 1}])
async def test_upsert_records_rejects_non_scalar_hash_values_before_load(value):
    server = FakeServer(storage_type="hash")

    with pytest.raises(RedisVLMCPError, match="note") as exc_info:
        await upsert_records(server, records=[{"content": "alpha doc", "note": value}])

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.index.load_calls == []


def _wrapped(cause: Exception) -> RedisVLError:
    error = RedisVLError("Failed to load data")
    error.__cause__ = cause
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize("id_field", [None, "id"])
@pytest.mark.parametrize(
    "error, code, retryable",
    [
        pytest.param(
            _wrapped(RedisConnectionError("down")),
            MCPErrorCode.BACKEND_UNAVAILABLE,
            True,
            id="lost-connection",
        ),
        pytest.param(
            TimeoutError(), MCPErrorCode.BACKEND_UNAVAILABLE, True, id="timeout"
        ),
        # Not worth retrying, but earlier commands in the pipeline may have run.
        pytest.param(
            _wrapped(ResponseError("WRONGTYPE")),
            MCPErrorCode.INTERNAL_ERROR,
            False,
            id="reply-error",
        ),
    ],
)
async def test_upsert_records_surfaces_partial_write_possible_on_backend_failures(
    id_field, error, code, retryable
):
    server = FakeServer()
    server.index.load_exception = error

    with pytest.raises(RedisVLMCPError) as exc_info:
        await upsert_records(
            server, records=[{"id": "a", "content": "alpha doc"}], id_field=id_field
        )

    assert exc_info.value.code == code
    assert exc_info.value.retryable is retryable
    assert exc_info.value.metadata["partial_write_possible"] is True
    assert "may already have been written" in str(exc_info.value)
    assert ("without id_field" in str(exc_info.value)) is (id_field is None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, code",
    [
        # load rejects bad records before it writes any.
        (SchemaValidationError("bad record", index=0), MCPErrorCode.INVALID_REQUEST),
        # run_guarded refuses before load runs.
        (RuntimeError("MCP server is not running"), MCPErrorCode.INTERNAL_ERROR),
    ],
)
async def test_upsert_records_does_not_warn_when_nothing_was_written(error, code):
    server = FakeServer()
    server.index.load_exception = error

    with pytest.raises(RedisVLMCPError) as exc_info:
        await upsert_records(server, records=[{"content": "alpha doc"}])

    assert exc_info.value.code == code
    assert "partial_write_possible" not in exc_info.value.metadata
    assert "written" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_upsert_records_defaults_to_sole_binding_when_index_omitted():
    server = FakeServer()

    response = await upsert_records(server, records=[{"content": "alpha doc"}])

    assert server.resolved_index_ids == [None]
    assert response["index"] == "knowledge"


@pytest.mark.asyncio
async def test_upsert_records_routes_to_named_index():
    server = FakeServer()

    response = await upsert_records(
        server, records=[{"content": "alpha doc"}], index="knowledge"
    )

    assert server.resolved_index_ids == ["knowledge"]
    assert response["index"] == "knowledge"


@pytest.mark.asyncio
async def test_upsert_records_rejects_unknown_index():
    server = FakeServer()

    with pytest.raises(RedisVLMCPError) as exc_info:
        await upsert_records(
            server, records=[{"content": "alpha doc"}], index="missing"
        )

    assert exc_info.value.code == MCPErrorCode.INVALID_REQUEST
    assert server.resolved_index_ids == ["missing"]
    assert server.index.load_calls == []


@pytest.mark.asyncio
async def test_upsert_records_rejects_writes_to_read_only_binding():
    server = FakeServer(effective_read_only=True)

    with pytest.raises(RedisVLMCPError, match="read-only") as exc_info:
        await upsert_records(server, records=[{"content": "alpha doc"}])

    assert exc_info.value.code == MCPErrorCode.FORBIDDEN
    # Write policy is enforced before any embedding or backend write.
    assert server.index.load_calls == []
    assert server.vectorizer.aembed_many_calls == []


def test_register_upsert_tool_wrapper_exposes_index_param():
    server = FakeServer()
    register_upsert_tool(server)

    annotations = server.registered_tools[0]["fn"].__annotations__
    assert "index" in annotations


def test_register_upsert_tool_uses_default_and_override_descriptions():
    default_server = FakeServer()
    register_upsert_tool(default_server)

    assert default_server.registered_tools[0]["name"] == "upsert-records"
    assert "Upsert records" in default_server.registered_tools[0]["description"]

    custom_server = FakeServer()
    custom_server.mcp_settings.tool_upsert_description = "Custom upsert description"
    register_upsert_tool(custom_server)

    assert (
        custom_server.registered_tools[0]["description"] == "Custom upsert description"
    )


@pytest.mark.asyncio
async def test_registered_upsert_tool_rejects_deprecated_embed_text_field_argument():
    server = FakeServer()
    register_upsert_tool(server)

    tool_fn = server.registered_tools[0]["fn"]

    with pytest.raises(TypeError):
        await tool_fn(records=[{"content": "alpha doc"}], embed_text_field="content")
