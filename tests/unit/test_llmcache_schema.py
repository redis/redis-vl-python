import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from redisvl.extensions.cache.llm import CacheEntry, CacheHit, SemanticCache
from redisvl.extensions.cache.llm.schema import SemanticCacheIndexSchema
from redisvl.extensions.constants import CACHE_VECTOR_FIELD_NAME
from redisvl.redis.utils import array_to_buffer, hashify
from redisvl.schema.fields import (
    VectorDataType,
    VectorDistanceMetric,
    VectorIndexAlgorithm,
)
from redisvl.utils.vectorize.base import BaseVectorizer


def test_valid_cache_entry_creation():
    entry = CacheEntry(
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        prompt_vector=[0.1, 0.2, 0.3],
    )
    assert entry.entry_id == hashify("What is AI?")
    assert entry.prompt == "What is AI?"
    assert entry.response == "AI is artificial intelligence."
    assert entry.prompt_vector == [0.1, 0.2, 0.3]


def test_cache_entry_with_given_entry_id():
    entry = CacheEntry(
        entry_id="custom_id",
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        prompt_vector=[0.1, 0.2, 0.3],
    )
    assert entry.entry_id == "custom_id"


def test_cache_entry_with_invalid_metadata():
    with pytest.raises(ValidationError):
        CacheEntry(
            prompt="What is AI?",
            response="AI is artificial intelligence.",
            prompt_vector=[0.1, 0.2, 0.3],
            metadata="invalid_metadata",
        )


def test_cache_entry_to_dict():
    entry = CacheEntry(
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        prompt_vector=[0.1, 0.2, 0.3],
        metadata={"author": "John"},
        filters={"category": "technology"},
    )
    result = entry.to_dict(dtype="float32")
    assert result["entry_id"] == hashify("What is AI?", {"category": "technology"})
    assert result["metadata"] == json.dumps({"author": "John"})
    assert result["prompt_vector"] == array_to_buffer([0.1, 0.2, 0.3], "float32")
    assert result["category"] == "technology"
    assert "filters" not in result


def test_valid_cache_hit_creation():
    hit = CacheHit(
        entry_id="entry_1",
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        vector_distance=0.1,
        inserted_at=1625819123.123,
        updated_at=1625819123.123,
    )
    assert hit.entry_id == "entry_1"
    assert hit.prompt == "What is AI?"
    assert hit.response == "AI is artificial intelligence."
    assert hit.vector_distance == 0.1
    assert hit.inserted_at == hit.updated_at == 1625819123.123


def test_cache_hit_with_serialized_metadata():
    hit = CacheHit(
        entry_id="entry_1",
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        vector_distance=0.1,
        inserted_at=1625819123.123,
        updated_at=1625819123.123,
        metadata=json.dumps({"author": "John"}),
    )
    assert hit.metadata == {"author": "John"}


def test_cache_hit_to_dict():
    hit = CacheHit(
        entry_id="entry_1",
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        vector_distance=0.1,
        inserted_at=1625819123.123,
        updated_at=1625819123.123,
        filters={"category": "technology"},
    )
    result = hit.to_dict()
    assert result["entry_id"] == "entry_1"
    assert result["prompt"] == "What is AI?"
    assert result["response"] == "AI is artificial intelligence."
    assert result["vector_distance"] == 0.1
    assert result["category"] == "technology"
    assert "filters" not in result


def test_cache_entry_with_empty_optional_fields():
    entry = CacheEntry(
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        prompt_vector=[0.1, 0.2, 0.3],
    )
    result = entry.to_dict(dtype="float32")
    assert "metadata" not in result
    assert "filters" not in result


def test_cache_hit_with_empty_optional_fields():
    hit = CacheHit(
        entry_id="entry_1",
        prompt="What is AI?",
        response="AI is artificial intelligence.",
        vector_distance=0.1,
        inserted_at=1625819123.123,
        updated_at=1625819123.123,
    )
    result = hit.to_dict()
    assert "metadata" not in result
    assert "filters" not in result


def test_semantic_cache_schema_defaults_to_flat():
    schema = SemanticCacheIndexSchema.from_params(
        name="llmcache", prefix="llmcache", vector_dims=384, dtype="float32"
    )
    attrs = schema.fields[CACHE_VECTOR_FIELD_NAME].attrs
    assert attrs.algorithm == VectorIndexAlgorithm.FLAT
    assert attrs.dims == 384
    assert attrs.datatype == VectorDataType.FLOAT32
    assert attrs.distance_metric == VectorDistanceMetric.COSINE


def test_semantic_cache_schema_accepts_hnsw_config():
    schema = SemanticCacheIndexSchema.from_params(
        name="llmcache",
        prefix="llmcache",
        vector_dims=384,
        dtype="float32",
        vector_index_config={
            "algorithm": "hnsw",
            "m": 32,
            "ef_construction": 250,
            "ef_runtime": 20,
            "epsilon": 0.02,
            "initial_cap": 1000,
        },
    )
    attrs = schema.fields[CACHE_VECTOR_FIELD_NAME].attrs
    assert attrs.algorithm == VectorIndexAlgorithm.HNSW
    assert attrs.m == 32
    assert attrs.ef_construction == 250
    assert attrs.ef_runtime == 20
    assert attrs.epsilon == 0.02
    assert attrs.initial_cap == 1000


def test_semantic_cache_schema_accepts_flat_block_size():
    schema = SemanticCacheIndexSchema.from_params(
        name="llmcache",
        prefix="llmcache",
        vector_dims=128,
        dtype="float16",
        vector_index_config={"algorithm": "flat", "block_size": 512},
    )
    attrs = schema.fields[CACHE_VECTOR_FIELD_NAME].attrs
    assert attrs.algorithm == VectorIndexAlgorithm.FLAT
    assert attrs.block_size == 512


@pytest.mark.parametrize(
    ("bad_config", "exc_type"),
    [
        ("hnsw", TypeError),
        ({"algorithm": "svs-vamana"}, ValueError),
        ({"algorithm": "unknown"}, ValueError),
        ({"algorithm": "flat", "m": 16}, ValueError),
        ({"algorithm": "hnsw", "unknown_param": 1}, ValueError),
        ({"algorithm": "hnsw", "dims": 128}, ValueError),
        ({"algorithm": "hnsw", "datatype": "float16"}, ValueError),
        ({"algorithm": "hnsw", "distance_metric": "l2"}, ValueError),
        ({"algorithm": "hnsw", "m": "not-an-int"}, ValidationError),
    ],
)
def test_semantic_cache_rejects_invalid_vector_index_config(
    bad_config, exc_type, monkeypatch
):
    monkeypatch.setattr(
        "redisvl.extensions.cache.llm.semantic.HFTextVectorizer",
        Mock(side_effect=AssertionError("default vectorizer loaded")),
    )
    with pytest.raises(exc_type):
        SemanticCache(vector_index_config=bad_config)


def test_semantic_cache_passes_hnsw_config_to_index_schema(monkeypatch):
    class StubVectorizer(BaseVectorizer):
        def embed(self, text: str, **kwargs):
            return [0.1, 0.2, 0.3, 0.4]

        async def aembed(self, text: str, **kwargs):
            return [0.1, 0.2, 0.3, 0.4]

        def embed_many(self, texts, **kwargs):
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        async def aembed_many(self, texts, **kwargs):
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    captured = {}

    class StubSearchIndex:
        def __init__(self, schema, **kwargs):
            captured["schema"] = schema
            self.schema = schema

    monkeypatch.setattr(
        "redisvl.extensions.cache.llm.semantic.SearchIndex", StubSearchIndex
    )
    monkeypatch.setattr(
        "redisvl.extensions.cache.base.RedisConnectionFactory.get_redis_connection",
        lambda **kwargs: Mock(),
    )

    cache = SemanticCache(
        name="hnsw_cache",
        vectorizer=StubVectorizer(model="stub", dims=4, dtype="float32"),
        create_index=False,
        vector_index_config={
            "algorithm": "hnsw",
            "m": 24,
            "ef_construction": 300,
            "ef_runtime": 15,
        },
    )

    attrs = cache.index.schema.fields[CACHE_VECTOR_FIELD_NAME].attrs
    assert attrs.algorithm == VectorIndexAlgorithm.HNSW
    assert attrs.m == 24
    assert attrs.ef_construction == 300
    assert attrs.ef_runtime == 15
