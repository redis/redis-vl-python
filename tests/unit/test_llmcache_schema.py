import json
import re

import pytest
from pydantic import ValidationError

from redisvl.extensions.cache.llm import CacheEntry, CacheHit
from redisvl.extensions.cache.llm.schema import (
    SemanticCacheIndexSchema,
    validate_vector_index_config,
)
from redisvl.extensions.constants import CACHE_VECTOR_FIELD_NAME
from redisvl.redis.utils import array_to_buffer, hashify
from redisvl.schema.fields import (
    CompressionType,
    VectorDataType,
    VectorDistanceMetric,
    VectorIndexAlgorithm,
)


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


def _cache_schema(vector_index_config=None):
    return SemanticCacheIndexSchema.from_params(
        "cache", "cache", 768, "float32", vector_index_config
    )


def _cache_vector_attrs(vector_index_config=None):
    return _cache_schema(vector_index_config).fields[CACHE_VECTOR_FIELD_NAME].attrs


def test_cache_schema_still_defaults_to_flat():
    attrs = _cache_vector_attrs()
    assert attrs.algorithm == VectorIndexAlgorithm.FLAT
    assert attrs.dims == 768
    assert attrs.datatype == VectorDataType.FLOAT32
    assert attrs.distance_metric == VectorDistanceMetric.COSINE


@pytest.mark.parametrize(
    "config, expected",
    [
        (
            {"algorithm": "HNSW", "m": 32, "ef_construction": 400, "ef_runtime": 50},
            {"m": 32, "ef_construction": 400, "ef_runtime": 50},
        ),
        (
            {"algorithm": "svs-vamana", "graph_max_degree": 64, "compression": "LVQ8"},
            {"graph_max_degree": 64, "compression": CompressionType.LVQ8},
        ),
    ],
)
def test_cache_schema_takes_algorithm_settings(config, expected):
    original = dict(config)
    attrs = _cache_vector_attrs(config)
    assert attrs.algorithm == config["algorithm"].upper()
    assert {key: getattr(attrs, key) for key in expected} == expected
    # The cache still owns these.
    assert attrs.dims == 768
    assert attrs.distance_metric == VectorDistanceMetric.COSINE
    assert config == original


@pytest.mark.parametrize(
    "config, message",
    [
        ({"algorithm": "ivf"}, "Unknown vector_index_config algorithm 'ivf'"),
        (
            {"algorithm": "hnsw", "ef_constuction": 5},
            "hnsw setting in vector_index_config: ef_constuction",
        ),
        # No algorithm means FLAT, which has no m.
        ({"m": 16}, "flat setting in vector_index_config: m"),
        ({"algorithm": "hnsw", "dims": 3}, "Remove dims"),
        # Flex-only; other deployments refuse it at FT.CREATE.
        (
            {"algorithm": "hnsw", "rerank": True},
            "hnsw setting in vector_index_config: rerank",
        ),
        ({"algorithm": "hnsw", "m": "many"}, "not valid for hnsw: m:"),
        (
            {"algorithm": "svs-vamana", "compression": "LeanVec4x8", "reduce": 999},
            "not valid for svs-vamana: reduce (999) must be less than dims (768)",
        ),
    ],
)
def test_cache_schema_rejects_invalid_config(config, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        _cache_vector_attrs(config)


@pytest.mark.parametrize("config", ["hnsw", {"algorithm": 1}])
def test_cache_schema_rejects_config_of_wrong_type(config):
    with pytest.raises(TypeError):
        validate_vector_index_config(config)


def test_cache_schema_matches_index_that_does_not_report_ef_runtime():
    config = {"algorithm": "hnsw", "m": 32, "ef_runtime": 50, "epsilon": 0.05}
    # FT.INFO doesn't report ef_runtime or epsilon: they read back as defaults.
    read_back = _cache_schema(config).to_dict()
    vector = next(
        f for f in read_back["fields"] if f["name"] == CACHE_VECTOR_FIELD_NAME
    )
    vector["attrs"].update(ef_runtime=10, epsilon=0.01)
    existing = SemanticCacheIndexSchema.from_dict(read_back)

    assert _cache_schema(config).matches_existing(existing)


@pytest.mark.parametrize("existing_config", [None, {"algorithm": "hnsw", "m": 16}])
def test_cache_schema_does_not_match_other_algorithm_or_m(existing_config):
    wanted = _cache_schema({"algorithm": "hnsw", "m": 32})
    assert not wanted.matches_existing(_cache_schema(existing_config))
