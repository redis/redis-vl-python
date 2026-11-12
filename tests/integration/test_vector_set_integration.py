"""Integration tests for VectorSet and AsyncVectorSet against Redis 8."""

import numpy as np
import pytest
import redis

from redisvl.exceptions import RedisModuleVersionError, RedisVLError
from redisvl.index import AsyncVectorSet, VectorSet
from redisvl.query import VectorSetQuery
from redisvl.query.filter import Num, Tag, Text, Timestamp
from tests.conftest import skip_if_redis_version_below

RECORDS = [
    {"id": "a", "vector": [1.0, 0.0, 0.0], "genre": "jazz", "year": 1959},
    {"id": "b", "vector": [0.9, 0.1, 0.0], "genre": "jazz", "year": 1971},
    {"id": "c", "vector": [0.0, 1.0, 0.0], "genre": "rock", "year": 1971},
    {"id": "d", "vector": [0.0, 0.0, 1.0], "genre": "pop", "year": 2001},
    # No genre attribute at all.
    {"id": "e", "vector": [0.5, 0.5, 0.0], "year": 1990},
    {"id": "f", "vector": [0.2, 0.0, 0.9], "genre": "it's", "title": 'say "hi"'},
    {"id": "g", "vector": [0.1, 0.9, 0.1], "genre": "été", "ts": 1700000000},
]


@pytest.fixture
def vector_set(client, redis_test_name):
    vs = VectorSet.from_dict(
        {"name": redis_test_name("vset"), "dims": 3}, redis_client=client
    )
    vs.delete()
    vs.load(RECORDS, batch_size=3)
    yield vs
    vs.delete()


def _ids(hits):
    return sorted(hit["id"] for hit in hits)


def _all(vs, filter_expression):
    return vs.query(
        VectorSetQuery(
            vector=[1, 0, 0],
            num_results=len(RECORDS),
            filter_expression=filter_expression,
        )
    )


def test_round_trip(vector_set):
    assert vector_set.exists()
    assert vector_set.count() == len(RECORDS)
    hits = vector_set.query(VectorSetQuery(vector=[1, 0, 0], num_results=3))
    assert [h["id"] for h in hits] == ["a", "b", "e"]
    assert hits[0]["score"] == pytest.approx(1.0)
    assert hits[0]["vector_distance"] == pytest.approx(0.0, abs=1e-6)
    assert hits[0]["attributes"] == {"genre": "jazz", "year": 1959}
    # Orthogonal vectors score 0.5, which is cosine distance 1.
    ortho = vector_set.query(VectorSetQuery(element="d", num_results=7))
    by_id = {h["id"]: h for h in ortho}
    assert by_id["a"]["score"] == pytest.approx(0.5, abs=1e-3)
    assert by_id["a"]["vector_distance"] == pytest.approx(1.0, abs=2e-3)

    assert vector_set.fetch("a") == {
        "id": "a",
        "attributes": {"genre": "jazz", "year": 1959},
    }
    assert vector_set.fetch("missing") is None
    assert vector_set.contains("c") and not vector_set.contains("missing")
    assert vector_set.drop(["a", "missing"]) == 1
    assert vector_set.count() == len(RECORDS) - 1
    assert vector_set.delete()
    assert not vector_set.exists()
    assert vector_set.count() == 0
    assert vector_set.query(VectorSetQuery(vector=[1, 0, 0])) == []


@pytest.mark.parametrize(
    "expr, expected",
    [
        (Tag("genre") == "jazz", ["a", "b"]),
        (Tag("genre") == ["rock", "pop"], ["c", "d"]),
        # Elements without the attribute never match, even under a negation.
        (Tag("genre") != "jazz", ["c", "d", "f", "g"]),
        (Num("year") == 1971, ["b", "c"]),
        (Num("year") != 1971, ["a", "d", "e"]),
        (Num("year") > 1971, ["d", "e"]),
        (Num("year") >= 1971, ["b", "c", "d", "e"]),
        (Num("year") < 1971, ["a"]),
        (Num("year") <= 1971, ["a", "b", "c"]),
        (Num("year").between(1960, 1995), ["b", "c", "e"]),
        (Num("year").between(1971, 1990, inclusive="neither"), []),
        ((Tag("genre") == "jazz") & (Num("year") > 1960), ["b"]),
        ((Tag("genre") == "pop") | (Num("year") < 1960), ["a", "d"]),
        (Tag("genre") == "it's", ["f"]),
        (Text("title") == 'say "hi"', ["f"]),
        (Tag("genre") == "été", ["g"]),
        (Timestamp("ts") >= 1700000000, ["g"]),
        (Tag("genre") == [], ["a", "b", "c", "d", "e", "f", "g"]),
        ('.genre in ["rock", "pop"]', ["c", "d"]),
    ],
)
def test_filters(vector_set, expr, expected):
    assert _ids(_all(vector_set, expr)) == expected


def test_or_with_a_missing_attribute_excludes_the_element(vector_set):
    # e lacks genre, so the whole expression is false for it even though its
    # year clause holds. This is the server's rule, documented in the guide.
    hits = _all(vector_set, (Tag("genre") == "jazz") | (Num("year") == 1990))
    assert _ids(hits) == ["a", "b"]


def test_upserts_replace_vectors_and_attributes_only_when_given(vector_set):
    assert vector_set.add("a", [0, 0, 1]) is False
    assert vector_set.fetch("a")["attributes"] == {"genre": "jazz", "year": 1959}
    top = vector_set.query(VectorSetQuery(vector=[0, 0, 1], num_results=1))
    assert top[0]["id"] in ("a", "d")
    vector_set.add("a", [0, 0, 1], {"genre": "blues"})
    assert vector_set.fetch("a")["attributes"] == {"genre": "blues"}
    assert vector_set.set_attributes("a", None)
    assert vector_set.fetch("a")["attributes"] == {}
    assert vector_set.set_attributes("missing", {"x": 1}) is False
    assert vector_set.add("new", [1, 1, 1]) is True


def test_query_options(vector_set):
    near = vector_set.query(
        VectorSetQuery(vector=[1, 0, 0], num_results=7, distance_threshold=0.1)
    )
    assert _ids(near) == ["a", "b"]
    assert all(h["vector_distance"] <= 0.1 for h in near)
    exact = vector_set.query(
        VectorSetQuery(
            vector=[1, 0, 0], num_results=3, exact=True, ef=50, return_attributes=False
        )
    )
    assert [h["id"] for h in exact] == ["a", "b", "e"]
    assert "attributes" not in exact[0]
    filtered = vector_set.query(
        VectorSetQuery(
            vector=[1, 0, 0],
            filter_expression=Num("year") > 1900,
            filter_ef=10_000,
            no_thread=True,
        )
    )
    assert _ids(filtered) == ["a", "b", "c", "d", "e"]


def test_batch_query(vector_set):
    results = vector_set.batch_query(
        [
            VectorSetQuery(vector=[0, 1, 0], num_results=1),
            VectorSetQuery(element="d", num_results=1, return_attributes=False),
        ]
    )
    assert [r[0]["id"] for r in results] == ["c", "d"]


def test_errors(vector_set, client, redis_test_name):
    with pytest.raises(RedisVLError, match="element not found"):
        vector_set.query(VectorSetQuery(element="missing"))
    with pytest.raises(ValueError, match="3 values"):
        vector_set.add("x", [1, 0])
    other = redis_test_name("not_a_vset")
    client.set(other, "plain string")
    try:
        wrong = VectorSet.from_dict({"name": other, "dims": 3}, redis_client=client)
        assert not wrong.exists()
        with pytest.raises(RedisVLError, match="not a vector set"):
            wrong.add("x", [1, 0, 0])
        with pytest.raises(RedisVLError, match="Refusing to delete"):
            wrong.delete()
        assert client.get(other) == b"plain string"
    finally:
        client.delete(other)


@pytest.mark.parametrize(
    "quantization, quant_type", [("noquant", "f32"), ("bin", "bin"), ("q8", "int8")]
)
def test_quantization_and_mismatch(client, redis_test_name, quantization, quant_type):
    name = redis_test_name(f"vset_{quantization}")
    vs = VectorSet.from_dict(
        {"name": name, "dims": 3, "quantization": quantization}, redis_client=client
    )
    vs.delete()
    try:
        vs.add("a", [0.123, 0.5, -0.25])
        assert vs.info()["quant-type"] == quant_type
        if quantization == "noquant":
            assert vs.fetch("a", with_vector=True)["vector"] == pytest.approx(
                [0.123, 0.5, -0.25], abs=1e-6
            )
        other = "q8" if quantization != "q8" else "noquant"
        mismatched = VectorSet.from_dict(
            {"name": name, "dims": 3, "quantization": other}, redis_client=client
        )
        with pytest.raises(RedisVLError, match="quantization mismatch"):
            mismatched.load([{"id": "b", "vector": [1, 0, 0]}])
    finally:
        vs.delete()


def test_reduce_and_from_existing(client, redis_test_name):
    name = redis_test_name("vset_reduce")
    vs = VectorSet.from_dict(
        {"name": name, "dims": 8, "reduce": 4, "quantization": "noquant", "m": 8},
        redis_client=client,
    )
    vs.delete()
    try:
        rng = np.random.default_rng(1)
        vs.load([{"id": str(i), "vector": rng.normal(size=8)} for i in range(20)])
        restored = VectorSet.from_existing(name, redis_client=client)
        assert restored.schema.dims == 8
        assert restored.schema.reduce == 4
        assert restored.schema.quantization.value == "noquant"
        assert restored.schema.m == 8
        assert restored.count() == 20
        restored.add("extra", rng.normal(size=8))
        assert vs.count() == 21
        with pytest.raises(RedisVLError, match="No vector set"):
            VectorSet.from_existing(redis_test_name("absent"), redis_client=client)
    finally:
        vs.delete()


def test_iter_ids(vector_set, client):
    try:
        skip_if_redis_version_below(client, "8.4.0")
    except pytest.skip.Exception:
        with pytest.raises(RedisModuleVersionError, match="8.4"):
            list(vector_set.iter_ids())
        return
    assert list(vector_set.iter_ids(batch_size=2)) == sorted(r["id"] for r in RECORDS)


def test_graph_search_recall_against_exact_scan(client, redis_test_name):
    name = redis_test_name("vset_recall")
    vs = VectorSet.from_dict({"name": name, "dims": 32}, redis_client=client)
    vs.delete()
    try:
        rng = np.random.default_rng(5)
        vectors = rng.normal(size=(2000, 32)).astype(np.float32)
        vs.load([{"id": str(i), "vector": v} for i, v in enumerate(vectors)])
        recalls = []
        for q in rng.normal(size=(20, 32)):
            approx = vs.query(VectorSetQuery(vector=q, num_results=10))
            exact = vs.query(VectorSetQuery(vector=q, num_results=10, exact=True))
            recalls.append(len(set(_ids(approx)) & set(_ids(exact))) / 10)
        # Q8 graph search against the exact scan over the same quantised
        # vectors; the default EF should find nearly all of them.
        assert np.mean(recalls) >= 0.9
    finally:
        vs.delete()


def test_resp3_client(redis_url, redis_test_name):
    resp3 = redis.Redis.from_url(redis_url, protocol=3)
    try:
        vs = VectorSet.from_dict(
            {"name": redis_test_name("vset_resp3"), "dims": 3}, redis_client=resp3
        )
        vs.delete()
        vs.load(RECORDS)
        hits = vs.query(
            VectorSetQuery(
                vector=[1, 0, 0],
                num_results=2,
                filter_expression=Tag("genre") == "jazz",
            )
        )
        assert [h["id"] for h in hits] == ["a", "b"]
        assert hits[0]["attributes"]["year"] == 1959
        assert vs.info()["quant-type"] == "int8"
        vs.delete()
    finally:
        resp3.close()


@pytest.mark.asyncio
async def test_async_round_trip(redis_url, redis_test_name):
    name = redis_test_name("avset")
    async with AsyncVectorSet.from_dict(
        {"name": name, "dims": 3}, redis_url=redis_url
    ) as vs:
        await vs.delete()
        try:
            assert await vs.load(RECORDS, batch_size=4) == [r["id"] for r in RECORDS]
            assert await vs.exists()
            assert await vs.count() == len(RECORDS)
            hits = await vs.query(
                VectorSetQuery(
                    vector=[1, 0, 0],
                    num_results=7,
                    filter_expression=Tag("genre") == "jazz",
                )
            )
            assert [h["id"] for h in hits] == ["a", "b"]
            batch = await vs.batch_query([VectorSetQuery(element="c", num_results=1)])
            assert batch[0][0]["id"] == "c"
            assert (await vs.fetch("a", with_vector=True))["vector"] == pytest.approx(
                [1, 0, 0], abs=1e-2
            )
            assert await vs.contains("a")
            assert await vs.add("a", [0, 1, 0]) is False
            assert await vs.set_attributes("a", {"genre": "x"})
            assert (await vs.fetch("a"))["attributes"] == {"genre": "x"}
            restored = await AsyncVectorSet.from_existing(name, redis_url=redis_url)
            assert restored.schema.dims == 3
            await restored.disconnect()
            try:
                ids = [e async for e in vs.iter_ids(batch_size=3)]
                assert ids == sorted(r["id"] for r in RECORDS)
            except RedisModuleVersionError as e:
                # Servers older than 8.4 have no VRANGE.
                assert "8.4" in str(e)
            assert await vs.drop("a") == 1
            with pytest.raises(RedisVLError, match="element not found"):
                await vs.query(VectorSetQuery(element="a"))
        finally:
            await vs.delete()
