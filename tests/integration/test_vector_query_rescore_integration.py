"""Integration tests for oversample-and-rescore on VectorQuery.

The recall tests build a seeded synthetic dataset whose few large outliers
stretch the global value range that 8-bit scalar quantisation divides into 256
levels. That is the quantiser SVS-VAMANA ``COMPRESSION`` falls back to on Redis
Open Source and non-Intel hardware, so the compressed index ranks candidates
noticeably worse than the exact distances, and rescoring has something to
recover.
"""

import time

import numpy as np
import pytest
import redis

from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import VectorQuery
from redisvl.query.filter import Tag
from tests.conftest import skip_if_redis_version_below

N, DIMS, K, N_QUERIES = 10_000, 64, 10, 30


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(40, DIMS)) * 2
    vectors = centers[rng.integers(0, 40, N)] + rng.normal(size=(N, DIMS))
    vectors[rng.integers(0, N, 10)] *= 25
    queries = centers[rng.integers(0, 40, N_QUERIES)] + rng.normal(
        size=(N_QUERIES, DIMS)
    )
    vectors = vectors.astype(np.float32)
    queries = queries.astype(np.float32)
    sq = ((queries[:, None, :] - vectors[None, :, :]) ** 2).sum(-1)
    truth = np.argsort(sq, axis=1)[:, :K]
    return vectors, queries, truth


def _schema(name, attrs, storage="hash", extra_fields=()):
    return {
        "index": {"name": name, "prefix": name, "storage_type": storage},
        "fields": [
            {"name": "row", "type": "numeric"},
            {"name": "group", "type": "tag"},
            {"name": "embedding", "type": "vector", "attrs": attrs},
            *extra_fields,
        ],
    }


def _recall(results, truth_row):
    got = {int(doc["id"].rsplit(":", 1)[-1]) for doc in results}
    return len(got & set(truth_row.tolist())) / K


def _mean_recall(index, queries, truth, **query_kwargs):
    recalls = []
    for qi, qv in enumerate(queries):
        res = index.query(
            VectorQuery(qv.tolist(), "embedding", num_results=K, **query_kwargs)
        )
        recalls.append(_recall(res, truth[qi]))
    return float(np.mean(recalls))


def _load_hash(index, vectors, sidecar=None, index_vectors=None):
    index_vectors = vectors if index_vectors is None else index_vectors
    records = []
    for i in range(len(vectors)):
        record = {
            "row": i,
            "group": "even" if i % 2 == 0 else "odd",
            "embedding": index_vectors[i].tobytes(),
        }
        if sidecar:
            record[sidecar] = vectors[i].tobytes()
        records.append(record)
    index.load(records, keys=[f"{index.prefix}:{i}" for i in range(len(vectors))])


@pytest.fixture(scope="module")
def svs_index(redis_url, worker_id, dataset):
    # Module-scoped: building and indexing 10,000 vectors once is enough for
    # every test that only reads the index.
    client = redis.Redis.from_url(redis_url)
    skip_if_redis_version_below(client, "8.2.0", "SVS-VAMANA requires Redis 8.2+")
    vectors, _, _ = dataset
    name = f"rescore_svs_{worker_id}"
    attrs = {
        "dims": DIMS,
        "algorithm": "svs-vamana",
        "distance_metric": "l2",
        "datatype": "float32",
        "compression": "LVQ8",
        # Compression only starts once this many vectors are indexed.
        "training_threshold": 1024,
    }
    index = SearchIndex.from_dict(_schema(name, attrs), redis_client=client)
    index.create(overwrite=True, drop=True)
    _load_hash(index, vectors)
    _wait_indexed(index, N)
    yield index
    index.delete(drop=True)
    client.close()


def _wait_indexed(index, expected, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = index.info()
        if int(info["num_docs"]) >= expected and int(info.get("indexing", 0)) == 0:
            return
        time.sleep(0.2)
    raise AssertionError(f"index did not finish indexing {expected} documents")


def test_rescoring_recovers_recall_lost_to_compression(svs_index, dataset):
    _, queries, truth = dataset
    window = K * 4
    baseline = _mean_recall(svs_index, queries, truth, search_window_size=window)
    rescored = _mean_recall(
        svs_index, queries, truth, search_window_size=window, oversample=4
    )
    # The window is the same for both runs, so the gain comes from exact
    # re-ranking alone. Without rescoring recall stays near 0.57 even with a
    # window of 80 (measured on redis:8.10, SQ8 fallback); this test passed on
    # redis:8.2, 8.4 and 8.10. The margins leave room for graph build
    # differences across server versions.
    assert rescored >= 0.9
    assert rescored >= baseline + 0.2


def test_rescored_results_are_sorted_exact_distances(svs_index, dataset):
    vectors, queries, _ = dataset
    q = queries[0]
    res = svs_index.query(
        VectorQuery(
            q.tolist(),
            "embedding",
            num_results=K,
            oversample=4,
            return_fields=["row"],
            search_window_size=K * 4,
        )
    )
    assert len(res) == K
    distances = [float(doc["vector_distance"]) for doc in res]
    assert distances == sorted(distances)
    for doc, distance in zip(res, distances):
        exact = float(((vectors[int(doc["row"])] - q) ** 2).sum())
        assert distance == pytest.approx(exact, rel=1e-5)
        assert "embedding" not in doc


def test_window_warning_uses_the_index_window_by_default(svs_index, dataset):
    # The index was created with RedisVL's default window of 20, smaller than
    # the 40 candidates asked for here.
    _, queries, _ = dataset
    query = VectorQuery(queries[0].tolist(), "embedding", num_results=K, oversample=4)
    with pytest.warns(UserWarning, match="search_window_size"):
        svs_index.query(query)


def test_rescoring_with_filter_and_window_warning(svs_index, dataset):
    _, queries, _ = dataset
    query = VectorQuery(
        queries[1].tolist(),
        "embedding",
        num_results=K,
        oversample=4,
        filter_expression=Tag("group") == "even",
        return_fields=["row"],
        search_window_size=K,
    )
    with pytest.warns(UserWarning, match="search_window_size"):
        res = svs_index.query(query)
    assert len(res) == K
    assert all(int(doc["row"]) % 2 == 0 for doc in res)


@pytest.mark.parametrize("storage", ["hash", "json"])
def test_rescoring_an_exact_index_reproduces_server_distances(
    client, redis_test_name, storage
):
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(200, 8)).astype(np.float32)
    name = redis_test_name(f"rescore_flat_{storage}")
    attrs = {
        "dims": 8,
        "algorithm": "flat",
        "distance_metric": "cosine",
        "datatype": "float32",
    }
    index = SearchIndex.from_dict(_schema(name, attrs, storage), redis_client=client)
    index.create(overwrite=True, drop=True)
    try:
        records = [
            {
                "row": i,
                "group": "g",
                "embedding": (
                    vectors[i].tobytes() if storage == "hash" else vectors[i].tolist()
                ),
            }
            for i in range(len(vectors))
        ]
        index.load(records, keys=[f"{name}:{i}" for i in range(len(vectors))])
        q = rng.normal(size=8).astype(np.float32).tolist()
        plain = index.query(VectorQuery(q, "embedding", num_results=5))
        rescored = index.query(VectorQuery(q, "embedding", num_results=5, oversample=1))
        assert [d["id"] for d in rescored] == [d["id"] for d in plain]
        for a, b in zip(plain, rescored):
            assert float(b["vector_distance"]) == pytest.approx(
                float(a["vector_distance"]), abs=1e-5
            )
    finally:
        index.delete(drop=True)


def _int8(vectors):
    # A simple global-scale int8 encoding, as an application might apply
    # before writing to an INT8 vector field.
    scale = 127.0 / np.abs(vectors).max()
    return np.clip(np.round(vectors * scale), -127, 127).astype(np.int8), scale


def test_int8_index_rescored_from_float32_hash_sidecar(
    client, redis_test_name, dataset
):
    vectors, queries, truth = dataset
    encoded, scale = _int8(vectors)
    name = redis_test_name("rescore_int8")
    attrs = {
        "dims": DIMS,
        "algorithm": "flat",
        "distance_metric": "l2",
        "datatype": "int8",
    }
    index = SearchIndex.from_dict(_schema(name, attrs), redis_client=client)
    index.create(overwrite=True, drop=True)
    try:
        _load_hash(index, vectors, sidecar="embedding_fp32", index_vectors=encoded)
        recalls, rescored_recalls = [], []
        for qi, qv in enumerate(queries):
            q8 = np.clip(np.round(qv * scale), -127, 127).astype(np.int8)
            base = index.query(
                VectorQuery(q8.tolist(), "embedding", dtype="int8", num_results=K)
            )
            rescored = index.query(
                VectorQuery(
                    q8.tolist(),
                    "embedding",
                    dtype="int8",
                    num_results=K,
                    oversample=4,
                    rescore_field="embedding_fp32",
                    rescore_vector=qv.tolist(),
                )
            )
            recalls.append(_recall(base, truth[qi]))
            rescored_recalls.append(_recall(rescored, truth[qi]))
        # Measured on redis:8.4: 0.58 without rescoring, 0.95 with it. FLAT is
        # exact over the int8 codes, so these numbers do not vary by run.
        assert np.mean(rescored_recalls) >= 0.9
        assert np.mean(rescored_recalls) >= np.mean(recalls) + 0.2
    finally:
        index.delete(drop=True)


def test_multi_vector_json_documents_rank_by_their_closest_vector(
    client, redis_test_name
):
    name = redis_test_name("rescore_multi")
    index = SearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": name, "storage_type": "json"},
            "fields": [
                {
                    "name": "embedding",
                    "type": "vector",
                    "path": "$.vectors[*]",
                    "attrs": {
                        "dims": 2,
                        "algorithm": "flat",
                        "distance_metric": "l2",
                        "datatype": "float32",
                    },
                }
            ],
        },
        redis_client=client,
    )
    index.create(overwrite=True, drop=True)
    try:
        index.load(
            [
                # Its first vector is far from the query, its second is close.
                {"vectors": [[9.0, 9.0], [1.0, 0.0]]},
                {"vectors": [[2.0, 0.0]]},
            ],
            keys=[f"{name}:far_first", f"{name}:single"],
        )
        query = VectorQuery(
            [0.0, 0.0], "embedding", num_results=2, oversample=1, dialect=3
        )
        res = index.query(query)
        assert [d["id"] for d in res] == [f"{name}:far_first", f"{name}:single"]
        assert [float(d["vector_distance"]) for d in res] == [1.0, 4.0]
        with pytest.raises(ValueError, match="dialect=3"):
            index.query(
                VectorQuery([0.0, 0.0], "embedding", num_results=2, oversample=1)
            )
    finally:
        index.delete(drop=True)


def test_json_sidecar_path(client, redis_test_name):
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(100, 4)).astype(np.float32)
    name = redis_test_name("rescore_json_side")
    attrs = {
        "dims": 4,
        "algorithm": "flat",
        "distance_metric": "l2",
        "datatype": "float16",
    }
    index = SearchIndex.from_dict(_schema(name, attrs, "json"), redis_client=client)
    index.create(overwrite=True, drop=True)
    try:
        index.load(
            [
                {
                    "row": i,
                    "group": "g",
                    "embedding": vectors[i].astype(np.float16).tolist(),
                    "embedding_fp32": vectors[i].tolist(),
                }
                for i in range(len(vectors))
            ],
            keys=[f"{name}:{i}" for i in range(len(vectors))],
        )
        q = rng.normal(size=4).astype(np.float32)
        res = index.query(
            VectorQuery(
                q.tolist(),
                "embedding",
                dtype="float16",
                num_results=3,
                oversample=3,
                rescore_field="$.embedding_fp32",
                return_fields=["row"],
            )
        )
        exact = ((vectors - q) ** 2).sum(-1)
        assert [int(d["row"]) for d in res] == np.argsort(exact)[:3].tolist()
        for doc in res:
            assert float(doc["vector_distance"]) == pytest.approx(
                float(exact[int(doc["row"])]), rel=1e-5
            )
            assert "$.embedding_fp32" not in doc
    finally:
        index.delete(drop=True)


def test_batch_query_rescores_each_query(svs_index, dataset):
    vectors, queries, truth = dataset
    batch = [
        VectorQuery(
            qv.tolist(),
            "embedding",
            num_results=K,
            oversample=4,
            search_window_size=K * 4,
        )
        for qv in queries[:5]
    ]
    results = svs_index.batch_query(batch)
    for qi, res in enumerate(results):
        assert len(res) == K
        distances = [float(d["vector_distance"]) for d in res]
        assert distances == sorted(distances)


def test_rescoring_on_resp3_client(redis_url, svs_index, dataset):
    _, queries, truth = dataset
    resp3 = redis.Redis.from_url(redis_url, protocol=3)
    try:
        index = SearchIndex(svs_index.schema, redis_client=resp3)
        recall = _mean_recall(
            index, queries[:10], truth[:10], oversample=4, search_window_size=K * 4
        )
        assert recall >= 0.9
    finally:
        resp3.close()


@pytest.mark.asyncio
async def test_async_rescoring_matches_sync(redis_url, svs_index, dataset):
    _, queries, _ = dataset
    async_index = AsyncSearchIndex(svs_index.schema, redis_url=redis_url)
    try:
        for qv in queries[:5]:
            query = VectorQuery(
                qv.tolist(),
                "embedding",
                num_results=K,
                oversample=4,
                search_window_size=K * 4,
            )
            sync_res = svs_index.query(query)
            async_res = await async_index.query(query)
            assert [d["id"] for d in async_res] == [d["id"] for d in sync_res]
    finally:
        await async_index.disconnect()
