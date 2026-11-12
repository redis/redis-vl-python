"""Unit tests for oversample-and-rescore on VectorQuery."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from redisvl.query import VectorQuery
from redisvl.query.rescore import exact_distances, rescore_documents
from redisvl.schema import IndexSchema


def _schema(storage="hash", metric="cosine", datatype="float32", dims=3):
    return IndexSchema.from_dict(
        {
            "index": {"name": "idx", "prefix": "doc", "storage_type": storage},
            "fields": [
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": dims,
                        "algorithm": "flat",
                        "distance_metric": metric,
                        "datatype": datatype,
                    },
                }
            ],
        }
    )


def _doc(doc_id, **fields):
    return SimpleNamespace(id=doc_id, **fields)


def test_oversample_scales_knn_and_limit():
    q = VectorQuery([0.1, 0.2, 0.3], "embedding", num_results=10, oversample=2.5)
    assert "KNN 25 @embedding $vector" in str(q)
    assert q.candidate_count == 25
    assert q._num == 25 and q._offset == 0
    assert q.rescoring


def test_without_oversample_query_is_unchanged():
    q = VectorQuery([0.1, 0.2, 0.3], "embedding", num_results=10)
    assert "KNN 10 @embedding $vector" in str(q)
    assert not q.rescoring
    assert "embedding" not in q._return_fields


def test_rescore_field_is_returned_undecoded():
    q = VectorQuery([0.1], "embedding", return_fields=["title"], oversample=2)
    assert q._return_fields_decode_as["embedding"] is None
    assert q._return_fields_decode_as["title"] == "utf8"
    assert q._rescore_field_implicit


def test_caller_requested_rescore_field_is_kept_and_undecoded():
    q = VectorQuery([0.1], "embedding", return_fields=["embedding"], oversample=2)
    assert q._return_fields.count("embedding") == 1
    assert q._return_fields_decode_as["embedding"] is None
    assert not q._rescore_field_implicit


@pytest.mark.parametrize("bad", [0.5, 0, -1, float("nan"), float("inf")])
def test_oversample_below_one_or_non_finite_raises(bad):
    with pytest.raises(ValueError):
        VectorQuery([0.1], "embedding", oversample=bad)


@pytest.mark.parametrize("bad", ["2", True, [2]])
def test_oversample_must_be_a_number(bad):
    with pytest.raises(TypeError):
        VectorQuery([0.1], "embedding").set_rescore(bad)


def test_rescore_options_require_oversample():
    with pytest.raises(ValueError, match="require oversample"):
        VectorQuery([0.1], "embedding", rescore_field="other")
    with pytest.raises(ValueError, match="require oversample"):
        VectorQuery([0.1], "embedding", rescore_dtype="float16")


def test_exact_distances_match_query_engine_definitions():
    # Values measured against FT.SEARCH on Redis 8.10 for [3, 4] vs [1, 0]:
    # L2 20 (squared), COSINE 0.4, IP -2.
    q, c = [1.0, 0.0], [[3.0, 4.0]]
    assert exact_distances(q, c, "L2")[0] == pytest.approx(20.0)
    assert exact_distances(q, c, "COSINE")[0] == pytest.approx(0.4)
    assert exact_distances(q, c, "IP")[0] == pytest.approx(-2.0)


def test_exact_cosine_distance_of_zero_vector_is_one():
    assert exact_distances([1.0, 0.0], [[0.0, 0.0]], "COSINE")[0] == 1.0


def test_exact_distances_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="expected"):
        exact_distances([1.0, 0.0], [[1.0, 0.0, 0.0]], "L2")


def test_rescore_reorders_and_truncates_hash_candidates():
    schema = _schema(metric="l2")
    q = VectorQuery([0.0, 0.0, 0.0], "embedding", num_results=2, oversample=2)
    vec = lambda *v: np.array(v, dtype=np.float32).tobytes()
    docs = [
        # Server (approximate) order deliberately disagrees with the exact one.
        _doc("a", embedding=vec(3, 0, 0), vector_distance="1"),
        _doc("b", embedding=vec(2, 0, 0), vector_distance="2"),
        _doc("c", embedding=vec(1, 0, 0), vector_distance="3"),
        _doc("d", embedding=vec(4, 0, 0), vector_distance="4"),
    ]
    kept, dropped = rescore_documents(docs, q, schema)
    assert [d.id for d in kept] == ["c", "b"]
    assert [float(d.vector_distance) for d in kept] == [1.0, 4.0]
    assert all("embedding" not in d.__dict__ for d in kept)
    assert dropped == []


def test_rescore_keeps_requested_field_and_server_order_on_ties():
    schema = _schema(metric="l2")
    q = VectorQuery(
        [0.0, 0.0, 0.0],
        "embedding",
        num_results=2,
        oversample=2,
        return_fields=["embedding"],
    )
    same = np.array([1, 0, 0], dtype=np.float32).tobytes()
    docs = [_doc(i, embedding=same, vector_distance="0") for i in "xyz"]
    kept, _ = rescore_documents(docs, q, schema)
    assert [d.id for d in kept] == ["x", "y"]
    assert all(d.embedding == same for d in kept)


def test_rescore_drops_candidates_without_a_vector():
    schema = _schema(metric="l2")
    q = VectorQuery([0.0, 0.0, 0.0], "embedding", num_results=3, oversample=1)
    vec = np.array([1, 0, 0], dtype=np.float32).tobytes()
    kept, dropped = rescore_documents(
        [_doc("a", embedding=vec), _doc("gone", payload=None)], q, schema
    )
    assert [d.id for d in kept] == ["a"]
    assert dropped == ["gone"]


def test_rescore_without_return_score_leaves_no_distance():
    schema = _schema(metric="l2")
    q = VectorQuery(
        [0.0, 0.0, 0.0], "embedding", num_results=1, oversample=2, return_score=False
    )
    vec = np.array([1, 0, 0], dtype=np.float32).tobytes()
    kept, _ = rescore_documents([_doc("a", embedding=vec)], q, schema)
    assert "vector_distance" not in kept[0].__dict__


def test_rescore_json_single_and_multi_vector_documents():
    schema = _schema(storage="json", metric="l2", dims=2)
    q = VectorQuery([0.0, 0.0], "embedding", num_results=2, oversample=1)
    docs = [
        _doc("single", embedding=json.dumps([3, 0]).encode()),
        # Closest of its vectors decides: min(25, 1) = 1.
        _doc("multi", embedding=json.dumps([[5, 0], [1, 0]]).encode()),
    ]
    kept, _ = rescore_documents(docs, q, schema)
    assert [d.id for d in kept] == ["multi", "single"]
    assert [float(d.vector_distance) for d in kept] == [1.0, 9.0]


def test_rescore_sidecar_defaults_to_float32_and_honours_dtype():
    schema = _schema(metric="l2", datatype="int8")
    q = VectorQuery(
        [0.0, 0.0, 0.0],
        "embedding",
        dtype="int8",
        num_results=1,
        oversample=1,
        rescore_field="embedding_fp32",
    )
    fp32 = np.array([0.5, 0, 0], dtype=np.float32).tobytes()
    kept, _ = rescore_documents([_doc("a", embedding_fp32=fp32)], q, schema)
    assert float(kept[0].vector_distance) == pytest.approx(0.25)

    q16 = VectorQuery(
        [0.0, 0.0, 0.0],
        "embedding",
        num_results=1,
        oversample=1,
        rescore_field="emb16",
        rescore_dtype="FLOAT16",
    )
    fp16 = np.array([2, 0, 0], dtype=np.float16).tobytes()
    kept, _ = rescore_documents([_doc("a", emb16=fp16)], q16, schema)
    assert float(kept[0].vector_distance) == pytest.approx(4.0)


def test_rescore_wrong_dtype_is_reported():
    schema = _schema(metric="l2")
    q = VectorQuery(
        [0.0, 0.0, 0.0],
        "embedding",
        num_results=1,
        oversample=1,
        rescore_field="side",
    )
    # A float64 copy read as the default float32 holds 6 values, not 3. It
    # must not be split into two "vectors".
    raw = np.zeros(3, dtype=np.float64).tobytes()
    with pytest.raises(ValueError, match="rescore_dtype"):
        rescore_documents([_doc("a", side=raw)], q, schema)


def test_rescore_rejects_decoded_hash_vectors():
    schema = _schema(metric="l2")
    q = VectorQuery([0.0, 0.0, 0.0], "embedding", num_results=1, oversample=1)
    with pytest.raises(TypeError, match="decode_responses"):
        rescore_documents([_doc("a", embedding="garbled")], q, schema)


def test_return_fields_after_set_rescore_keeps_the_rescore_field():
    q = VectorQuery([0.1], "embedding", oversample=2)
    # skip_decode replaces the returned fields; the rescore field survives.
    q.return_fields("title", skip_decode=["title"])
    assert "embedding" in q._return_fields
    assert q._return_fields_decode_as["embedding"] is None
    assert q._rescore_field_implicit
    # Naming it afterwards keeps it undecoded and in the results.
    q.return_fields("embedding")
    assert q._return_fields.count("embedding") == 1
    assert q._return_fields_decode_as["embedding"] is None
    assert not q._rescore_field_implicit


def test_changing_rescore_field_releases_the_previous_one():
    q = VectorQuery([0.1], "embedding", return_fields=["title"], oversample=2)
    q.set_rescore(2, rescore_field="embedding_fp32")
    assert "embedding" not in q._return_fields
    assert "embedding" not in q._return_fields_decode_as
    assert q._return_fields_decode_as["embedding_fp32"] is None
    # A field the caller asked for is never released.
    q2 = VectorQuery([0.1], "embedding", return_fields=["embedding"], oversample=2)
    q2.set_rescore(2, rescore_field="side")
    assert "embedding" in q2._return_fields


@pytest.mark.parametrize(
    "sort_spec", ["row", ("vector_distance", "DESC"), [("row", "ASC")]]
)
def test_rescoring_rejects_other_sort_orders(sort_spec):
    with pytest.raises(ValueError, match="sort"):
        VectorQuery([0.1], "embedding", sort_by=sort_spec, oversample=2)
    q = VectorQuery([0.1], "embedding", oversample=2)
    with pytest.raises(ValueError, match="sort"):
        q.sort_by(sort_spec)
    assert list(q._sortby.args) == ["vector_distance", "ASC"]


def test_rescore_argument_types():
    with pytest.raises(TypeError):
        VectorQuery([0.1], "embedding", oversample=2, rescore_field=1)
    with pytest.raises(ValueError):
        VectorQuery([0.1], "embedding", oversample=2, rescore_field="")
    with pytest.raises(ValueError, match="rescore_dtype"):
        VectorQuery([0.1], "embedding", oversample=2, rescore_dtype="fp32")
    q = VectorQuery([0.1], "embedding", oversample=2, rescore_dtype="BFLOAT16")
    assert q.rescore_dtype == "bfloat16"


def test_rescore_rejects_no_content():
    schema = _schema(metric="l2")
    q = VectorQuery([0.0, 0.0, 0.0], "embedding", oversample=2).no_content()
    with pytest.raises(ValueError, match="no_content"):
        rescore_documents([_doc("a")], q, schema)


def test_rescore_reports_documents_missing_their_copy():
    schema = _schema(metric="l2")
    q = VectorQuery(
        [0.0, 0.0, 0.0], "embedding", oversample=2, rescore_field="embedding_fp32"
    )
    with pytest.raises(ValueError, match="no value for the rescore field"):
        rescore_documents([_doc("a", vector_distance="1")], q, schema)


def test_rescore_multi_value_json_path_needs_dialect_3():
    schema = _schema(storage="json", metric="l2", dims=2)
    q = VectorQuery([0.0, 0.0], "embedding", oversample=1, rescore_field="$.vectors[*]")
    with pytest.raises(ValueError, match="dialect=3"):
        rescore_documents([], q, schema)
    q3 = VectorQuery(
        [0.0, 0.0],
        "embedding",
        num_results=1,
        oversample=1,
        rescore_field="$.vectors[*]",
        dialect=3,
    )
    # DIALECT 3 wraps the results of the path in a list.
    raw = json.dumps([[5, 0], [1, 0]]).encode()
    kept, _ = rescore_documents([_doc("a", **{"$.vectors[*]": raw})], q3, schema)
    assert float(kept[0].vector_distance) == 1.0


def test_rescore_query_vector_given_as_bytes():
    schema = _schema(metric="l2")
    qbytes = np.array([1, 0, 0], dtype=np.float32).tobytes()
    q = VectorQuery(qbytes, "embedding", num_results=1, oversample=1)
    vec = np.array([3, 0, 0], dtype=np.float32).tobytes()
    kept, _ = rescore_documents([_doc("a", embedding=vec)], q, schema)
    assert float(kept[0].vector_distance) == pytest.approx(4.0)


def test_rescore_vector_overrides_quantised_query_vector():
    schema = _schema(metric="l2", datatype="int8")
    q = VectorQuery(
        [100, 0, 0],
        "embedding",
        dtype="int8",
        num_results=1,
        oversample=1,
        rescore_field="side",
        rescore_vector=[0.5, 0.0, 0.0],
    )
    side = np.array([1, 0, 0], dtype=np.float32).tobytes()
    kept, _ = rescore_documents([_doc("a", side=side)], q, schema)
    assert float(kept[0].vector_distance) == pytest.approx(0.25)


def test_rescore_vector_requires_oversample():
    with pytest.raises(ValueError, match="require oversample"):
        VectorQuery([0.1], "embedding", rescore_vector=[0.1])


def test_multi_value_guard_resolves_any_indexed_field_path():
    schema = IndexSchema.from_dict(
        {
            "index": {"name": "idx", "prefix": "doc", "storage_type": "json"},
            "fields": [
                {
                    "name": "emb",
                    "type": "vector",
                    "path": "$.chunks[*].i8",
                    "attrs": {"dims": 2, "algorithm": "flat", "datatype": "int8"},
                },
                {
                    "name": "fp32",
                    "type": "vector",
                    "path": "$.chunks[*].fp",
                    "attrs": {"dims": 2, "algorithm": "flat"},
                },
            ],
        }
    )
    q = VectorQuery([0, 0], "emb", dtype="int8", oversample=2, rescore_field="fp32")
    with pytest.raises(ValueError, match="dialect=3"):
        rescore_documents([], q, schema)
