"""A normalized VectorRangeQuery threshold is converted with the field's metric."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.index.index import _resolve_vector_range_threshold
from redisvl.query import VectorRangeQuery
from redisvl.schema import IndexSchema
from redisvl.utils.utils import (
    denorm_cosine_distance,
    denorm_l2_distance,
    norm_l2_distance,
)


def _schema(metric: str) -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {"name": f"range_{metric}", "prefix": "doc"},
            "fields": [
                {
                    "name": "vec",
                    "type": "vector",
                    "attrs": {
                        "dims": 2,
                        "distance_metric": metric,
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                }
            ],
        }
    )


def _query(threshold: float, normalize: bool = True) -> VectorRangeQuery:
    return VectorRangeQuery(
        vector=[1.0, 0.0],
        vector_field_name="vec",
        distance_threshold=threshold,
        normalize_vector_distance=normalize,
    )


@pytest.mark.parametrize("score", [0.1, 0.3, 0.5, 0.8, 1.0])
def test_denorm_l2_distance_inverts_norm_l2_distance(score):
    assert norm_l2_distance(denorm_l2_distance(score)) == pytest.approx(score)


def test_denorm_l2_distance_zero_matches_everything():
    assert denorm_l2_distance(0) == sys.float_info.max


@pytest.mark.parametrize(
    "metric, threshold, expected",
    [
        # 1 / t - 1, the inverse of the 1 / (1 + d) score process_results returns.
        ("l2", 0.8, 0.25),
        ("l2", 0.3, 1 / 0.3 - 1),
        ("cosine", 0.8, denorm_cosine_distance(0.8)),
        # IP scores are not normalized; the cosine conversion is kept.
        ("ip", 0.8, denorm_cosine_distance(0.8)),
    ],
)
def test_threshold_follows_field_metric(metric, threshold, expected):
    query = _query(threshold)
    _resolve_vector_range_threshold(query, _schema(metric))
    assert query.distance_threshold == pytest.approx(expected)
    assert query.params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(expected)


def test_raw_threshold_is_left_alone():
    query = _query(1.5, normalize=False)
    _resolve_vector_range_threshold(query, _schema("l2"))
    assert query.distance_threshold == 1.5


def test_resolution_uses_the_normalized_value_each_time():
    # The same query object run against an L2 and then a cosine index.
    query = _query(0.8)
    _resolve_vector_range_threshold(query, _schema("l2"))
    _resolve_vector_range_threshold(query, _schema("cosine"))
    assert query.distance_threshold == pytest.approx(denorm_cosine_distance(0.8))


def test_set_distance_threshold_replaces_the_normalized_value():
    query = _query(0.8)
    query.set_distance_threshold(0.5)
    _resolve_vector_range_threshold(query, _schema("l2"))
    assert query.distance_threshold == pytest.approx(1.0)


def test_search_index_query_sends_the_l2_threshold():
    index = SearchIndex(_schema("l2"), redis_client=MagicMock())
    query = _query(0.8)
    with (
        patch.object(index, "_validate_query"),
        patch.object(index, "search") as search,
        patch("redisvl.index.index.process_results", return_value=[]),
    ):
        index.query(query)
    params = search.call_args.kwargs["query_params"]
    assert params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)


def test_search_index_batch_query_sends_the_l2_threshold():
    index = SearchIndex(_schema("l2"), redis_client=MagicMock())
    query = _query(0.8)
    with (
        patch.object(index, "batch_search", return_value=[MagicMock()]) as batch,
        patch("redisvl.index.index.process_results", return_value=[]),
    ):
        index.batch_query([query])
    ((_, params),) = batch.call_args.args[0]
    assert params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_async_search_index_query_sends_the_l2_threshold():
    index = AsyncSearchIndex(_schema("l2"), redis_client=MagicMock())
    query = _query(0.8)

    async def fake_search(*args, **kwargs):
        fake_search.kwargs = kwargs
        return MagicMock()

    with (
        patch.object(index, "_validate_query"),
        patch.object(index, "search", side_effect=fake_search),
        patch("redisvl.index.index.process_results", return_value=[]),
    ):
        await index.query(query)
    params = fake_search.kwargs["query_params"]
    assert params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)
