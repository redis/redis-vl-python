import pytest
from packaging.version import Version
from redis import ResponseError

from redisvl.exceptions import QueryValidationError
from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query import VectorQuery, VectorRangeQuery
from redisvl.query.filter import Geo, GeoRadius, Num, Tag, Text
from redisvl.query.hybrid import HybridQuery
from redisvl.redis.utils import array_to_buffer
from redisvl.schema import IndexSchema
from tests.conftest import (
    get_redis_version,
    skip_if_redis_version_below,
    skip_if_redis_version_below_async,
)


@pytest.fixture
def index_schema(redis_test_name):
    return IndexSchema.from_dict(
        {
            "index": {
                "name": redis_test_name("user_index"),
                "prefix": redis_test_name("v1"),
                "storage_type": "hash",
            },
            "fields": [
                {"name": "credit_score", "type": "tag"},
                {"name": "job", "type": "text"},
                {"name": "description", "type": "text"},
                {"name": "age", "type": "numeric"},
                {"name": "last_updated", "type": "numeric"},
                {"name": "location", "type": "geo"},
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
                {
                    "name": "image_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 5,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
                {
                    "name": "audio_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 6,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float64",
                    },
                },
            ],
        }
    )


@pytest.fixture
def index(index_schema, multi_vector_data, redis_url):
    index = SearchIndex(schema=index_schema, redis_url=redis_url)

    # create the index (no data yet); drop any stale docs left by an
    # interrupted earlier run sharing this worker's Redis database
    index.create(overwrite=True, drop=True)

    # prepare and load the data
    def hash_preprocess(item: dict) -> dict:
        return {
            **item,
            "user_embedding": array_to_buffer(item["user_embedding"], "float32"),
            "image_embedding": array_to_buffer(item["image_embedding"], "float32"),
            "audio_embedding": array_to_buffer(item["audio_embedding"], "float64"),
        }

    index.load(multi_vector_data, preprocess=hash_preprocess)

    # run the test
    yield index

    # clean up
    index.delete(drop=True)


@pytest.fixture
async def async_index(index_schema, multi_vector_data, async_client):
    index = AsyncSearchIndex(schema=index_schema, redis_client=async_client)
    await index.create(overwrite=True, drop=True)

    def hash_preprocess(item: dict) -> dict:
        return {
            **item,
            "user_embedding": array_to_buffer(item["user_embedding"], "float32"),
            "image_embedding": array_to_buffer(item["image_embedding"], "float32"),
            "audio_embedding": array_to_buffer(item["audio_embedding"], "float64"),
        }

    await index.load(multi_vector_data, preprocess=hash_preprocess)
    yield index
    await index.delete(drop=True)


def test_hybrid_query(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        yield_text_score_as="text_score",
        vector=vector,
        vector_field_name=vector_field,
        yield_vsim_score_as="vsim_score",
        combination_method="RRF",
        yield_combined_score_as="hybrid_score",
        return_fields=return_fields,
    )

    results = index.query(hybrid_query)
    assert isinstance(results, list)
    assert len(results) == 7  # all docs in the index (see `multi_vector_data` fixture)
    for doc in results:
        assert doc["user"] in [
            "john",
            "derrick",
            "nancy",
            "tyler",
            "tim",
            "taimur",
            "joe",
            "mary",
        ]
        assert int(doc["age"]) in [18, 14, 94, 100, 12, 15, 35]
        assert doc["job"] in ["engineer", "doctor", "dermatologist", "CEO", "dentist"]
        assert doc["credit_score"] in ["high", "low", "medium"]

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        num_results=3,
        combination_method="RRF",
        yield_combined_score_as="hybrid_score",
    )

    results = index.query(hybrid_query)
    assert len(results) == 3
    assert (
        results[0]["hybrid_score"]
        >= results[1]["hybrid_score"]
        >= results[2]["hybrid_score"]
    )


def test_hybrid_query_with_filter(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]
    filter_expression = (Tag("credit_score") == ("high")) & (Num("age") > 30)

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        filter_expression=filter_expression,
        return_fields=return_fields,
    )

    results = index.query(hybrid_query)
    assert len(results) == 2
    for result in results:
        assert result["credit_score"] == "high"
        assert int(result["age"]) > 30


def test_hybrid_query_with_geo_filter(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]
    filter_expression = Geo("location") == GeoRadius(-122.4194, 37.7749, 1000, "m")

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        filter_expression=filter_expression,
        return_fields=return_fields,
    )

    results = index.query(hybrid_query)
    assert len(results) == 3
    for result in results:
        assert result["location"] is not None


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.5, 0.9])
def test_hybrid_query_alpha(index, alpha):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        combination_method="LINEAR",
        linear_alpha=alpha,
        yield_text_score_as="text_score",
        yield_vsim_score_as="vector_similarity",
        yield_combined_score_as="hybrid_score",
    )

    results = index.query(hybrid_query)
    assert len(results) == 7
    for result in results:
        score = alpha * float(result["text_score"]) + (1 - alpha) * float(
            result["vector_similarity"]
        )
        assert float(result["hybrid_score"]) == pytest.approx(score, abs=1e-4)


def test_hybrid_query_zero_rrf_constant_is_applied(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    hybrid_query = HybridQuery(
        text="a medical professional with expertise in lung cancer",
        text_field_name="description",
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        combination_method="RRF",
        rrf_constant=0,
        yield_combined_score_as="hybrid_score",
    )

    results = index.query(hybrid_query)
    # With a constant of 0, a top-ranked result scores at least 1/1. The server's
    # default constant of 60 caps the score of any result at 2/61.
    assert max(float(result["hybrid_score"]) for result in results) >= 1.0


def test_hybrid_query_stopwords(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    alpha = 0.5

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        combination_method="LINEAR",
        linear_alpha=alpha,
        stopwords={"medical", "expertise"},
        yield_text_score_as="text_score",
        yield_vsim_score_as="vector_similarity",
        yield_combined_score_as="hybrid_score",
    )

    query_string = hybrid_query.query._search_query.query_string()
    assert "medical" not in query_string
    assert "expertise" not in query_string

    results = index.query(hybrid_query)
    assert len(results) == 7
    for result in results:
        score = alpha * float(result["text_score"]) + (1 - alpha) * float(
            result["vector_similarity"]
        )
        assert (
            float(result["hybrid_score"]) - score <= 0.0001
        )  # allow for small floating point error


def test_hybrid_query_with_text_filter(index):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    filter_expression = Text(text_field) == ("medical")

    # make sure we can still apply filters to the same text field we are querying
    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        filter_expression=filter_expression,
        combination_method="LINEAR",
        yield_combined_score_as="hybrid_score",
        return_fields=[text_field],
    )

    results = index.query(hybrid_query)
    assert len(results) == 2
    for result in results:
        assert "medical" in result[text_field].lower()

    filter_expression = (Text(text_field) == ("medical")) & (
        (Text(text_field) != ("research"))
    )
    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        filter_expression=filter_expression,
        combination_method="LINEAR",
        yield_combined_score_as="hybrid_score",
        return_fields=[text_field],
    )

    results = index.query(hybrid_query)
    assert len(results) == 2
    for result in results:
        assert "medical" in result[text_field].lower()
        assert "research" not in result[text_field].lower()


@pytest.mark.parametrize("scorer", ["BM25STD", "TFIDF", "TFIDF.DOCNORM"])
def test_hybrid_query_word_weights(index, scorer):
    skip_if_redis_version_below(index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancers"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    return_fields = ["description"]

    weights = {"medical": 3.4, "cancers": 5}

    # test we can run a query with text weights
    weighted_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights=weights,
        yield_text_score_as="text_score",
    )

    weighted_results = index.query(weighted_query)
    assert len(weighted_results) == 7

    # test that weights do change the scores on results
    unweighted_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights={},
        yield_text_score_as="text_score",
    )

    unweighted_results = index.query(unweighted_query)

    # sort both results by description to ensure proper comparisons below
    w_results = sorted(weighted_results, key=lambda doc: doc["description"])
    u_results = sorted(unweighted_results, key=lambda doc: doc["description"])

    for weighted, unweighted in zip(w_results, u_results):
        for word in weights:
            if word in weighted["description"] or word in unweighted["description"]:
                assert float(weighted["text_score"]) > float(unweighted["text_score"])

    # test that weights do change the document score and order of results
    weights = {"medical": 5, "cancers": 3.4}  # switch the weights
    weighted_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights=weights,
        yield_text_score_as="text_score",
    )

    weighted_results = index.query(weighted_query)
    assert weighted_results != unweighted_results


@pytest.mark.asyncio
async def test_hybrid_query_async(async_index):
    await skip_if_redis_version_below_async(async_index.client, "8.4.0")

    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        yield_text_score_as="text_score",
        vector=vector,
        vector_field_name=vector_field,
        yield_vsim_score_as="vsim_score",
        combination_method="RRF",
        yield_combined_score_as="hybrid_score",
        return_fields=return_fields,
    )

    results = await async_index.query(hybrid_query)
    assert isinstance(results, list)
    assert len(results) == 7
    for doc in results:
        assert doc["user"] in [
            "john",
            "derrick",
            "nancy",
            "tyler",
            "tim",
            "taimur",
            "joe",
            "mary",
        ]
        assert int(doc["age"]) in [18, 14, 94, 100, 12, 15, 35]
        assert doc["job"] in ["engineer", "doctor", "dermatologist", "CEO", "dentist"]
        assert doc["credit_score"] in ["high", "low", "medium"]

    hybrid_query = HybridQuery(
        text=text,
        text_field_name=text_field,
        vector=vector,
        vector_field_name=vector_field,
        num_results=3,
        combination_method="RRF",
        yield_combined_score_as="hybrid_score",
    )

    results = await async_index.query(hybrid_query)
    assert len(results) == 3
    assert (
        results[0]["hybrid_score"]
        >= results[1]["hybrid_score"]
        >= results[2]["hybrid_score"]
    )


def test_hybrid_search_not_available_in_server(index):
    if Version(get_redis_version(index.client)) >= Version("8.4.0"):
        pytest.skip("Hybrid search is available in this version of Redis")

    hybrid_query = HybridQuery(
        text="a medical professional with expertise in lung cancer",
        text_field_name="description",
        yield_text_score_as="text_score",
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        yield_vsim_score_as="vsim_score",
        combination_method="RRF",
        yield_combined_score_as="hybrid_score",
        return_fields=["user", "credit_score", "age", "job", "location", "description"],
    )

    with pytest.raises(ResponseError, match=r"unknown command .FT\.HYBRID"):
        index.query(hybrid_query)


@pytest.fixture(params=["flat", "hnsw", "svs-vamana"])
def vector_algorithm_index(request, client, redis_url, redis_test_name):
    skip_if_redis_version_below(client, "8.4.0")
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": redis_test_name("hybrid_vector_method"),
                "prefix": redis_test_name("hybrid_vector_method"),
            },
            "fields": [
                {"name": "body", "type": "text"},
                {
                    "name": "embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 2,
                        "distance_metric": "cosine",
                        "algorithm": request.param,
                        "datatype": "float32",
                    },
                },
            ],
        },
        redis_url=redis_url,
    )
    index.create(overwrite=True, drop=True)
    try:
        index.load(
            [{"body": "fox", "embedding": array_to_buffer([1.0, 0.0], "float32")}]
        )
        yield index
    finally:
        index.delete(drop=True)
        index.disconnect()


@pytest.mark.parametrize(
    "method, radius",
    [("KNN", None), ("RANGE", 0.5), ("RANGE", 0)],
    ids=["knn", "range", "zero-radius"],
)
def test_hybrid_query_vector_algorithm_defaults(vector_algorithm_index, method, radius):
    query = HybridQuery(
        text="fox",
        text_field_name="body",
        vector=[1.0, 0.0],
        vector_field_name="embedding",
        vector_search_method=method,
        range_radius=radius,
        return_fields=["body"],
    )

    results = vector_algorithm_index.query(query)

    assert [result["body"] for result in results] == ["fox"]


@pytest.mark.parametrize("vector_algorithm_index", ["hnsw"], indirect=True)
@pytest.mark.parametrize(
    "method, option, error",
    [
        ("KNN", "knn_ef_runtime", "Invalid EF_RUNTIME value"),
        ("RANGE", "range_epsilon", "Invalid EPSILON value"),
    ],
)
def test_hybrid_query_zero_vector_tuning_reaches_server(
    vector_algorithm_index, method, option, error
):
    query = HybridQuery(
        text="fox",
        text_field_name="body",
        vector=[1.0, 0.0],
        vector_field_name="embedding",
        vector_search_method=method,
        range_radius=0.5,
        **{option: 0},
    )

    with pytest.raises(ResponseError, match=error):
        vector_algorithm_index.query(query)


def _knn(**params):
    return VectorQuery([1.0, 0.0], "embedding", **params)


def _range(**params):
    return VectorRangeQuery([1.0, 0.0], "embedding", distance_threshold=0.5, **params)


def _hybrid(method, **params):
    return HybridQuery(
        text="fox",
        text_field_name="body",
        vector=[1.0, 0.0],
        vector_field_name="embedding",
        vector_search_method=method,
        range_radius=0.5,
        **params,
    )


# Each case: the query, the parameter it sets, and the algorithms whose fields
# Redis 8 accepts that parameter on, as measured.
_RUNTIME_PARAM_QUERIES = {
    "knn-ef_runtime": (lambda: _knn(ef_runtime=10), "ef_runtime", {"hnsw"}),
    "knn-search_window_size": (
        lambda: _knn(search_window_size=20),
        "search_window_size",
        {"svs-vamana"},
    ),
    "knn-use_search_history": (
        lambda: _knn(use_search_history="ON"),
        "use_search_history",
        {"svs-vamana"},
    ),
    "knn-search_buffer_capacity": (
        lambda: _knn(search_buffer_capacity=20),
        "search_buffer_capacity",
        {"svs-vamana"},
    ),
    "range-epsilon": (
        lambda: _range(epsilon=0.01),
        "epsilon",
        {"hnsw", "svs-vamana"},
    ),
    "range-search_window_size": (
        lambda: _range(search_window_size=20),
        "search_window_size",
        set(),
    ),
    "hybrid-knn-ef_runtime": (
        lambda: _hybrid("KNN", knn_ef_runtime=10),
        "ef_runtime",
        {"hnsw"},
    ),
    "hybrid-range-epsilon": (
        lambda: _hybrid("RANGE", range_epsilon=0.01),
        "epsilon",
        {"hnsw", "svs-vamana"},
    ),
}


# The range-search_window_size case uses a deprecated argument on purpose.
@pytest.mark.filterwarnings("ignore:The search_window_size argument:DeprecationWarning")
@pytest.mark.parametrize("case", _RUNTIME_PARAM_QUERIES)
def test_runtime_params_checked_against_vector_algorithm(vector_algorithm_index, case):
    make_query, param, supported_by = _RUNTIME_PARAM_QUERIES[case]
    algorithm = vector_algorithm_index.schema.fields["embedding"].attrs.algorithm

    if algorithm.lower() in supported_by:
        assert vector_algorithm_index.query(make_query()) is not None
    else:
        reason = f"'{algorithm.value}'" if supported_by else "only in KNN queries"
        with pytest.raises(QueryValidationError, match=f"{param} .*{reason}"):
            vector_algorithm_index.query(make_query())


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("vector_algorithm_index", ["flat"], indirect=True)
async def test_batch_query_checks_runtime_params(
    vector_algorithm_index, redis_url, use_async
):
    queries = [_knn(), _knn(ef_runtime=10)]
    with pytest.raises(QueryValidationError, match="ef_runtime .*'FLAT'"):
        if use_async:
            async_index = AsyncSearchIndex(
                vector_algorithm_index.schema, redis_url=redis_url
            )
            try:
                await async_index.batch_query(queries)
            finally:
                await async_index.disconnect()
        else:
            vector_algorithm_index.batch_query(queries)
