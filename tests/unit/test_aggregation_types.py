import warnings
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.commands.search.aggregation import AggregateRequest

from redisvl.index import AsyncSearchIndex, SearchIndex
from redisvl.query.aggregate import AggregateHybridQuery, MultiVectorQuery, Vector
from redisvl.query.filter import Tag
from redisvl.redis.utils import array_to_buffer
from redisvl.schema import IndexSchema


@contextmanager
def assert_no_warnings():
    """Context manager that asserts no warnings are emitted."""
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        yield
        if caught_warnings:
            warning_messages = [str(w.message) for w in caught_warnings]
            pytest.fail(f"Expected no warnings, but got: {warning_messages}")


# Sample data for testing
sample_vector = [0.1, 0.2, 0.3, 0.4]
sample_text = "the toon squad play basketball against a gang of aliens"

sample_vector_2 = [0.1, 0.2, 0.3, 0.4]
sample_vector_3 = [0.5, 0.5]
sample_vector_4 = [0.1, 0.1, 0.1]


# Test Cases
def test_aggregate_hybrid_query():
    text_field_name = "description"
    vector_field_name = "embedding"

    hybrid_query = AggregateHybridQuery(
        text=sample_text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
    )

    assert isinstance(hybrid_query, AggregateRequest)

    # Check default properties
    assert hybrid_query._text == sample_text
    assert hybrid_query._text_field == text_field_name
    assert hybrid_query._vector == sample_vector
    assert hybrid_query._vector_field == vector_field_name
    assert hybrid_query._scorer == "BM25STD"
    assert hybrid_query._filter_expression == None
    assert hybrid_query._alpha == 0.7
    assert hybrid_query._num_results == 10
    assert hybrid_query._loadfields == []
    assert hybrid_query._dialect == 2

    # Check specifying properties
    scorer = "TFIDF"
    filter_expression = Tag("genre") == "comedy"
    alpha = 0.5
    num_results = 8
    return_fields = ["title", "genre", "rating"]
    stopwords = []
    dialect = 2

    hybrid_query = AggregateHybridQuery(
        text=sample_text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
        text_scorer=scorer,
        filter_expression=filter_expression,
        alpha=alpha,
        num_results=num_results,
        return_fields=return_fields,
        stopwords=stopwords,
        dialect=dialect,
    )

    assert hybrid_query._text == sample_text
    assert hybrid_query._text_field == text_field_name
    assert hybrid_query._vector == sample_vector
    assert hybrid_query._vector_field == vector_field_name
    assert hybrid_query._scorer == scorer
    assert hybrid_query._filter_expression == filter_expression
    assert hybrid_query._alpha == 0.5
    assert hybrid_query._num_results == 8
    assert hybrid_query._loadfields == return_fields
    assert hybrid_query._dialect == 2
    assert hybrid_query.stopwords == set()

    # Test stopwords are configurable
    hybrid_query = AggregateHybridQuery(
        sample_text, text_field_name, sample_vector, vector_field_name, stopwords=None
    )
    assert hybrid_query.stopwords == set([])

    hybrid_query = AggregateHybridQuery(
        sample_text,
        text_field_name,
        sample_vector,
        vector_field_name,
        stopwords=["the", "a", "of"],
    )
    assert hybrid_query.stopwords == set(["the", "a", "of"])

    hybrid_query = AggregateHybridQuery(
        sample_text,
        text_field_name,
        sample_vector,
        vector_field_name,
        stopwords="german",
    )
    assert hybrid_query.stopwords != set([])

    with pytest.raises(ValueError):
        hybrid_query = AggregateHybridQuery(
            sample_text,
            text_field_name,
            sample_vector,
            vector_field_name,
            stopwords="gibberish",
        )

    with pytest.raises(TypeError):
        hybrid_query = AggregateHybridQuery(
            sample_text,
            text_field_name,
            sample_vector,
            vector_field_name,
            stopwords=[1, 2, 3],
        )


def test_hybrid_query_with_string_filter():
    """Test that AggregateHybridQuery correctly includes string filter expressions in query string.

    This test ensures that when a string filter expression is passed to AggregateHybridQuery,
    it's properly included in the generated query string and not set to empty.
    Regression test for bug where string filters were being ignored.
    """
    text = "search for document 12345"
    text_field_name = "description"
    vector_field_name = "embedding"

    # Test with string filter expression - should include filter in query string
    string_filter = "@category:{tech|science|engineering}"
    hybrid_query = AggregateHybridQuery(
        text=text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
        filter_expression=string_filter,
    )

    # Check that filter is stored correctly
    assert hybrid_query._filter_expression == string_filter

    # Check that the generated query string includes both text search and filter
    query_string = str(hybrid_query)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string
    assert (
        f"@{text_field_name}:(search | document | 12345) ({string_filter})"
        in query_string
    )
    assert " AND " not in query_string

    # Test with FilterExpression - should also work (existing functionality)
    filter_expression = Tag("category") == "tech"
    hybrid_query_with_filter_expr = AggregateHybridQuery(
        text=text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
        filter_expression=filter_expression,
    )

    # Check that filter is stored correctly
    assert hybrid_query_with_filter_expr._filter_expression == filter_expression

    # Check that the generated query string includes both text search and filter
    query_string_with_filter_expr = str(hybrid_query_with_filter_expr)
    assert (
        f"@{text_field_name}:(search | document | 12345)"
        in query_string_with_filter_expr
    )
    assert (
        f"@{text_field_name}:(search | document | 12345) (@category:{{tech}})"
        in query_string_with_filter_expr
    )
    assert " AND " not in query_string_with_filter_expr

    # Test with no filter - should only have text search
    hybrid_query_no_filter = AggregateHybridQuery(
        text=text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
    )

    query_string_no_filter = str(hybrid_query_no_filter)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string_no_filter
    assert "AND" not in query_string_no_filter

    # Test with wildcard filter - should only have text search (no filter clause)
    hybrid_query_wildcard = AggregateHybridQuery(
        text=text,
        text_field_name=text_field_name,
        vector=sample_vector,
        vector_field_name=vector_field_name,
        filter_expression="*",
    )

    query_string_wildcard = str(hybrid_query_wildcard)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string_wildcard
    assert "AND" not in query_string_wildcard


def test_hybrid_query_text_weights():
    # verify word weights get added into the raw Redis query syntax
    vector = [0.1, 0.1, 0.5]
    vector_field = "user_embedding"

    query = AggregateHybridQuery(
        text="query string alpha bravo delta tango alpha",
        text_field_name="description",
        vector=vector,
        vector_field_name=vector_field,
        text_weights={"alpha": 2, "delta": 0.555, "gamma": 0.95},
    )

    assert (
        str(query)
        == "(~@description:(query | string | alpha=>{$weight:2} | bravo | delta=>{$weight:0.555} | tango | alpha=>{$weight:2}))=>[KNN 10 @user_embedding $vector AS vector_distance] SCORER BM25STD ADDSCORES DIALECT 2 APPLY (2 - (@vector_distance + abs(@vector_distance))/2)/2 AS vector_similarity APPLY @__score AS text_score APPLY 0.30000000000000004*@text_score + 0.7*@vector_similarity AS hybrid_score SORTBY 2 @hybrid_score DESC MAX 10"
    )

    # raise an error if weights are not positive floats
    with pytest.raises(ValueError):
        _ = AggregateHybridQuery(
            text="sample text query",
            text_field_name="description",
            vector=vector,
            vector_field_name=vector_field,
            text_weights={"first": 0.2, "second": -0.1},
        )


def test_aggregate_hybrid_query_text_weights_validation():
    """Test that AggregateHybridQuery validates text_weights properly."""
    vector = [0.1, 0.2, 0.3, 0.4]
    vector_field = "embedding"

    with pytest.raises(ValueError):
        _ = AggregateHybridQuery(
            text="sample text query",
            text_field_name="description",
            vector=vector,
            vector_field_name=vector_field,
            text_weights={"first": 0.2, "second": "0.1"},
        )

    # no error if weights dictionary is empty or None
    query = AggregateHybridQuery(
        text="sample text query",
        text_field_name="description",
        vector=vector,
        vector_field_name=vector_field,
        text_weights={},
    )
    assert query

    query = AggregateHybridQuery(
        text="sample text query",
        text_field_name="description",
        vector=vector,
        vector_field_name=vector_field,
        text_weights=None,
    )
    assert query

    # no error if the words in weights dictionary don't appear in query
    query = AggregateHybridQuery(
        text="sample text query",
        text_field_name="description",
        vector=vector,
        vector_field_name=vector_field,
        text_weights={"alpha": 0.2, "bravo": 0.4},
    )
    assert query

    # we can access the word weights on a query object
    assert query.text_weights == {"alpha": 0.2, "bravo": 0.4}

    # we can change the text weights on a query object
    query.set_text_weights(weights={"new": 0.3, "words": 0.125, "here": 99})
    assert query.text_weights == {"new": 0.3, "words": 0.125, "here": 99}

    query.set_text_weights(weights={})
    assert query.text_weights == {}


def test_multi_vector_query():
    # test we require Vector objects
    with pytest.raises(TypeError):
        _ = MultiVectorQuery()

    with pytest.raises(TypeError):
        _ = MultiVectorQuery(vector=[sample_vector])

    with pytest.raises(TypeError):
        _ = MultiVectorQuery(vectors=[[0.1, 0.1, 0.1], "field_1"])

    # test we can initialize with a single vector and single field name
    multivector_query = MultiVectorQuery(
        Vector(vector=sample_vector, field_name="field_1")
    )

    # check default properties
    assert multivector_query._vectors == [
        Vector(vector=sample_vector, field_name="field_1")
    ]
    assert multivector_query._vectors[0].field_name == "field_1"
    assert multivector_query._vectors[0].weight == 1.0
    assert multivector_query._vectors[0].dtype == "float32"
    assert multivector_query._vectors[0].max_distance == 2.0
    assert multivector_query._filter_expression == None
    assert multivector_query._num_results == 10
    assert multivector_query._loadfields == []
    assert multivector_query._dialect == 2

    # test we can initialize with multiple Vectors
    vectors = [sample_vector, sample_vector_2, sample_vector_3, sample_vector_4]
    vector_field_names = ["field_1", "field_2", "field_3", "field_4"]
    weights = [0.2, 0.5, 0.6, 0.1]
    dtypes = ["float32", "float32", "float32", "float32"]
    distances = [2.0, 1.5, 0.4, 0.01]

    args = []
    for vec, field, weight, dtype, distance in zip(
        vectors, vector_field_names, weights, dtypes, distances
    ):
        args.append(
            Vector(
                vector=vec,
                field_name=field,
                weight=weight,
                dtype=dtype,
                max_distance=distance,
            )
        )

    multivector_query = MultiVectorQuery(vectors=args)

    assert len(multivector_query._vectors) == 4
    assert multivector_query._vectors == args

    # test defaults can be overwritten
    filter_expression = Tag("user group") == ["group A", "group C"]

    multivector_query = MultiVectorQuery(
        vectors=args,
        filter_expression=filter_expression,
        num_results=5,
        return_fields=["field_1", "user name", "address"],
        dialect=4,
    )

    assert multivector_query._filter_expression == filter_expression
    assert multivector_query._num_results == 5
    assert multivector_query._loadfields == ["field_1", "user name", "address"]
    assert multivector_query._dialect == 4


def test_multi_vector_query_string():
    # if a single weight is passed it is applied to all similarity scores
    field_1 = "text embedding"
    field_2 = "image embedding"
    weight_1 = 0.2
    weight_2 = 0.7
    max_distance_1 = 0.7
    max_distance_2 = 1.8
    vectors = [
        Vector(
            vector=sample_vector_2,
            field_name=field_1,
            weight=weight_1,
            max_distance=max_distance_1,
        ),
        Vector(
            vector=sample_vector_3,
            field_name=field_2,
            weight=weight_2,
            max_distance=max_distance_2,
        ),
    ]
    multi_vector_query = MultiVectorQuery(vectors=vectors)

    assert (
        str(multi_vector_query)
        == f"@{field_1}:[VECTOR_RANGE {max_distance_1} $vector_0]=>{{$YIELD_DISTANCE_AS: distance_0}} @{field_2}:[VECTOR_RANGE {max_distance_2} $vector_1]=>{{$YIELD_DISTANCE_AS: distance_1}} SCORER TFIDF DIALECT 2 APPLY (2 - (@distance_0 + abs(@distance_0))/2)/2 AS score_0 APPLY (2 - (@distance_1 + abs(@distance_1))/2)/2 AS score_1 APPLY @score_0 * {weight_1} + @score_1 * {weight_2} AS combined_score SORTBY 2 @combined_score DESC MAX 10"
    )

    # The filter is intersected with whitespace and parenthesized, so a union
    # inside it cannot bind across the vector range clauses. Regression
    # coverage for issue #708.
    range_clauses = (
        f"@{field_1}:[VECTOR_RANGE {max_distance_1} $vector_0]"
        f"=>{{$YIELD_DISTANCE_AS: distance_0}} "
        f"@{field_2}:[VECTOR_RANGE {max_distance_2} $vector_1]"
        f"=>{{$YIELD_DISTANCE_AS: distance_1}}"
    )

    def query_string_for(filter_expression):
        return MultiVectorQuery(
            vectors=vectors, filter_expression=filter_expression
        )._build_query_string()

    assert query_string_for(Tag("category") == "tech") == (
        f"{range_clauses} (@category:{{tech}})"
    )
    assert (
        query_string_for("@a:{x} | @b:{y}") == f"{range_clauses} (@a:{{x}} | @b:{{y}})"
    )

    # A wildcard filter contributes no clause. This class had no such guard, so
    # it emitted "(...) (*)", which Redis rejects with a syntax error -- "(*)"
    # is valid as a KNN pre-filter but never as an intersection operand.
    assert query_string_for("*") == range_clauses
    assert query_string_for(None) == range_clauses


@pytest.mark.asyncio
@pytest.mark.parametrize("async_client", [False, True])
@pytest.mark.parametrize("mutation", ["reverse", "replace", "single_vector"])
async def test_multivector_query_keeps_compiled_fields_and_vector_params_aligned(
    async_client, mutation
):
    schema = IndexSchema.from_dict(
        {
            "index": {"name": "test_idx", "prefix": "test"},
            "fields": [
                {
                    "name": name,
                    "type": "vector",
                    "attrs": {
                        "dims": 2,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                }
                for name in ("text_embedding", "image_embedding")
            ],
        }
    )
    text = Vector(vector=[1.0, 0.0], field_name="text_embedding", weight=0.2)
    image = Vector(vector=[0.0, 1.0], field_name="image_embedding", weight=0.8)
    vectors = [text, image]
    query = MultiVectorQuery(vectors=text if mutation == "single_vector" else vectors)

    # Like a real multi-query workload, reuse the original list or Vector to
    # prepare a subsequent query after the first has already been compiled.
    if mutation == "reverse":
        vectors.reverse()
    elif mutation == "replace":
        vectors[0] = Vector(vector=[0.5, 0.5], field_name="text_embedding")
    else:
        text.vector = [0.5, 0.5]

    # Exercise the public index and redis-py's command serialization; fake
    # only the network boundary so we can inspect FT.AGGREGATE and PARAMS.
    if async_client:
        client = AsyncRedis(protocol=2)
        client.execute_command = AsyncMock(return_value=[0])
        index = AsyncSearchIndex(schema=schema, redis_client=client)
        assert await index.query(query) == []
    else:
        client = Redis(protocol=2)
        client.execute_command = Mock(return_value=[0])
        index = SearchIndex(schema=schema, redis_client=client)
        assert index.query(query) == []

    args = client.execute_command.call_args.args
    assert args[:2] == ("FT.AGGREGATE", "test_idx")
    assert "@text_embedding:[VECTOR_RANGE 2.0 $vector_0]" in args[2]
    expected_params = ("vector_0", array_to_buffer([1.0, 0.0], "float32"))
    if mutation != "single_vector":
        assert "@image_embedding:[VECTOR_RANGE 2.0 $vector_1]" in args[2]
        expected_params += ("vector_1", array_to_buffer([0.0, 1.0], "float32"))
    assert args[args.index("PARAMS") + 2 :] == expected_params


def test_vector_object_validation():
    # test an error is raised if none of the field names are present
    with pytest.raises(ValueError):
        _ = Vector()

    with pytest.raises(ValueError):
        _ = Vector(
            vector=[],
            field_name=[],
        )

    # test an error is raised if the type of vector or fields are incorrect
    # no list of list of floats
    with pytest.raises(ValueError):
        _ = Vector(
            vector=[sample_vector, sample_vector_2, sample_vector_3],
            field_name="text embedding",
        )

    # no list as field name
    with pytest.raises(ValueError):
        _ = Vector(
            vector=sample_vector,
            field_name=["text embedding", "image embedding", "features"],
        )

    # dtype must be one of the supported values
    with pytest.raises(ValueError):
        _ = Vector(vector=sample_vector, field_name="text embedding", dtype="float")

    with pytest.raises(ValueError):
        _ = Vector(vector=sample_vector, field_name="text embedding", dtype="normal")

    with pytest.raises(ValueError):
        _ = Vector(vector=sample_vector, field_name="text embedding", dtype="")

    for dtype in ["bfloat16", "float16", "float32", "float64", "int8", "uint8"]:
        vec = Vector(vector=sample_vector, field_name="text embedding", dtype=dtype)
        assert isinstance(vec, Vector)

    # max_distance is bounded to [0, 2.0]
    for distance in [-0.1, 2.001, 35, -float("inf"), +float("inf"), True, "0.5"]:
        with pytest.raises(ValueError):
            vec = Vector(
                vector=sample_vector, field_name="text embedding", max_distance=distance
            )

    # Assignment is validated too, since max_distance is interpolated into the query.
    vec = Vector(vector=sample_vector, field_name="text embedding")
    with pytest.raises(ValueError):
        vec.max_distance = "1) | @x:[0 inf]"


def test_vector_object_handles_byte_conversion():
    # test that passing an array of floats gets converted to bytes
    vec = Vector(vector=sample_vector, field_name="field 1", dtype="float16")
    assert vec.vector == array_to_buffer(sample_vector, dtype="float16")

    # test we can pass an array of floats and convert to all supported dtypes
    for datatype in ["bfloat16", "float16", "float32", "float64"]:
        vec = Vector(vector=sample_vector, field_name="field 1", dtype=datatype)
        assert vec.vector == array_to_buffer(sample_vector, dtype=datatype)

    # test that passing in a byte string it is stored unchanged
    for datatype in ["bfloat16", "float16", "float32", "float64"]:
        byte_string = array_to_buffer(sample_vector, datatype)
        vec = Vector(vector=byte_string, field_name="field 1")
        assert vec.vector == byte_string
