import logging

import pytest
from redis.commands.search.document import Document
from redis.commands.search.query import Query
from redis.commands.search.result import Result

from redisvl.index.index import (
    _convert_and_drop_empty_rows,
    process_aggregate_results,
    process_results,
)
from redisvl.query import CountQuery, FilterQuery, RangeQuery, TextQuery, VectorQuery
from redisvl.query.filter import Tag
from redisvl.query.query import VectorRangeQuery
from redisvl.schema import IndexSchema

# Sample data for testing
sample_vector = [0.1, 0.2, 0.3, 0.4]


# Test Cases


def test_count_query():
    # Create a filter expression
    filter_expression = Tag("brand") == "Nike"
    count_query = CountQuery(filter_expression)

    # Check properties
    assert isinstance(count_query, Query)
    assert isinstance(count_query.query, Query)
    assert isinstance(count_query.params, dict)
    assert count_query.params == {}

    # Test set_filter functionality
    new_filter_expression = Tag("category") == "Sportswear"
    count_query.set_filter(new_filter_expression)
    assert count_query.filter == new_filter_expression

    fake_result = Result([2], "")
    assert process_results(fake_result, count_query, "json") == 2


def test_filter_query():
    # Create a filter expression
    filter_expression = Tag("brand") == "Nike"
    return_fields = ["brand", "price"]
    filter_query = FilterQuery(filter_expression, return_fields, 10)

    # Check properties
    assert filter_query._return_fields == return_fields
    assert filter_query._num_results == 10
    assert filter_query.filter == filter_expression
    assert isinstance(filter_query, Query)
    assert isinstance(filter_query.query, Query)
    assert isinstance(filter_query.params, dict)
    assert filter_query.params == {}
    assert filter_query._dialect == 2
    assert filter_query._sortby is None
    assert filter_query._in_order is False

    # Test set_filter functionality
    new_filter_expression = Tag("category") == "Sportswear"
    filter_query.set_filter(new_filter_expression)
    assert filter_query.filter == new_filter_expression

    # Test paging functionality
    filter_query.paging(5, 7)
    assert filter_query._offset == 5
    assert filter_query._num == 7
    assert filter_query._num_results == 10

    # Test sort_by functionality
    filter_query = FilterQuery(
        filter_expression, return_fields, num_results=10, sort_by="price"
    )
    assert filter_query._sortby is not None

    # Test in_order functionality
    filter_query = FilterQuery(
        filter_expression, return_fields, num_results=10, in_order=True
    )
    assert filter_query._in_order


def test_vector_query():
    # Create a vector query
    vector_query = VectorQuery(
        sample_vector, "vector_field", ["field1", "field2"], dialect=3, num_results=10
    )

    # Check properties
    assert vector_query._vector == sample_vector
    assert vector_query._vector_field_name == "vector_field"
    assert vector_query._num_results == 10
    assert vector_query._return_fields == ["field1", "field2", "vector_distance"]
    assert isinstance(vector_query, Query)
    assert isinstance(vector_query.query, Query)
    assert isinstance(vector_query.params, dict)
    assert vector_query.params != {}
    assert vector_query._dialect == 3
    assert vector_query._sortby.args[0] == VectorQuery.DISTANCE_ID
    assert vector_query._in_order is False

    # Test set_filter functionality
    new_filter_expression = Tag("category") == "Sportswear"
    vector_query.set_filter(new_filter_expression)
    assert vector_query.filter == new_filter_expression

    # Test paging functionality
    vector_query.paging(5, 7)
    assert vector_query._offset == 5
    assert vector_query._num == 7
    assert vector_query._num_results == 10

    # Test sort_by functionality
    vector_query = VectorQuery(
        sample_vector,
        "vector_field",
        ["field1", "field2"],
        dialect=3,
        num_results=10,
        sort_by="field2",
    )
    assert vector_query._sortby.args[0] == "field2"

    # Test in_order functionality
    vector_query = VectorQuery(
        sample_vector,
        "vector_field",
        ["field1", "field2"],
        dialect=3,
        num_results=10,
        in_order=True,
    )
    assert vector_query._in_order


def test_range_query():
    # Create a filter expression
    filter_expression = Tag("brand") == "Nike"

    # Create a RangeQuery instance
    range_query = RangeQuery(
        sample_vector, "vector_field", ["field1"], filter_expression, num_results=10
    )

    # Check properties
    assert range_query._vector == sample_vector
    assert range_query._vector_field_name == "vector_field"
    assert range_query._num_results == 10
    assert range_query.distance_threshold == 0.2
    assert "field1" in range_query._return_fields
    assert isinstance(range_query, Query)
    assert isinstance(range_query.query, Query)
    assert isinstance(range_query.params, dict)
    assert range_query.params != {}
    assert range_query._sortby.args[0] == RangeQuery.DISTANCE_ID

    # Test set_distance_threshold functionality
    range_query.set_distance_threshold(0.1)
    assert range_query.distance_threshold == 0.1

    # Test set_filter functionality
    new_filter_expression = Tag("category") == "Outdoor"
    range_query.set_filter(new_filter_expression)
    assert range_query.filter == new_filter_expression

    # Test paging functionality
    range_query.paging(5, 7)
    assert range_query._offset == 5
    assert range_query._num == 7
    assert range_query._num_results == 10

    # Test sort_by functionality
    range_query = RangeQuery(
        sample_vector,
        "vector_field",
        ["field1"],
        filter_expression,
        num_results=10,
        sort_by="field1",
    )
    assert range_query._sortby.args[0] == "field1"

    # Test in_order functionality
    range_query = RangeQuery(
        sample_vector,
        "vector_field",
        ["field1"],
        filter_expression,
        num_results=10,
        in_order=True,
    )
    assert range_query._in_order


def test_text_query():
    text_string = "the toon squad play basketball against a gang of aliens"
    text_field_name = "description"
    return_fields = ["title", "genre", "rating"]
    text_query = TextQuery(
        text=text_string,
        text_field_name=text_field_name,
        return_fields=return_fields,
        text_scorer="BM25",
        return_score=False,
    )

    # Check properties
    assert text_query._return_fields == return_fields
    assert text_query._num_results == 10

    assert isinstance(text_query, Query)
    assert isinstance(text_query.query, Query)
    assert isinstance(text_query.params, dict)
    assert text_query.params == {}
    assert text_query._dialect == 2
    assert text_query._in_order == False

    # Test paging functionality
    text_query.paging(5, 7)
    assert text_query._offset == 5
    assert text_query._num == 7
    assert text_query._num_results == 10

    # Test sort_by functionality
    filter_expression = Tag("genre") == "comedy"
    scorer = "TFIDF"
    text_query = TextQuery(
        text_string,
        text_field_name,
        scorer,
        filter_expression,
        return_fields,
        num_results=10,
        sort_by="rating",
    )
    assert text_query._sortby is not None

    # Test in_order functionality
    text_query = TextQuery(
        text_string,
        text_field_name,
        scorer,
        filter_expression,
        return_fields,
        num_results=10,
        in_order=True,
    )
    assert text_query._in_order

    # Test stopwords are configurable
    text_query = TextQuery(text_string, text_field_name, stopwords=None)
    assert text_query.stopwords == set([])

    text_query = TextQuery(
        text_string, text_field_name, stopwords=set(["the", "a", "of"])
    )
    assert text_query.stopwords == set(["the", "a", "of"])

    text_query = TextQuery(text_string, text_field_name, stopwords="german")
    assert text_query.stopwords != set([])

    with pytest.raises(ValueError):
        text_query = TextQuery(text_string, text_field_name, stopwords="gibberish")

    with pytest.raises(TypeError):
        text_query = TextQuery(text_string, text_field_name, stopwords=[1, 2, 3])

    # test that filter expression is set correctly
    text_query.set_filter(filter_expression)
    assert text_query.filter == filter_expression


@pytest.mark.parametrize(
    "text, stopwords",
    [("the a an", "english"), ("only", {"only"}), (", “ ”", None)],
)
def test_text_query_rejects_empty_tokenized_text(text, stopwords):
    with pytest.raises(
        ValueError, match="text string cannot be empty after removing stopwords"
    ):
        TextQuery(text=text, text_field_name="body", stopwords=stopwords)


def test_text_query_keeps_stopwords_when_disabled():
    query = TextQuery("the a an", text_field_name="body", stopwords=None)
    assert "@body:(the | a | an)" in str(query)


@pytest.mark.parametrize("text", ["", "  "])
def test_text_query_rejects_empty_text_without_stopwords(text):
    with pytest.raises(ValueError, match="^text string cannot be empty$"):
        TextQuery(text, "body", stopwords=None)


def test_text_query_validates_filter_before_stopword_content():
    with pytest.raises(TypeError):
        TextQuery("the", "body", filter_expression=123)


def test_text_query_with_string_filter():
    """Test that TextQuery correctly includes string filter expressions in query string.

    This test ensures that when a string filter expression is passed to TextQuery,
    it's properly included in the generated query string and not set to empty.
    Regression test for bug where string filters were being ignored.
    """
    text = "search for document 12345"
    text_field_name = "description"

    # Test with string filter expression - should include filter in query string
    string_filter = "@category:{tech|science|engineering}"
    text_query = TextQuery(
        text=text,
        text_field_name=text_field_name,
        filter_expression=string_filter,
    )

    # Check that filter is stored correctly
    assert text_query.filter == string_filter

    # Check that the generated query string includes both text search and filter
    query_string = str(text_query)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string
    assert (
        f"@{text_field_name}:(search | document | 12345) ({string_filter})"
        in query_string
    )
    assert " AND " not in query_string

    # Test with FilterExpression - should also work (existing functionality)
    filter_expression = Tag("category") == "tech"
    text_query_with_filter_expr = TextQuery(
        text=text,
        text_field_name=text_field_name,
        filter_expression=filter_expression,
    )

    # Check that filter is stored correctly
    assert text_query_with_filter_expr.filter == filter_expression

    # Check that the generated query string includes both text search and filter
    query_string_with_filter_expr = str(text_query_with_filter_expr)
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
    text_query_no_filter = TextQuery(
        text=text,
        text_field_name=text_field_name,
    )

    query_string_no_filter = str(text_query_no_filter)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string_no_filter
    assert "AND" not in query_string_no_filter

    # Test with wildcard filter - should only have text search (no filter clause)
    text_query_wildcard = TextQuery(
        text=text,
        text_field_name=text_field_name,
        filter_expression="*",
    )

    query_string_wildcard = str(text_query_wildcard)
    assert f"@{text_field_name}:(search | document | 12345)" in query_string_wildcard
    assert "AND" not in query_string_wildcard


def test_vector_query_prefilter_shapes():
    """A KNN pre-filter is parenthesized unless it is the bare wildcard.

    Redis rejects a bare multi-clause pre-filter outright, so a union filter
    could not run at all, and an empty filter produced "=>[KNN ...]", which is
    also a syntax error. Match-everything stays the bare "*", which is the
    documented form and the one shape where "(*)" would be needless churn.
    Regression coverage for issue #708.
    """
    knn = "[KNN 10 @embedding $vector AS vector_distance]"

    def prefilter_for(filter_expression):
        return VectorQuery(
            vector=[0.1, 0.2, 0.3],
            vector_field_name="embedding",
            filter_expression=filter_expression,
        )._build_query_string()

    # A real filter is parenthesized, single clause included.
    assert prefilter_for("@category:{tech}") == f"(@category:{{tech}})=>{knn}"
    assert prefilter_for(Tag("category") == "tech") == f"(@category:{{tech}})=>{knn}"

    # A top-level union must not bind across the "=>" pre-filter boundary.
    assert prefilter_for("@a:{x} | @b:{y}") == f"(@a:{{x}} | @b:{{y}})=>{knn}"

    assert prefilter_for(None) == f"*=>{knn}"
    assert prefilter_for("*") == f"*=>{knn}"
    assert prefilter_for("") == f"*=>{knn}"


def test_vector_range_query_filter_is_parenthesised():
    """The filter clause carries its own parentheses rather than the whole query.

    Without them a raw-string union binds across the intersection, so the query
    matches documents outside the vector range. The outer parentheses the old
    form wrapped around everything were redundant: the string is always a
    complete FT.SEARCH argument, never an embedded operand. See issue #708.
    """
    base = (
        "@embedding:[VECTOR_RANGE $distance_threshold $vector]"
        "=>{$YIELD_DISTANCE_AS: vector_distance}"
    )

    def query_string_for(filter_expression):
        return VectorRangeQuery(
            vector=[0.1, 0.2, 0.3],
            vector_field_name="embedding",
            distance_threshold=0.2,
            filter_expression=filter_expression,
        )._build_query_string()

    assert query_string_for("@category:{tech}") == f"{base} (@category:{{tech}})"
    assert query_string_for("@a:{x} | @b:{y}") == f"{base} (@a:{{x}} | @b:{{y}})"
    assert query_string_for(None) == base
    assert query_string_for("*") == base


@pytest.mark.skip("Test is flaking")
def test_text_query_word_weights():
    # verify word weights get added into the raw Redis query syntax
    query = TextQuery(
        text="query string alpha bravo delta tango alpha",
        text_field_name="description",
        text_weights={"alpha": 2, "delta": 0.555, "gamma": 0.95},
    )

    assert (
        str(query)
        == "@description:(query | string | alpha=>{$weight:2} | bravo | delta=>{$weight:0.555} | tango | alpha=>{$weight:2}) SCORER BM25STD WITHSCORES DIALECT 2 LIMIT 0 10"
    )

    # raise an error if weights are not positive floats
    with pytest.raises(ValueError):
        _ = TextQuery(
            text="sample text query",
            text_field_name="description",
            text_weights={"first": 0.2, "second": -0.1},
        )

    with pytest.raises(ValueError):
        _ = TextQuery(
            text="sample text query",
            text_field_name="description",
            text_weights={"first": 0.2, "second": "0.1"},
        )

    # no error if weights dictionary is empty or None
    query = TextQuery(
        text="sample text query", text_field_name="description", text_weights={}
    )
    assert query

    query = TextQuery(
        text="sample text query", text_field_name="description", text_weights=None
    )
    assert query

    # no error if the words in weights dictionary don't appear in query
    query = TextQuery(
        text="sample text query",
        text_field_name="description",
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


@pytest.mark.parametrize(
    "query",
    [
        CountQuery(),
        FilterQuery(),
        VectorQuery(vector=[1, 2, 3], vector_field_name="vector"),
        RangeQuery(vector=[1, 2, 3], vector_field_name="vector"),
    ],
)
def test_query_modifiers(query):
    expected_fields = ["test"]

    query.paging(3, 5)
    assert query._offset == 3
    assert query._num == 5

    query.dialect(4)
    assert query._dialect == 4

    query.in_order()
    assert query._in_order

    query.sort_by("time")
    assert query._sortby.args[0] == "time"

    query.scorer("BM25")
    assert query._scorer == "BM25"

    query.timeout(20)
    assert query._timeout == 20

    query.slop(10)
    assert query._slop == 10

    query.verbatim()
    assert query._verbatim

    query.no_content()
    assert query._no_content

    query.no_stopwords()
    assert query._no_stopwords

    query.with_scores()
    assert query._with_scores

    query.limit_fields("test")
    assert query._fields == expected_fields

    f = Tag("test") == "foo"
    query.set_filter(f)
    assert query._filter_expression == f

    # double check all other states
    assert query._offset == 3
    assert query._num == 5
    assert query._dialect == 4
    assert query._in_order
    assert query._sortby.args[0] == "time"
    assert query._scorer == "BM25"
    assert query._timeout == 20
    assert query._slop == 10
    assert query._verbatim
    assert query._no_content
    assert query._no_stopwords
    assert query._with_scores
    assert query._fields == expected_fields


@pytest.mark.parametrize(
    "query",
    [
        CountQuery(),
        FilterQuery(),
        VectorQuery(vector=[1, 2, 3], vector_field_name="vector"),
        RangeQuery(vector=[1, 2, 3], vector_field_name="vector"),
    ],
)
def test_string_filter_expressions(query):
    # No filter
    query.set_filter("*")
    assert query._filter_expression == "*"

    # Simple full text search
    query.set_filter("hello world")
    assert query._filter_expression == "hello world"
    assert query.query_string().__contains__("hello world")

    # Optional flag
    query.set_filter("~(@description:(hello | world))")
    assert query._filter_expression == "~(@description:(hello | world))"
    assert query.query_string().__contains__("~(@description:(hello | world))")


def test_vector_query_hybrid_policy():
    """Test that VectorQuery correctly handles hybrid policy parameters."""
    # Create a vector query with hybrid policy
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", hybrid_policy="BATCHES"
    )

    # Check properties
    assert vector_query.hybrid_policy == "BATCHES"
    assert vector_query.batch_size is None

    # Check query string
    query_string = str(vector_query)
    assert "HYBRID_POLICY BATCHES" in query_string

    # Test with batch size
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", hybrid_policy="BATCHES", batch_size=50
    )

    # Check properties
    assert vector_query.hybrid_policy == "BATCHES"
    assert vector_query.batch_size == 50

    # Check query string
    query_string = str(vector_query)
    assert "HYBRID_POLICY BATCHES BATCH_SIZE 50" in query_string

    # Test with ADHOC_BF policy
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", hybrid_policy="ADHOC_BF"
    )

    # Check properties
    assert vector_query.hybrid_policy == "ADHOC_BF"

    # Check query string
    query_string = str(vector_query)
    assert "HYBRID_POLICY ADHOC_BF" in query_string


def test_vector_query_set_hybrid_policy():
    """Test that VectorQuery setter methods work properly."""
    # Create a vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Initially no hybrid policy
    assert vector_query.hybrid_policy is None
    assert "HYBRID_POLICY" not in str(vector_query)

    # Set hybrid policy
    vector_query.set_hybrid_policy("BATCHES")

    # Check properties
    assert vector_query.hybrid_policy == "BATCHES"

    # Check query string
    query_string = str(vector_query)
    assert "HYBRID_POLICY BATCHES" in query_string

    # Set batch size
    vector_query.set_batch_size(100)

    # Check properties
    assert vector_query.batch_size == 100

    # Check query string
    query_string = str(vector_query)
    assert "HYBRID_POLICY BATCHES BATCH_SIZE 100" in query_string


def test_vector_query_invalid_hybrid_policy():
    """Test error handling for invalid hybrid policy values."""
    # Test with invalid hybrid policy
    with pytest.raises(ValueError, match=r"hybrid_policy must be one of.*"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", hybrid_policy="INVALID")

    # Create a valid vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid hybrid policy
    with pytest.raises(ValueError, match=r"hybrid_policy must be one of.*"):
        vector_query.set_hybrid_policy("INVALID")

    # Test with invalid batch size types
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        vector_query.set_batch_size("50")

    # Test with invalid batch size values
    with pytest.raises(ValueError, match="batch_size must be positive"):
        vector_query.set_batch_size(0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        vector_query.set_batch_size(-10)


def test_vector_range_query_epsilon():
    """Test that VectorRangeQuery correctly handles epsilon parameter."""
    # Create a range query with epsilon
    range_query = VectorRangeQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", epsilon=0.05, distance_threshold=0.3
    )

    # Check properties
    assert range_query.epsilon == 0.05
    assert range_query.distance_threshold == 0.3

    # Check query string
    query_string = str(range_query)
    assert "$EPSILON: 0.05" in query_string

    # Test setting epsilon
    range_query.set_epsilon(0.1)
    assert range_query.epsilon == 0.1
    assert "$EPSILON: 0.1" in str(range_query)


def test_vector_range_query_invalid_epsilon():
    """Test error handling for invalid epsilon values."""
    # Test with invalid epsilon type
    with pytest.raises(TypeError, match="epsilon must be of type float or int"):
        VectorRangeQuery([0.1, 0.2, 0.3, 0.4], "vector_field", epsilon="0.05")

    # Test with negative epsilon
    with pytest.raises(ValueError, match="epsilon must be non-negative"):
        VectorRangeQuery([0.1, 0.2, 0.3, 0.4], "vector_field", epsilon=-0.05)

    # Create a valid range query
    range_query = VectorRangeQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid epsilon
    with pytest.raises(TypeError, match="epsilon must be of type float or int"):
        range_query.set_epsilon("0.05")

    with pytest.raises(ValueError, match="epsilon must be non-negative"):
        range_query.set_epsilon(-0.05)


def test_vector_range_query_construction():
    """Unit test: Test the construction of VectorRangeQuery with various parameters."""
    # Basic range query
    basic_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score"],
        distance_threshold=0.2,
    )

    query_string = str(basic_query)
    assert "VECTOR_RANGE $distance_threshold $vector" in query_string
    assert "$YIELD_DISTANCE_AS: vector_distance" in query_string
    assert "HYBRID_POLICY" not in query_string

    # Range query with epsilon
    epsilon_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score"],
        distance_threshold=0.2,
        epsilon=0.05,
    )

    query_string = str(epsilon_query)
    assert "VECTOR_RANGE $distance_threshold $vector" in query_string
    assert "$YIELD_DISTANCE_AS: vector_distance" in query_string
    assert "$EPSILON: 0.05" in query_string
    assert epsilon_query.epsilon == 0.05
    assert "EPSILON" not in epsilon_query.params

    # Range query with hybrid policy
    hybrid_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score"],
        distance_threshold=0.2,
        hybrid_policy="BATCHES",
    )

    query_string = str(hybrid_query)
    # Hybrid policy should not be in the query string
    assert "HYBRID_POLICY" not in query_string
    assert hybrid_query.hybrid_policy == "BATCHES"
    assert hybrid_query.params["HYBRID_POLICY"] == "BATCHES"

    # Range query with hybrid policy and batch size
    batch_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score"],
        distance_threshold=0.2,
        hybrid_policy="BATCHES",
        batch_size=50,
    )

    query_string = str(batch_query)
    # Hybrid policy and batch size should not be in the query string
    assert "HYBRID_POLICY" not in query_string
    assert "BATCH_SIZE" not in query_string
    assert batch_query.hybrid_policy == "BATCHES"
    assert batch_query.batch_size == 50
    assert batch_query.params["HYBRID_POLICY"] == "BATCHES"
    assert batch_query.params["BATCH_SIZE"] == 50


def test_vector_range_query_setter_methods():
    """Unit test: Test setter methods for VectorRangeQuery parameters."""
    # Create a basic query
    query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        distance_threshold=0.2,
    )

    # Verify initial state
    assert query.epsilon is None
    assert query.hybrid_policy is None
    assert query.batch_size is None
    assert "$EPSILON" not in str(query)
    assert "HYBRID_POLICY" not in query.params
    assert "BATCH_SIZE" not in query.params

    # Set epsilon
    query.set_epsilon(0.1)
    assert query.epsilon == 0.1
    assert "$EPSILON: 0.1" in str(query)

    # Set hybrid policy
    query.set_hybrid_policy("BATCHES")
    assert query.hybrid_policy == "BATCHES"
    assert query.params["HYBRID_POLICY"] == "BATCHES"

    # Set batch size
    query.set_batch_size(25)
    assert query.batch_size == 25
    assert query.params["BATCH_SIZE"] == 25


def test_vector_range_query_error_handling():
    """Unit test: Test error handling for invalid VectorRangeQuery parameters."""
    # Create a basic query
    query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        distance_threshold=0.2,
    )

    # Test invalid epsilon
    with pytest.raises(TypeError, match="epsilon must be of type float or int"):
        query.set_epsilon("0.1")  # type: ignore

    with pytest.raises(ValueError, match="epsilon must be non-negative"):
        query.set_epsilon(-0.1)

    # A bool is an int, and NaN fails every comparison, so neither is a radius.
    with pytest.raises(TypeError, match="distance_threshold must be a real number"):
        query.set_distance_threshold(True)

    with pytest.raises(ValueError, match="distance_threshold must be non-negative"):
        query.set_distance_threshold(float("nan"))

    # Test invalid hybrid policy
    with pytest.raises(ValueError, match="hybrid_policy must be one of"):
        query.set_hybrid_policy("INVALID")

    # Test invalid batch size
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        query.set_batch_size(10.5)  # type: ignore

    with pytest.raises(ValueError, match="batch_size must be positive"):
        query.set_batch_size(0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        query.set_batch_size(-10)

    # Removed: Test invalid ef_runtime since VectorRangeQuery doesn't use EF_RUNTIME


def test_vector_range_query_search_window_size():
    """Test that VectorRangeQuery correctly handles search_window_size parameter (SVS-VAMANA)."""
    # Create a range query with search_window_size
    range_query = VectorRangeQuery(
        [0.1, 0.2, 0.3, 0.4],
        "vector_field",
        distance_threshold=0.3,
        search_window_size=40,
    )

    # Check properties
    assert range_query.search_window_size == 40

    # Check query string
    query_string = str(range_query)
    assert "$SEARCH_WINDOW_SIZE: 40" in query_string


def test_vector_range_query_invalid_search_window_size():
    """Test error handling for invalid search_window_size values in VectorRangeQuery."""
    # Test with invalid type
    with pytest.raises(TypeError, match="search_window_size must be an integer"):
        VectorRangeQuery(
            [0.1, 0.2, 0.3, 0.4],
            "vector_field",
            distance_threshold=0.3,
            search_window_size="40",
        )

    # Test with invalid value
    with pytest.raises(ValueError, match="search_window_size must be positive"):
        VectorRangeQuery(
            [0.1, 0.2, 0.3, 0.4],
            "vector_field",
            distance_threshold=0.3,
            search_window_size=0,
        )


def test_vector_range_query_use_search_history():
    """Test that VectorRangeQuery correctly handles use_search_history parameter (SVS-VAMANA)."""
    # Test with valid values
    for value in ["OFF", "ON", "AUTO"]:
        range_query = VectorRangeQuery(
            [0.1, 0.2, 0.3, 0.4],
            "vector_field",
            distance_threshold=0.3,
            use_search_history=value,
        )

        # Check properties
        assert range_query.use_search_history == value

        # Check query string
        query_string = str(range_query)
        assert f"$USE_SEARCH_HISTORY: {value}" in query_string


def test_vector_range_query_invalid_use_search_history():
    """Test error handling for invalid use_search_history values in VectorRangeQuery."""
    # Test with invalid value
    with pytest.raises(
        ValueError, match="use_search_history must be one of OFF, ON, AUTO"
    ):
        VectorRangeQuery(
            [0.1, 0.2, 0.3, 0.4],
            "vector_field",
            distance_threshold=0.3,
            use_search_history="INVALID",
        )


def test_vector_range_query_search_buffer_capacity():
    """Test that VectorRangeQuery correctly handles search_buffer_capacity parameter (SVS-VAMANA)."""
    # Create a range query with search_buffer_capacity
    range_query = VectorRangeQuery(
        [0.1, 0.2, 0.3, 0.4],
        "vector_field",
        distance_threshold=0.3,
        search_buffer_capacity=50,
    )

    # Check properties
    assert range_query.search_buffer_capacity == 50

    # Check query string
    query_string = str(range_query)
    assert "$SEARCH_BUFFER_CAPACITY: 50" in query_string


def test_vector_range_query_all_svs_params():
    """Test VectorRangeQuery with all SVS-VAMANA runtime parameters."""
    range_query = VectorRangeQuery(
        [0.1, 0.2, 0.3, 0.4],
        "vector_field",
        distance_threshold=0.3,
        epsilon=0.05,
        search_window_size=40,
        use_search_history="ON",
        search_buffer_capacity=50,
    )

    # Check all properties
    assert range_query.epsilon == 0.05
    assert range_query.search_window_size == 40
    assert range_query.use_search_history == "ON"
    assert range_query.search_buffer_capacity == 50

    # Check query string contains all parameters
    query_string = str(range_query)
    assert "$EPSILON: 0.05" in query_string
    assert "$SEARCH_WINDOW_SIZE: 40" in query_string
    assert "$USE_SEARCH_HISTORY: ON" in query_string
    assert "$SEARCH_BUFFER_CAPACITY: 50" in query_string


def test_vector_query_ef_runtime():
    """Test that VectorQuery correctly handles EF_RUNTIME parameter."""
    # Create a vector query with ef_runtime
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", ef_runtime=100)

    # Check properties
    assert vector_query.ef_runtime == 100

    # Check query string
    query_string = str(vector_query)
    assert f"{VectorQuery.EF_RUNTIME} ${VectorQuery.EF_RUNTIME_PARAM}" in query_string

    # Check params dictionary
    assert vector_query.params.get(VectorQuery.EF_RUNTIME_PARAM) == 100

    # Test with different value
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", ef_runtime=50)

    # Check properties
    assert vector_query.ef_runtime == 50

    # Check query string
    query_string = str(vector_query)
    assert "EF_RUNTIME $EF" in query_string


def test_vector_query_set_ef_runtime():
    """Test that VectorQuery setter methods for EF_RUNTIME work properly."""
    # Create a vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Initially no ef_runtime
    assert vector_query.ef_runtime is None
    assert f"{VectorQuery.EF_RUNTIME} ${VectorQuery.EF_RUNTIME_PARAM}" not in str(
        vector_query
    )

    # Set ef_runtime
    vector_query.set_ef_runtime(200)

    # Check properties
    assert vector_query.ef_runtime == 200

    # Check query string
    query_string = str(vector_query)
    assert f"{VectorQuery.EF_RUNTIME} ${VectorQuery.EF_RUNTIME_PARAM}" in query_string

    # Check params dictionary
    assert vector_query.params.get(VectorQuery.EF_RUNTIME_PARAM) == 200


def test_vector_query_invalid_ef_runtime():
    """Test error handling for invalid EF_RUNTIME values."""
    # Test with invalid ef_runtime type
    with pytest.raises(TypeError, match="ef_runtime must be an integer"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", ef_runtime="hey")  # type: ignore

    # Test with invalid ef_runtime value
    with pytest.raises(ValueError, match="ef_runtime must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", ef_runtime=0)

    with pytest.raises(ValueError, match="ef_runtime must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", ef_runtime=-10)

    # Create a valid vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid ef_runtime type
    with pytest.raises(TypeError, match="ef_runtime must be an integer"):
        vector_query.set_ef_runtime("hey")  # type: ignore

    # Test with invalid ef_runtime value
    with pytest.raises(ValueError, match="ef_runtime must be positive"):
        vector_query.set_ef_runtime(0)

    with pytest.raises(ValueError, match="ef_runtime must be positive"):
        vector_query.set_ef_runtime(-10)


def test_vector_query_update_ef_runtime():
    """Unit test: Verify that updating EF_RUNTIME on a VectorQuery updates both the query string and params."""
    vq = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")
    vq.set_ef_runtime(100)
    qs1 = str(vq)
    assert f"{VectorQuery.EF_RUNTIME} ${VectorQuery.EF_RUNTIME_PARAM}" in qs1
    params1 = vq.params
    assert params1.get(VectorQuery.EF_RUNTIME_PARAM) == 100

    # Now update the EF_RUNTIME value
    vq.set_ef_runtime(200)
    qs2 = str(vq)
    assert f"{VectorQuery.EF_RUNTIME} ${VectorQuery.EF_RUNTIME_PARAM}" in qs2
    params2 = vq.params
    assert params2.get(VectorQuery.EF_RUNTIME_PARAM) == 200


def test_vector_query_search_window_size():
    """Test that VectorQuery correctly handles search_window_size parameter (SVS-VAMANA)."""
    # Create a vector query with search_window_size
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", search_window_size=40
    )

    # Check properties
    assert vector_query.search_window_size == 40

    # Check query string
    query_string = str(vector_query)
    assert (
        f"{VectorQuery.SEARCH_WINDOW_SIZE} ${VectorQuery.SEARCH_WINDOW_SIZE_PARAM}"
        in query_string
    )

    # Check params dictionary
    assert vector_query.params.get(VectorQuery.SEARCH_WINDOW_SIZE_PARAM) == 40


def test_vector_query_invalid_search_window_size():
    """Test error handling for invalid search_window_size values."""
    # Test with invalid type
    with pytest.raises(TypeError, match="search_window_size must be an integer"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_window_size="40")

    # Test with invalid value
    with pytest.raises(ValueError, match="search_window_size must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_window_size=0)

    with pytest.raises(ValueError, match="search_window_size must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_window_size=-10)

    # Create a valid vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid search_window_size via setter
    with pytest.raises(TypeError, match="search_window_size must be an integer"):
        vector_query.set_search_window_size("40")

    with pytest.raises(ValueError, match="search_window_size must be positive"):
        vector_query.set_search_window_size(0)


def test_vector_query_use_search_history():
    """Test that VectorQuery correctly handles use_search_history parameter (SVS-VAMANA)."""
    # Test with valid values
    for value in ["OFF", "ON", "AUTO"]:
        vector_query = VectorQuery(
            [0.1, 0.2, 0.3, 0.4], "vector_field", use_search_history=value
        )

        # Check properties
        assert vector_query.use_search_history == value

        # Check query string
        query_string = str(vector_query)
        assert (
            f"{VectorQuery.USE_SEARCH_HISTORY} ${VectorQuery.USE_SEARCH_HISTORY_PARAM}"
            in query_string
        )

        # Check params dictionary
        assert vector_query.params.get(VectorQuery.USE_SEARCH_HISTORY_PARAM) == value


def test_vector_query_invalid_use_search_history():
    """Test error handling for invalid use_search_history values."""
    # Test with invalid type
    with pytest.raises(TypeError, match="use_search_history must be a string"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", use_search_history=123)

    # Test with invalid value
    with pytest.raises(
        ValueError, match="use_search_history must be one of OFF, ON, AUTO"
    ):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", use_search_history="INVALID")

    # Create a valid vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid use_search_history via setter
    with pytest.raises(TypeError, match="use_search_history must be a string"):
        vector_query.set_use_search_history(123)

    with pytest.raises(
        ValueError, match="use_search_history must be one of OFF, ON, AUTO"
    ):
        vector_query.set_use_search_history("MAYBE")


def test_vector_query_search_buffer_capacity():
    """Test that VectorQuery correctly handles search_buffer_capacity parameter (SVS-VAMANA)."""
    # Create a vector query with search_buffer_capacity
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4], "vector_field", search_buffer_capacity=50
    )

    # Check properties
    assert vector_query.search_buffer_capacity == 50

    # Check query string
    query_string = str(vector_query)
    assert (
        f"{VectorQuery.SEARCH_BUFFER_CAPACITY} ${VectorQuery.SEARCH_BUFFER_CAPACITY_PARAM}"
        in query_string
    )

    # Check params dictionary
    assert vector_query.params.get(VectorQuery.SEARCH_BUFFER_CAPACITY_PARAM) == 50


def test_vector_query_invalid_search_buffer_capacity():
    """Test error handling for invalid search_buffer_capacity values."""
    # Test with invalid type
    with pytest.raises(TypeError, match="search_buffer_capacity must be an integer"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_buffer_capacity="50")

    # Test with invalid value
    with pytest.raises(ValueError, match="search_buffer_capacity must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_buffer_capacity=0)

    with pytest.raises(ValueError, match="search_buffer_capacity must be positive"):
        VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field", search_buffer_capacity=-10)

    # Create a valid vector query
    vector_query = VectorQuery([0.1, 0.2, 0.3, 0.4], "vector_field")

    # Test with invalid search_buffer_capacity via setter
    with pytest.raises(TypeError, match="search_buffer_capacity must be an integer"):
        vector_query.set_search_buffer_capacity("50")

    with pytest.raises(ValueError, match="search_buffer_capacity must be positive"):
        vector_query.set_search_buffer_capacity(0)


def test_vector_query_all_runtime_params():
    """Test VectorQuery with all runtime parameters combined (HNSW + SVS-VAMANA)."""
    vector_query = VectorQuery(
        [0.1, 0.2, 0.3, 0.4],
        "vector_field",
        ef_runtime=100,
        search_window_size=40,
        use_search_history="ON",
        search_buffer_capacity=50,
    )

    # Check all properties
    assert vector_query.ef_runtime == 100
    assert vector_query.search_window_size == 40
    assert vector_query.use_search_history == "ON"
    assert vector_query.search_buffer_capacity == 50

    # Check query string contains all parameters
    query_string = str(vector_query)
    assert "EF_RUNTIME $EF" in query_string
    assert "SEARCH_WINDOW_SIZE $SEARCH_WINDOW_SIZE" in query_string
    assert "USE_SEARCH_HISTORY $USE_SEARCH_HISTORY" in query_string
    assert "SEARCH_BUFFER_CAPACITY $SEARCH_BUFFER_CAPACITY" in query_string

    # Check params dictionary contains all parameters
    params = vector_query.params
    assert params["EF"] == 100
    assert params["SEARCH_WINDOW_SIZE"] == 40
    assert params["USE_SEARCH_HISTORY"] == "ON"
    assert params["SEARCH_BUFFER_CAPACITY"] == 50


# ---------------------------------------------------------------------------
# process_results: tolerate matched docs with a missing field payload
#
# Redis 8.8+ defaults the RediSearch worker pool to a nonzero background
# executor. A doc that expires (TTL/HPEXPIRE) mid-FT.SEARCH is returned as a
# matched id with a nil field array; redis-py collapses that to a Document whose
# __dict__ is only {"id": ..., "payload": None}. RedisVL must skip such docs
# rather than raise (KeyError in the vector-normalize branch) or leak a partial
# record -- WITHOUT over-skipping legitimate id-only / INDEXMISSING results.
# ---------------------------------------------------------------------------


def _hash_schema():
    return IndexSchema.from_dict(
        {
            "index": {"name": "test_hash", "prefix": "test", "storage_type": "hash"},
            "fields": [
                {
                    "name": "user_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 4,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
                {"name": "brand", "type": "tag"},
            ],
        }
    )


def _json_schema():
    return IndexSchema.from_dict(
        {
            "index": {"name": "test_json", "prefix": "test", "storage_type": "json"},
            "fields": [
                {
                    "name": "user_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 4,
                        "distance_metric": "cosine",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
                {"name": "brand", "type": "tag"},
            ],
        }
    )


def test_vector_query_skips_nil_field_doc():
    """A vector match missing its always-present vector_distance is dropped."""
    nil_result = Result([1, "doc:1", None], True)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    assert process_results(nil_result, query, _hash_schema()) == []


def test_vector_query_normalize_skips_nil_field_doc():
    """No KeyError in the normalize branch when the distance field is absent."""
    nil_result = Result([1, "doc:1", None], True)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
    )
    # Previously raised KeyError on doc_dict[query.DISTANCE_ID]; now skipped.
    assert process_results(nil_result, query, _hash_schema()) == []


def test_vector_query_normalize_keeps_healthy_doc():
    """A healthy doc carrying vector_distance is kept and normalized."""
    healthy = Result([1, "doc:1", ["vector_distance", "0.5", "brand", "Nike"]], True)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
    )
    results = process_results(healthy, query, _hash_schema())
    assert len(results) == 1
    assert results[0]["id"] == "doc:1"
    # cosine normalization: (2 - 0.5) / 2 = 0.75
    assert results[0]["vector_distance"] == "0.75"


def test_vector_range_query_skips_nil_field_doc():
    nil_result = Result([1, "doc:1", None], True)
    query = VectorRangeQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        distance_threshold=0.8,
    )
    assert process_results(nil_result, query, _hash_schema()) == []


def test_filter_query_json_unpack_skips_nil_field_doc():
    """JSON full-object unpack: a match with no 'json' key is dropped."""
    nil_result = Result([1, "doc:1", None], True)
    query = FilterQuery(Tag("brand") == "Nike")  # no return_fields -> unpack_json
    assert process_results(nil_result, query, _json_schema()) == []


def test_filter_query_json_unpack_keeps_healthy_doc():
    healthy = Result([1, "doc:1", ["json", '{"brand": "Nike"}']], True)
    query = FilterQuery(Tag("brand") == "Nike")
    results = process_results(healthy, query, _json_schema())
    assert len(results) == 1
    assert results[0] == {"id": "doc:1", "brand": "Nike"}


def test_filter_query_json_unpack_id_is_key_not_document_field():
    doc = Result([1, "doc:1", ["json", '{"id": "1", "brand": "Nike"}']], True)
    results = process_results(doc, FilterQuery(Tag("brand") == "Nike"), _json_schema())
    assert results == [{"id": "doc:1", "brand": "Nike"}]


def test_filter_query_return_fields_id_only_not_skipped():
    """Over-skip guard: a legitimate return_fields=['id'] doc must be KEPT.

    A race-victim doc and a legitimate id-only projection are byte-for-byte
    identical ({'id':..., 'payload':None}); a naive key-set skip predicate would
    drop this legitimate result. It must survive.
    """
    idonly = Result([1, "doc:1", ["id", "doc:1"]], True)
    query = FilterQuery(Tag("brand") == "Nike", return_fields=["id"])
    results = process_results(idonly, query, _hash_schema())
    assert len(results) == 1
    assert results[0]["id"] == "doc:1"


def test_filter_query_hash_id_only_not_skipped():
    """A plain hash FilterQuery id-only doc (e.g. INDEXMISSING) is passed through."""
    idonly = Result([1, "doc:1", None], True)
    query = FilterQuery(Tag("brand") == "Nike", return_fields=["brand"])
    results = process_results(idonly, query, _hash_schema())
    # Not a vector query and not JSON unpack -> we cannot distinguish this from a
    # legitimate sparse doc, so it is kept as an id-only dict rather than dropped.
    assert results == [{"id": "doc:1"}]


def test_no_content_query_not_skipped():
    """Over-skip guard: a NOCONTENT query legitimately returns ids only.

    The server "returns the document ids and not the content" for every healthy
    match, so a missing field payload carries no information and must not be read
    as the expiry race. redis-py's ``no_content()`` leaves ``_return_fields``
    untouched, so both detection branches would otherwise fire on every document.
    """
    nocontent = Result([2, "doc:1", "doc:2"], False)

    vector_query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    ).no_content()
    results = process_results(nocontent, vector_query, _hash_schema())
    assert [doc["id"] for doc in results] == ["doc:1", "doc:2"]
    assert results.dropped_count == 0

    # JSON full-object unpack: no "json" key is expected under NOCONTENT either.
    json_query = FilterQuery(Tag("brand") == "Nike").no_content()
    results = process_results(nocontent, json_query, _json_schema())
    assert [doc["id"] for doc in results] == ["doc:1", "doc:2"]
    assert results.dropped_count == 0


def test_no_content_query_with_normalize_does_not_raise():
    """NOCONTENT leaves no distance to normalize; the branch must skip it."""
    nocontent = Result([1, "doc:1"], False)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
    ).no_content()
    # Previously raised KeyError on doc_dict[query.DISTANCE_ID].
    assert process_results(nocontent, query, _hash_schema()) == [{"id": "doc:1"}]


def test_mixed_healthy_and_nil_doc():
    """In a mixed result, the healthy doc survives and the nil doc is dropped."""
    mixed = Result(
        [2, "doc:1", ["vector_distance", "0.25", "brand", "Nike"], "doc:2", None],
        True,
    )
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    results = process_results(mixed, query, _hash_schema())
    assert len(results) == 1
    assert results[0]["id"] == "doc:1"
    assert results[0]["brand"] == "Nike"


def test_count_query_unaffected_by_nil_doc():
    """CountQuery still returns the server's total, skipping never touches it."""
    count_query = CountQuery(Tag("brand") == "Nike")
    assert process_results(Result([5, "doc:1", None], True), count_query, "json") == 5


def test_skip_emits_warning(caplog):
    nil_result = Result([1, "doc:1", None], True)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    with caplog.at_level(logging.WARNING):
        process_results(nil_result, query, _hash_schema())
    assert any("missing field data" in r.message for r in caplog.records)


def test_hand_built_document_shapes():
    """Independence from the raw-list encoding: build Documents directly."""
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    result = Result([0], "")
    result.docs = [
        Document(id="doc:1", payload=None, vector_distance="0.25", brand="Nike"),
        Document(id="doc:2", payload=None),  # collapsed nil-field shape
    ]
    processed = process_results(result, query, _hash_schema())
    assert len(processed) == 1
    assert processed[0]["id"] == "doc:1"


class _FakeAggResult:
    """Minimal AggregateResult stand-in: process_aggregate_results reads .rows."""

    def __init__(self, rows):
        self.rows = rows


def test_process_aggregate_skips_empty_row():
    agg = _FakeAggResult(
        [["route_name", "tech", "distance", "0.1"], []]  # one healthy, one empty
    )
    processed = process_aggregate_results(agg, None, None)
    assert len(processed) == 1
    assert processed[0]["route_name"] == "tech"


def test_process_aggregate_strips_score():
    agg = _FakeAggResult([["route_name", "tech", "distance", "0.1", "__score", "9"]])
    processed = process_aggregate_results(agg, None, None)
    assert "__score" not in processed[0]
    assert processed[0]["route_name"] == "tech"


def test_process_aggregate_keeps_score_only_row():
    """A row that carried only __score is a real result and must be kept as {}.

    Emptiness is judged before __score is stripped, so a scoring-only
    aggregation row is not mistaken for a race-dropped empty row.
    """
    agg = _FakeAggResult([["__score", "9"], []])  # score-only + truly-empty
    processed = process_aggregate_results(agg, None, None)
    assert processed == [{}]  # score-only kept (as {}); truly-empty dropped
    assert processed.dropped_count == 1
    assert processed.complete is False


def test_convert_and_drop_empty_rows_hybrid():
    rows = [{"content": "a"}, {}, [b"k", b"v"]]
    kept = _convert_and_drop_empty_rows(rows, "hybrid")
    # empty dict dropped; non-empty dict and decoded list-row kept
    assert {"content": "a"} in kept
    assert ["k", "v"] in kept
    assert {} not in kept
    assert len(kept) == 2


def test_convert_and_drop_empty_rows_sql_warns(caplog):
    with caplog.at_level(logging.WARNING):
        kept = _convert_and_drop_empty_rows([{"col": "1"}, {}], "SQL")
    assert kept == [{"col": "1"}]
    assert any("Dropped" in r.message and "SQL" in r.message for r in caplog.records)


def test_search_results_signal_on_skip():
    """The returned result reports dropped_count / complete when docs are skipped."""
    mixed = Result(
        [2, "doc:1", ["vector_distance", "0.25", "brand", "Nike"], "doc:2", None],
        True,
    )
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    results = process_results(mixed, query, _hash_schema())
    # behaves like a list...
    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0]["id"] == "doc:1"
    # ...and carries completeness metadata
    assert results.dropped_count == 1
    assert results.complete is False


def test_search_results_signal_healthy_is_complete():
    healthy = Result([1, "doc:1", ["vector_distance", "0.25", "brand", "Nike"]], True)
    query = VectorQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )
    results = process_results(healthy, query, _hash_schema())
    assert results.dropped_count == 0
    assert results.complete is True


def test_search_results_signal_on_aggregate_and_rows():
    agg = process_aggregate_results(
        _FakeAggResult([["route_name", "tech", "distance", "0.1"], []]), None, None
    )
    assert agg.dropped_count == 1 and agg.complete is False

    rows = _convert_and_drop_empty_rows([{"a": 1}, {}], "hybrid")
    assert rows.dropped_count == 1 and rows.complete is False


def _vector_schema(distance_metric: str) -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {"name": f"idx_{distance_metric.lower()}", "prefix": "doc"},
            "fields": [
                {
                    "name": "user_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3,
                        "distance_metric": distance_metric,
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                }
            ],
        }
    )


def test_denorm_l2_distance():
    import sys

    from redisvl.utils.utils import denorm_l2_distance, norm_l2_distance

    assert denorm_l2_distance(1.0) == pytest.approx(0.0)
    assert denorm_l2_distance(0.8) == pytest.approx(0.25)
    assert denorm_l2_distance(0.5) == pytest.approx(1.0)
    assert denorm_l2_distance(0.0) == sys.float_info.max
    for score in (0.1, 0.3, 0.8, 0.9, 1.0):
        assert norm_l2_distance(denorm_l2_distance(score)) == pytest.approx(score)


def test_prepare_query_params_metric_aware_without_mutating_query():
    import sys

    from redisvl.index.index import _prepare_query_params

    l2_schema = _vector_schema("L2")
    cosine_schema = _vector_schema("COSINE")
    ip_schema = _vector_schema("IP")

    query = VectorRangeQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        distance_threshold=0.8,
        normalize_vector_distance=True,
    )
    original_threshold = query.distance_threshold
    original_params_threshold = query.params[query.DISTANCE_THRESHOLD_PARAM]
    assert original_threshold == pytest.approx(0.4)
    assert original_params_threshold == pytest.approx(0.4)

    # L2 schema gets L2-denormalized threshold (1 / 0.8 - 1 = 0.25)
    l2_params = _prepare_query_params(query, l2_schema)
    assert l2_params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)

    # Reusing the same query on COSINE still gets cosine threshold (2 - 2 * 0.8 = 0.4)
    cosine_params = _prepare_query_params(query, cosine_schema)
    assert cosine_params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.4)

    # IP has no denorm function; preserves cosine fallback without raising
    ip_params = _prepare_query_params(query, ip_schema)
    assert ip_params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.4)

    # Query object itself was never mutated
    assert query.distance_threshold == original_threshold
    assert query.params[query.DISTANCE_THRESHOLD_PARAM] == original_params_threshold

    # Zero threshold maps to sys.float_info.max on L2 and 2.0 on COSINE
    query.set_distance_threshold(0.0)
    assert (
        _prepare_query_params(query, l2_schema)[query.DISTANCE_THRESHOLD_PARAM]
        == sys.float_info.max
    )
    assert _prepare_query_params(query, cosine_schema)[
        query.DISTANCE_THRESHOLD_PARAM
    ] == pytest.approx(2.0)


def test_prepare_query_params_unnormalized_untouched():
    from redisvl.index.index import _prepare_query_params

    query = VectorRangeQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        distance_threshold=0.8,
        normalize_vector_distance=False,
    )
    assert _prepare_query_params(query, _vector_schema("L2"))[
        query.DISTANCE_THRESHOLD_PARAM
    ] == pytest.approx(0.8)


def test_search_index_query_and_batch_query_denormalize_l2_threshold():
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from redisvl.index import AsyncSearchIndex, SearchIndex

    l2_schema = _vector_schema("L2")
    query = VectorRangeQuery(
        vector=sample_vector,
        vector_field_name="user_embedding",
        distance_threshold=0.8,
        normalize_vector_distance=True,
    )
    empty_result = Result([0], True)

    sync_idx = SearchIndex(l2_schema)
    sync_idx.search = MagicMock(return_value=empty_result)
    sync_idx.batch_search = MagicMock(return_value=[empty_result])

    sync_idx.query(query)
    assert sync_idx.search.call_args.kwargs["query_params"][
        query.DISTANCE_THRESHOLD_PARAM
    ] == pytest.approx(0.25)

    sync_idx.batch_query([query])
    batch_arg = sync_idx.batch_search.call_args.args[0]
    assert batch_arg[0][1][query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)

    async_idx = AsyncSearchIndex(l2_schema)
    async_idx.search = AsyncMock(return_value=empty_result)
    async_idx.batch_search = AsyncMock(return_value=[empty_result])

    asyncio.run(async_idx.query(query))
    assert async_idx.search.call_args.kwargs["query_params"][
        query.DISTANCE_THRESHOLD_PARAM
    ] == pytest.approx(0.25)

    asyncio.run(async_idx.batch_query([query]))
    async_batch_arg = async_idx.batch_search.call_args.args[0]
    assert async_batch_arg[0][1][query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.25)

    # Confirm query object remains unmutated after sync and async executions
    assert query.distance_threshold == pytest.approx(0.4)
    assert query.params[query.DISTANCE_THRESHOLD_PARAM] == pytest.approx(0.4)
    
