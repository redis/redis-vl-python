import uuid
from datetime import timedelta

import pytest
from redis.commands.search.result import Result

from redisvl.exceptions import QueryValidationError, SchemaValidationError
from redisvl.index import SearchIndex
from redisvl.query import (
    CountQuery,
    FilterQuery,
    TextQuery,
    VectorQuery,
    VectorRangeQuery,
)
from redisvl.query.filter import (
    FilterExpression,
    Geo,
    GeoRadius,
    Num,
    Tag,
    Text,
    Timestamp,
)
from redisvl.redis.utils import array_to_buffer
from tests.conftest import skip_if_redis_version_below


def _decode_redis_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _result_or_hash_field(index: SearchIndex, result: dict, field: str):
    if field in result:
        return _decode_redis_value(result[field])
    assert index.client is not None
    return _decode_redis_value(index.client.hget(result["id"], field))


@pytest.fixture
def vector_query():
    return VectorQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_score=True,
        return_fields=[
            "user",
            "credit_score",
            "age",
            "job",
            "location",
            "last_updated",
        ],
    )


@pytest.fixture
def sorted_vector_query():
    return VectorQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=[
            "user",
            "credit_score",
            "age",
            "job",
            "location",
            "last_updated",
        ],
        sort_by="age",
    )


@pytest.fixture
def normalized_vector_query():
    return VectorQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
        return_score=True,
        return_fields=[
            "user",
            "credit_score",
            "age",
            "job",
            "location",
            "last_updated",
        ],
    )


@pytest.fixture
def filter_query():
    return FilterQuery(
        return_fields=[
            "user",
            "credit_score",
            "age",
            "job",
            "location",
            "last_updated",
        ],
        filter_expression=Tag("credit_score") == "high",
    )


@pytest.fixture
def sorted_filter_query():
    return FilterQuery(
        return_fields=[
            "user",
            "credit_score",
            "age",
            "job",
            "location",
            "last_updated",
        ],
        filter_expression=Tag("credit_score") == "high",
        sort_by="age",
    )


@pytest.fixture
def normalized_range_query():
    return VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
        return_score=True,
        return_fields=["user", "credit_score", "age", "job", "location"],
        distance_threshold=0.2,
    )


@pytest.fixture
def range_query():
    return VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        distance_threshold=0.2,
    )


@pytest.fixture
def sorted_range_query():
    return VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        distance_threshold=0.2,
        sort_by="age",
    )


@pytest.fixture
def index(sample_data, redis_url, worker_id):
    unique_id = str(uuid.uuid4())[:8]  # Use first 8 chars of UUID for brevity

    # construct a search index from the schema
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": f"user_index_{worker_id}_{unique_id}",
                "prefix": f"v1_{worker_id}_{unique_id}",
                "storage_type": "hash",
            },
            "fields": [
                {"name": "description", "type": "text"},
                {"name": "credit_score", "type": "tag"},
                {"name": "job", "type": "text"},
                {"name": "age", "type": "numeric"},
                {"name": "last_updated", "type": "numeric"},
                {"name": "location", "type": "geo"},
                {
                    "name": "user_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3,
                        "distance_metric": "cosine",
                        "algorithm": "hnsw",
                        "datatype": "float32",
                    },
                },
            ],
        },
        redis_url=redis_url,
        validate_on_load=True,
    )

    # create the index (no data yet)
    index.create(overwrite=True)

    # Prepare and load the data
    def hash_preprocess(item: dict) -> dict:
        return {
            **item,
            "user_embedding": array_to_buffer(item["user_embedding"], "float32"),
        }

    index.load(sample_data, preprocess=hash_preprocess)

    # run the test
    yield index

    # clean up
    index.delete(drop=True)


@pytest.fixture
def L2_index(sample_data, redis_url, worker_id):
    unique_id = str(uuid.uuid4())[:8]  # Use first 8 chars of UUID for brevity

    # construct a search index from the schema
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": f"L2_index_{worker_id}_{unique_id}",
                "prefix": f"L2_index_{worker_id}_{unique_id}",
                "storage_type": "hash",
            },
            "fields": [
                {"name": "credit_score", "type": "tag"},
                {"name": "job", "type": "text"},
                {"name": "age", "type": "numeric"},
                {"name": "last_updated", "type": "numeric"},
                {"name": "location", "type": "geo"},
                {
                    "name": "user_embedding",
                    "type": "vector",
                    "attrs": {
                        "dims": 3,
                        "distance_metric": "L2",
                        "algorithm": "flat",
                        "datatype": "float32",
                    },
                },
            ],
        },
        redis_url=redis_url,
    )

    # create the index (no data yet)
    index.create(overwrite=True)

    # Prepare and load the data
    def hash_preprocess(item: dict) -> dict:
        return {
            **item,
            "user_embedding": array_to_buffer(item["user_embedding"], "float32"),
        }

    index.load(sample_data, preprocess=hash_preprocess)

    # run the test
    yield index

    # clean up
    index.delete(drop=True)


def test_search_and_query(index):
    # *=>[KNN 7 @user_embedding $vector AS vector_distance]
    v = VectorQuery(
        [0.1, 0.1, 0.5],
        "user_embedding",
        return_fields=["user", "credit_score", "age", "job", "location"],
        num_results=7,
    )
    results = index.search(v.query, query_params=v.params)
    assert isinstance(results, Result)
    assert len(results.docs) == 7
    for doc in results.docs:
        # ensure all return fields present
        assert doc.user in [
            "john",
            "derrick",
            "nancy",
            "tyler",
            "tim",
            "taimur",
            "joe",
            "mary",
        ]
        assert int(doc.age) in [18, 14, 94, 100, 12, 15, 35]
        assert doc.job in ["engineer", "doctor", "dermatologist", "CEO", "dentist"]
        assert doc.credit_score in ["high", "low", "medium"]

    processed_results = index.query(v)
    assert len(processed_results) == 7
    assert isinstance(processed_results[0], dict)
    # Compare by id: john and mary share the query vector, so they tie at
    # distance 0 and Redis may return them in either order on each call.
    raw_docs = {
        doc.id: {k: val for k, val in doc.__dict__.items() if k != "payload"}
        for doc in results.docs
    }
    assert {result["id"]: result for result in processed_results} == raw_docs
    distances = [float(result["vector_distance"]) for result in processed_results]
    assert distances == sorted(distances)


def test_range_query(index):
    r = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job"],
        distance_threshold=0.2,
        num_results=7,
    )
    results = index.query(r)
    for result in results:
        assert float(result["vector_distance"]) <= 0.2
    assert len(results) == 4
    assert r.distance_threshold == 0.2

    r.set_distance_threshold(0.1)
    assert r.distance_threshold == 0.1
    results = index.query(r)
    for result in results:
        assert float(result["vector_distance"]) <= 0.1
    assert len(results) == 2


def test_count_query(index, sample_data):
    c = CountQuery(FilterExpression("*"))
    results = index.query(c)
    assert results == len(sample_data)

    c = CountQuery(Tag("credit_score") == "high")
    results = index.query(c)
    assert results == 4


def test_empty_tag_list_matches_nothing_when_combined(index, sample_data):
    """An empty list must narrow a query, however it is combined or queried."""
    empty = Tag("credit_score") == []
    high = Tag("credit_score") == "high"
    adult = Num("age") >= 18
    fields = ["user", "credit_score", "age"]

    def users(expression):
        return {
            doc["user"]
            for doc in index.query(
                FilterQuery(filter_expression=expression, return_fields=fields)
            )
        }

    assert users(empty) == set()
    # The failing case: an empty list beside a real clause used to be dropped.
    assert users(high & empty) == set()
    assert users(adult & empty) == set()
    assert users((high & adult) & empty) == set()
    # OR keeps the other side, as the union with the empty set does.
    assert users(high | empty) == users(high) != set()
    assert users(empty | high) == users(high)
    # Not in the empty set is every document.
    assert users((Tag("credit_score") != []) & high) == users(high)
    # `None` stays "no constraint".
    assert users(high & (Tag("credit_score") == None)) == users(high)

    assert index.query(CountQuery(empty)) == 0
    assert index.query(CountQuery(high | empty)) == index.query(CountQuery(high))

    for expression in (empty, high & empty):
        vector_query = VectorQuery(
            vector=[0.1, 0.1, 0.5],
            vector_field_name="user_embedding",
            return_fields=fields,
            filter_expression=expression,
        )
        assert index.query(vector_query) == []
        range_query = VectorRangeQuery(
            vector=[0.1, 0.1, 0.5],
            vector_field_name="user_embedding",
            return_fields=fields,
            distance_threshold=10,
            filter_expression=expression,
        )
        assert index.query(range_query) == []


@pytest.fixture(params=["hash", "json"])
def tenant_groups_index(request, redis_url, worker_id):
    unique_id = str(uuid.uuid4())[:8]
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": f"tenant_groups_{worker_id}_{unique_id}",
                "prefix": f"tg_{worker_id}_{unique_id}",
                "storage_type": request.param,
            },
            "fields": [
                {"name": "tenant", "type": "tag"},
                {"name": "groups", "type": "tag"},
            ],
        },
        redis_url=redis_url,
    )
    index.create(overwrite=True)
    index.load(
        [
            {"id": "1", "tenant": "acme", "groups": "admins"},
            {"id": "2", "tenant": "other", "groups": "admins"},
        ],
        id_field="id",
    )
    yield index
    index.delete(drop=True)


@pytest.mark.parametrize("dialect", [1, 2])
def test_empty_tag_list_combined_across_dialects(tenant_groups_index, dialect):
    """An empty list narrows an AND and drops out of an OR, at both dialects.

    At DIALECT 1 a `|` straight after a tag clause is a syntax error, so the
    empty side has to be dropped from an OR rather than rendered.
    """
    acme = Tag("tenant") == "acme"
    empty = Tag("groups") == []

    def tenants(expression):
        query = FilterQuery(
            filter_expression=expression, return_fields=["tenant"], dialect=dialect
        )
        return sorted(doc["tenant"] for doc in tenant_groups_index.query(query))

    assert tenants(acme | empty) == ["acme"]
    assert tenants(empty | acme) == ["acme"]
    assert tenants(acme | (empty & (Tag("groups") == []))) == ["acme"]
    assert tenants(acme & empty) == []
    assert tenants(empty & acme) == []


def search(
    query,
    index,
    _filter,
    expected_count,
    credit_check=None,
    age_range=None,
    location=None,
    distance_threshold=0.2,
    sort=False,
):
    """Utility function to test filters."""

    # set the new filter
    query.set_filter(_filter)
    print(str(query))

    results = index.search(query.query, query_params=query.params)

    # check for tag filter correctness
    if credit_check:
        for doc in results.docs:
            assert doc.credit_score == credit_check

    # check for numeric filter correctness
    if age_range:
        for doc in results.docs:
            if len(age_range) == 3:
                assert int(doc.age) != age_range[2]
            elif age_range[1] < age_range[0]:
                assert (int(doc.age) <= age_range[0]) or (int(doc.age) >= age_range[1])
            else:
                assert age_range[0] <= int(doc.age) <= age_range[1]

    # check for geographic filter correctness
    if location:
        for doc in results.docs:
            assert doc.location == location

    # if range query, test results by distance threshold
    if isinstance(query, VectorRangeQuery):
        for doc in results.docs:
            print(doc.vector_distance)
            assert float(doc.vector_distance) <= distance_threshold

    # otherwise check by expected count.
    else:
        assert len(results.docs) == expected_count

    # check results are in sorted order
    if sort:
        if isinstance(query, VectorRangeQuery):
            assert [int(doc.age) for doc in results.docs] == [12, 14, 18, 100]
        else:
            assert [int(doc.age) for doc in results.docs] == [
                12,
                14,
                15,
                18,
                35,
                94,
                100,
            ]


@pytest.fixture(
    params=["vector_query", "filter_query", "range_query"],
    ids=["VectorQuery", "FilterQuery", "VectorRangeQuery"],
)
def query(request):
    return request.getfixturevalue(request.param)


def test_filters(index, query, sample_datetimes):
    # Simple Tag Filter
    t = Tag("credit_score") == "high"
    search(query, index, t, 4, credit_check="high")

    # Multiple Tags
    t = Tag("credit_score") == ["high", "low"]
    search(query, index, t, 6)

    # Empty tag filter: an empty set of tags selects no document
    t = Tag("credit_score") == []
    search(query, index, t, 0)

    # `None` is the way to ask for no constraint
    t = Tag("credit_score") == None
    search(query, index, t, 7)

    # Simple Numeric Filter
    n1 = Num("age") >= 18
    search(query, index, n1, 4, age_range=(18, 100))

    # intersection of rules
    n2 = (Num("age") >= 18) & (Num("age") < 100)
    search(query, index, n2, 3, age_range=(18, 99))

    # union
    n3 = (Num("age") < 18) | (Num("age") > 94)
    search(query, index, n3, 4, age_range=(95, 17))

    n4 = Num("age") != 18
    search(query, index, n4, 6, age_range=(0, 0, 18))

    # Geographic filters. A fractional radius on purpose: truncating it would
    # render `0`, which the server rejects outright, so this is what catches a
    # radius that stops being sent as given. The matching documents sit on the
    # centre, so a whole-kilometre radius would give the same counts.
    g = Geo("location") == GeoRadius(-122.4194, 37.7749, 0.5, unit="km")
    search(query, index, g, 3, location="-122.4194,37.7749")

    g = Geo("location") != GeoRadius(-122.4194, 37.7749, 0.5, unit="km")
    search(query, index, g, 4, location="-110.0839,37.3861")

    # Text filters
    t = Text("job") == "engineer"
    search(query, index, t, 2)

    t = Text("job") != "engineer"
    search(query, index, t, 5)

    t = Text("job") % "enginee*"
    search(query, index, t, 2)

    t = Text("job") % "engine*|doctor"
    search(query, index, t, 4)

    t = Text("job") % "%%engine%%"
    search(query, index, t, 2)

    # A quote-bearing value on `!=`, against a live index. This is the one claim
    # no rendering assertion can make: escaping the quote instead of replacing it
    # would ask for a term RediSearch never stored, so the negated phrase would
    # match nothing and the exclusion would return all 7 rather than 6.
    t = Text("description") != 'high stress,"'
    search(query, index, t, 6)

    # Backslashes with a phrase after them. Left raw, one makes the parser pair
    # the first phrase's closing quote with the second's opening one, and the
    # re-paired query silently matches nothing. The one inside `engi\neer` is
    # dropped rather than splitting the term, or that phrase matches nothing.
    t = (Text("job") == "engi\\neer\\") | (Text("job") == "doctor\\")
    search(query, index, t, 4)

    # A kept escape pair at the end of a phrase is spaced off its closing quote,
    # which only Redis can confirm: unspaced, the next phrase is a syntax error.
    t = (Text("job") == "engineer\\\\") | (Text("job") == "doctor")
    search(query, index, t, 2)

    # `None` is no constraint; an empty string is refused (see the unit tests)
    t = Text("job") % None
    search(query, index, t, 7)

    # Timestamps
    ts = Timestamp("last_updated") > sample_datetimes["mid"]
    search(query, index, ts, 2)

    ts = Timestamp("last_updated") >= sample_datetimes["mid"]
    search(query, index, ts, 5)

    ts = Timestamp("last_updated") < sample_datetimes["high"]
    search(query, index, ts, 5)

    ts = Timestamp("last_updated") <= sample_datetimes["mid"]
    search(query, index, ts, 5)

    ts = Timestamp("last_updated") == sample_datetimes["mid"]
    search(query, index, ts, 3)

    ts = (Timestamp("last_updated") == sample_datetimes["low"]) | (
        Timestamp("last_updated") == sample_datetimes["high"]
    )
    search(query, index, ts, 4)

    # could drop between if we prefer union syntax
    ts = Timestamp("last_updated").between(
        sample_datetimes["low"] + timedelta(seconds=1),
        sample_datetimes["high"] - timedelta(seconds=1),
    )
    search(query, index, ts, 3)


@pytest.fixture
def phrase_index(client, worker_id):
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": f"phrase_index_{worker_id}",
                "prefix": f"phrase_{worker_id}",
                "storage_type": "hash",
            },
            "fields": [{"name": "body", "type": "text"}],
        },
        redis_client=client,
    )
    index.create(overwrite=True, drop=True)
    yield index
    index.delete(drop=True)


# The query parser differs between dialects, so each case runs under both.
@pytest.mark.parametrize("dialect", [1, 2])
@pytest.mark.parametrize(
    "stored, neighbour",
    [
        # An escaped separator, which the indexer joins into one term.
        ("foo\\-bar", "foo bar"),
        # A lone underscore, which DIALECT 1 drops from a phrase unless escaped.
        ("hello _ world", "hello world"),
        # Escaped letters, whose backslashes the indexer drops.
        ("Users\\bob", "Users bob"),
        # A control character, which the indexer drops.
        ("hello world\nnext", "hello world next"),
        # A bare `$`, where the indexer splits terms and the parser does not.
        ("price $100", "price100"),
        # Bare `@` and `:`, which DIALECT 1 reads as query syntax in a phrase.
        ("user@x.com noon 10:30", "user noon x.com 10:30"),
    ],
)
def test_text_phrase_matches_the_document_holding_it(
    phrase_index, stored, neighbour, dialect
):
    # The neighbour holds the terms a phrase gets if it misreads the one
    # character that differs, so a misread finds it instead of the original.
    phrase_index.load([{"body": stored}, {"body": neighbour}])

    def bodies(expression):
        query = FilterQuery(expression, return_fields=["body"], dialect=dialect)
        return [doc["body"] for doc in phrase_index.query(query)]

    assert bodies(Text("body") == stored) == [stored]
    assert bodies(Text("body") != stored) == [neighbour]


def test_manual_string_filters(index, query):
    # Simple Tag Filter
    t = "@credit_score:{high}"
    search(query, index, t, 4, credit_check="high")

    # Multiple Tags
    t = "@credit_score:{high|low}"
    search(query, index, t, 6)

    # Simple Numeric Filter
    n1 = "@age:[18 +inf]"
    search(query, index, n1, 4, age_range=(18, 100))

    # intersection of rules
    n2 = "@age:[18 (100]"
    search(query, index, n2, 3, age_range=(18, 99))

    n3 = "(@age:[-inf (18] | @age:[(94 +inf])"
    search(query, index, n3, 4, age_range=(95, 17))

    n4 = "(-@age:[18 18])"
    search(query, index, n4, 6, age_range=(0, 0, 18))

    # Geographic filters
    g = "@location:[-122.4194 37.7749 1 m]"
    search(query, index, g, 3, location="-122.4194,37.7749")

    g = "(-@location:[-122.4194 37.7749 1 m])"
    search(query, index, g, 4, location="-110.0839,37.3861")

    # Text filters
    t = "@job:engineer"
    search(query, index, t, 2)

    t = "(-@job:engineer)"
    search(query, index, t, 5)

    t = "@job:enginee*"
    search(query, index, t, 2)

    t = "@job:(engine*|doctor)"
    search(query, index, t, 4)

    t = "@job:*engine*"
    search(query, index, t, 2)


def test_filter_combinations(index, query):
    # test combinations
    # intersection
    t = Tag("credit_score") == "high"
    text = Text("job") == "engineer"
    search(query, index, t & text, 2, credit_check="high")

    # union
    t = Tag("credit_score") == "high"
    text = Text("job") == "engineer"
    search(query, index, t | text, 4, credit_check="high")

    # union of negated expressions
    _filter = (Tag("credit_score") != "high") & (Text("job") != "engineer")
    search(query, index, _filter, 3)

    # geo + text
    g = Geo("location") == GeoRadius(-122.4194, 37.7749, 1, unit="m")
    text = Text("job") == "engineer"
    search(query, index, g & text, 1, location="-122.4194,37.7749")

    # geo + text
    g = Geo("location") != GeoRadius(-122.4194, 37.7749, 1, unit="m")
    text = Text("job") == "engineer"
    search(query, index, g & text, 1, location="-110.0839,37.3861")

    # num + text + geo
    n = (Num("age") >= 18) & (Num("age") < 100)
    t = Text("job") != "engineer"
    g = Geo("location") == GeoRadius(-122.4194, 37.7749, 1, unit="m")
    search(query, index, n & t & g, 1, age_range=(18, 99), location="-122.4194,37.7749")


def test_paginate_vector_query(index, vector_query, sample_data):
    batch_size = 2
    all_results = []
    for i, batch in enumerate(index.paginate(vector_query, batch_size), start=1):
        all_results.extend(batch)
        assert len(batch) <= batch_size

    expected_total_results = len(sample_data)
    expected_iterations = -(-expected_total_results // batch_size)  # Ceiling division
    assert len(all_results) == expected_total_results
    assert i == expected_iterations


def test_paginate_filter_query(index, filter_query):
    batch_size = 3
    all_results = []
    for i, batch in enumerate(index.paginate(filter_query, batch_size), start=1):
        all_results.extend(batch)
        assert len(batch) <= batch_size

    expected_count = 4  # Adjust based on your filter
    expected_iterations = -(-expected_count // batch_size)  # Ceiling division
    assert len(all_results) == expected_count
    assert i == expected_iterations
    assert all(item["credit_score"] == "high" for item in all_results)


def test_paginate_range_query(index, range_query):
    batch_size = 1
    all_results = []
    for i, batch in enumerate(index.paginate(range_query, batch_size), start=1):
        all_results.extend(batch)
        assert len(batch) <= batch_size

    expected_count = 4  # Adjust based on your range query
    expected_iterations = -(-expected_count // batch_size)  # Ceiling division
    assert len(all_results) == expected_count
    assert i == expected_iterations
    assert all(float(item["vector_distance"]) <= 0.2 for item in all_results)


def test_no_content_query_returns_ids(index, sample_data):
    """NOCONTENT results must survive the missing-field-payload filter.

    Unlike the expiry race this needs no timing: under ``NOCONTENT`` the server
    returns ids and no field data for *every* healthy match, so the drop
    heuristic in ``process_results`` sees the same shape it uses to detect a
    race victim. Before the ``_no_content`` short-circuit this returned an empty
    list for every NOCONTENT query -- including through ``paginate``.
    """
    total = len(sample_data)
    high_credit = sum(1 for d in sample_data if d["credit_score"] == "high")

    # Plain filter, vector, and normalize-distance shapes. The last one used to
    # raise KeyError on the absent vector_distance rather than return ids.
    for query, expected in [
        (FilterQuery(filter_expression=Tag("credit_score") == "high"), high_credit),
        (
            VectorQuery(
                vector=[0.1, 0.1, 0.5],
                vector_field_name="user_embedding",
                num_results=total,
            ),
            total,
        ),
        (
            VectorQuery(
                vector=[0.1, 0.1, 0.5],
                vector_field_name="user_embedding",
                num_results=total,
                normalize_vector_distance=True,
            ),
            total,
        ),
    ]:
        results = index.query(query.no_content())
        assert [doc["id"] for doc in results] and len(results) == expected
        assert results.dropped_count == 0
        assert results.complete

    # paginate must reach the end of a NOCONTENT result set, not stop on page 1.
    paged = [
        doc
        for batch in index.paginate(
            FilterQuery(filter_expression=Tag("credit_score") == "high").no_content(),
            page_size=2,
        )
        for doc in batch
    ]
    assert len(paged) == high_credit


def test_sort_filter_query(index, sorted_filter_query):
    t = Text("job") % None
    search(sorted_filter_query, index, t, 7, sort=True)


def test_sort_vector_query(index, sorted_vector_query):
    t = Text("job") % None
    search(sorted_vector_query, index, t, 7, sort=True)


def test_sort_range_query(index, sorted_range_query):
    t = Text("job") % None
    search(sorted_range_query, index, t, 7, sort=True)


def test_query_with_chunk_number_zero():
    doc_base_id = "8675309"
    file_id = "e9ffbac9ff6f67cc"
    chunk_num = 0

    filter_conditions = (
        (Tag("doc_base_id") == doc_base_id)
        & (Tag("file_id") == file_id)
        & (Num("chunk_number") == chunk_num)
    )

    expected_query_str = (
        "((@doc_base_id:{8675309} @file_id:{e9ffbac9ff6f67cc}) @chunk_number:[0 0])"
    )
    assert (
        str(filter_conditions) == expected_query_str
    ), "Query with chunk_number zero is incorrect"


def test_hybrid_policy_batches_mode(index, vector_query):
    """Test vector query with BATCHES hybrid policy."""
    # Create a filter
    t = Tag("credit_score") == "high"

    # Set hybrid policy to BATCHES
    vector_query.set_hybrid_policy("BATCHES")
    vector_query.set_batch_size(2)

    # Set the filter
    vector_query.set_filter(t)

    # Check query string
    assert "HYBRID_POLICY BATCHES BATCH_SIZE 2" in str(vector_query)

    # Execute query
    results = index.query(vector_query)

    # Check results - should have filtered to "high" credit scores
    assert len(results) > 0
    for result in results:
        assert result["credit_score"] == "high"


def test_hybrid_policy_adhoc_bf_mode(index, vector_query):
    """Test vector query with ADHOC_BF hybrid policy."""
    # Create a filter
    t = Tag("credit_score") == "high"

    # Set hybrid policy to ADHOC_BF
    vector_query.set_hybrid_policy("ADHOC_BF")

    # Set the filter
    vector_query.set_filter(t)

    # Check query string
    assert "HYBRID_POLICY ADHOC_BF" in str(vector_query)

    # Execute query
    results = index.query(vector_query)

    # Check results - should have filtered to "high" credit scores
    assert len(results) > 0
    for result in results:
        assert result["credit_score"] == "high"


def test_range_query_with_epsilon(index):
    """Integration test: Execute range query with epsilon parameter against Redis."""
    # Create a range query with epsilon
    epsilon_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job"],
        distance_threshold=0.3,
        epsilon=0.5,  # Larger than default to get potentially more results
    )

    # Verify query string contains epsilon attribute
    query_string = str(epsilon_query)
    assert "$EPSILON: 0.5" in query_string

    # Verify epsilon property is set
    assert epsilon_query.epsilon == 0.5

    # Test setting epsilon
    epsilon_query.set_epsilon(0.1)
    assert epsilon_query.epsilon == 0.1
    assert "$EPSILON: 0.1" in str(epsilon_query)

    # Execute basic query without epsilon to ensure functionality
    basic_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job"],
        distance_threshold=0.2,
    )

    results = index.query(basic_query)

    # Check results
    for result in results:
        assert float(result["vector_distance"]) <= 0.2


def test_range_query_with_filter_and_hybrid_policy(index):
    """Integration test: Test construction of a range query with filter and hybrid policy."""
    # Create a filter for high credit score
    credit_filter = Tag("credit_score") == "high"

    # Create a range query with filter and hybrid policy
    query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job"],
        filter_expression=credit_filter,
        distance_threshold=0.5,
        hybrid_policy="BATCHES",
        batch_size=2,
    )

    # Check query string and parameters
    query_string = str(query)
    assert "@credit_score:{high}" in query_string
    assert "HYBRID_POLICY" not in query_string
    assert query.hybrid_policy == "BATCHES"
    assert query.batch_size == 2
    assert query.params["HYBRID_POLICY"] == "BATCHES"
    assert query.params["BATCH_SIZE"] == 2

    # Execute basic query with filter but without hybrid policy
    basic_filter_query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        return_fields=["user", "credit_score", "age", "job"],
        filter_expression=credit_filter,
        distance_threshold=0.5,
    )

    results = index.query(basic_filter_query)

    # Check results
    for result in results:
        assert result["credit_score"] == "high"
        assert float(result["vector_distance"]) <= 0.5


def test_query_normalize_cosine_distance(index, normalized_vector_query):

    res = index.query(normalized_vector_query)

    for r in res:
        assert 0 <= float(r["vector_distance"]) <= 1


def test_query_cosine_distance_un_normalized(index, vector_query):

    res = index.query(vector_query)

    assert any(float(r["vector_distance"]) > 1 for r in res)


def test_query_l2_distance_un_normalized(L2_index, vector_query):

    res = L2_index.query(vector_query)

    assert any(float(r["vector_distance"]) > 1 for r in res)


def test_query_l2_distance_normalized(L2_index, normalized_vector_query):

    res = L2_index.query(normalized_vector_query)

    for r in res:
        assert 0 <= float(r["vector_distance"]) <= 1


def test_range_query_normalize_cosine_distance(index, normalized_range_query):

    res = index.query(normalized_range_query)

    for r in res:
        assert 0 <= float(r["vector_distance"]) <= 1


@pytest.mark.parametrize(
    ("threshold", "vector"),
    [
        (0.9, [0.1, 0.1, 0.5]),
        # All sample_data vectors are farther than L2 distance 2.0 from [10, 10, 10],
        # so threshold=0.0 requires sys.float_info.max rather than the COSINE radius 2.0.
        (0.0, [10.0, 10.0, 10.0]),
    ],
)
def test_range_query_normalize_matches_scored_docs(index, L2_index, threshold, vector):
    """Normalized VectorRangeQuery returns exactly the docs scoring >= threshold
    for both COSINE and L2 indexes, and can be reused across both without mutation."""
    range_query = VectorRangeQuery(
        vector=vector,
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
        return_score=True,
        return_fields=["user"],
        distance_threshold=threshold,
    )
    all_query = VectorQuery(
        vector=vector,
        vector_field_name="user_embedding",
        normalize_vector_distance=True,
        return_score=True,
        return_fields=["user"],
        num_results=100,
    )

    for idx in (L2_index, index):
        all_docs = idx.query(all_query)
        expected_ids = {
            doc["id"] for doc in all_docs if float(doc["vector_distance"]) >= threshold
        }
        assert expected_ids
        range_docs = idx.query(range_query)
        actual_ids = {doc["id"] for doc in range_docs}
        assert actual_ids == expected_ids
        for doc in range_docs:
            assert float(doc["vector_distance"]) >= threshold


def test_range_query_normalize_bad_input(index):
    with pytest.raises(ValueError):
        VectorRangeQuery(
            vector=[0.1, 0.1, 0.5],
            vector_field_name="user_embedding",
            normalize_vector_distance=True,
            return_score=True,
            return_fields=["user", "credit_score", "age", "job", "location"],
            distance_threshold=1.2,
        )


@pytest.mark.parametrize(
    "scorer", ["BM25", "TFIDF", "TFIDF.DOCNORM", "DISMAX", "DOCSCORE"]
)
def test_text_query(index, scorer):
    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]

    text_query = TextQuery(
        text=text,
        text_field_name=text_field,
        text_scorer=scorer,
        return_fields=return_fields,
    )
    results = index.query(text_query)

    assert len(results) == 4

    # make sure at least one word from the query is in the description
    for result in results:
        assert any(word in result[text_field] for word in text.split())


# test that text queries work with filter expressions
def test_text_query_with_filter(index):
    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    return_fields = ["user", "credit_score", "age", "job", "location", "description"]
    filter_expression = (Tag("credit_score") == ("high")) & (Num("age") > 30)
    scorer = "TFIDF"

    text_query = TextQuery(
        text=text,
        text_field_name=text_field,
        text_scorer=scorer,
        filter_expression=filter_expression,
        return_fields=return_fields,
        stopwords=None,
    )
    results = index.query(text_query)
    assert len(results) == 2
    for result in results:
        description = _result_or_hash_field(index, result, text_field)
        credit_score = _result_or_hash_field(index, result, "credit_score")
        age = _result_or_hash_field(index, result, "age")
        assert any(word in description for word in text.split())
        assert credit_score == "high"
        assert int(age) > 30


# test that text queries worked with text filter expressions on the same text field
def test_text_query_with_text_filter(index):
    text = "a medical professional with expertise in lung cancer"
    text_field = "description"
    scorer = "TFIDF.DOCNORM"
    return_fields = ["age", "job", "description"]
    filter_expression = Text(text_field) == ("medical")

    text_query = TextQuery(
        text=text,
        text_field_name=text_field,
        text_scorer=scorer,
        filter_expression=filter_expression,
        return_fields=return_fields,
    )
    results = index.query(text_query)
    assert len(results) == 2
    for result in results:
        assert any(word in result[text_field] for word in text.split())
        assert "medical" in result[text_field]

    filter_expression = Text(text_field) != ("research")

    text_query = TextQuery(
        text=text,
        text_field_name=text_field,
        text_scorer=scorer,
        filter_expression=filter_expression,
        return_fields=return_fields,
    )

    results = index.query(text_query)
    assert len(results) == 3
    for result in results:
        assert any(word in result[text_field] for word in text.split())
        assert "research" not in result[text_field]


@pytest.mark.parametrize("scorer", ["BM25", "BM25STD", "TFIDF", "TFIDF.DOCNORM"])
def test_text_query_word_weights(index, scorer):
    skip_if_redis_version_below(index.client, "7.2.0")

    text = "a medical professional with expertise in lung cancers"
    text_field = "description"
    return_fields = ["description"]

    weights = {
        "medical": 1.1,
        "cancers": 1.15,
    }  # use small weights to not change results

    # test we can run a query with text weights
    weighted_query = TextQuery(
        text=text,
        text_field_name=text_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights=weights,
        sort_by="description",
    )

    weighted_results = index.query(weighted_query)
    assert len(weighted_results) == 4

    # test that weights do change the scores on results
    unweighted_query = TextQuery(
        text=text,
        text_field_name=text_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights={},
        sort_by="description",
    )

    unweighted_results = index.query(unweighted_query)

    for weighted, unweighted in zip(weighted_results, unweighted_results):
        # test that the same results are returned when small weights are used
        assert weighted["description"] == unweighted["description"]
        # test the score still changes slightly with small weights
        if any([word in weighted["description"] for word in weights]):
            assert weighted["score"] > unweighted["score"]

    # test that weights do change the document score and order of results
    weights = {"medical": 5, "cancers": 3.4}  # switch the weights
    weighted_query = TextQuery(
        text=text,
        text_field_name=text_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights=weights,
    )

    weighted_results = index.query(weighted_query)
    assert weighted_results != unweighted_results

    # test assigning weights on construction is equivalent to setting them on the query object
    new_query = TextQuery(
        text=text,
        text_field_name=text_field,
        return_fields=return_fields,
        text_scorer=scorer,
        text_weights=None,
    )

    new_query.set_text_weights(weights)

    new_weighted_results = index.query(new_query)
    assert new_weighted_results == weighted_results


def test_vector_query_with_ef_runtime(index, vector_query, sample_data):
    """
    Integration test: Verify that setting EF_RUNTIME on a VectorQuery works correctly.
    """
    vector_query.set_ef_runtime(100)
    query_string = str(vector_query)
    # Check that the query string includes the EF_RUNTIME parameter indicator
    assert (
        f"{vector_query.__class__.EF_RUNTIME} ${vector_query.__class__.EF_RUNTIME_PARAM}"
        in query_string
    ), "EF_RUNTIME not in query string"
    results = index.query(vector_query)
    assert len(results) > 0
    for result in results:
        assert "vector_distance" in result


def test_vector_query_with_ef_runtime_flat_index(flat_index, vector_query, sample_data):
    """
    Integration test: Verify that Redis ignores EF_RUNTIME on a query if the
    algo is "flat." EF_RUNTIME is only valid with the "hnsw" algorithm.
    """
    vector_query.set_ef_runtime(100)

    # The vector query does not know if the index field supports EF_RUNTIME,
    # so it should include this param in the query string if asked.
    query_string = str(vector_query)
    assert (
        f"{vector_query.__class__.EF_RUNTIME} ${vector_query.__class__.EF_RUNTIME_PARAM}"
        in query_string
    ), "EF_RUNTIME should be in query string"

    # However, the index should raise an error if EF_RUNTIME is set on a flat index.
    with pytest.raises(QueryValidationError):  # noqa: F821
        flat_index.query(vector_query)


@pytest.fixture
def missing_fields_index(worker_id, client):
    """Create an index with INDEXMISSING and INDEXEMPTY enabled fields and test data."""
    skip_if_redis_version_below(client, "7.2.0")

    # Create an index with INDEXMISSING enabled fields (filterable fields only)
    missing_index = SearchIndex.from_dict(
        {
            "index": {
                "name": f"missing_test_index_{worker_id}",
                "prefix": f"missing_{worker_id}",
                "storage_type": "hash",
            },
            "fields": [
                # Text field with both INDEXMISSING and INDEXEMPTY
                {
                    "name": "title",
                    "type": "text",
                    "attrs": {"index_missing": True, "index_empty": True},
                },
                # Tag field with both INDEXMISSING and INDEXEMPTY
                {
                    "name": "category",
                    "type": "tag",
                    "attrs": {"index_missing": True, "index_empty": True},
                },
                # Numeric field with INDEXMISSING
                {"name": "price", "type": "numeric", "attrs": {"index_missing": True}},
                # Geo field with INDEXMISSING
                {"name": "location", "type": "geo", "attrs": {"index_missing": True}},
                # Regular field without INDEXMISSING for comparison
                {"name": "description", "type": "text"},
            ],
        },
        redis_client=client,
    )

    # Create the index
    missing_index.create(overwrite=True)

    # Load test data with different missing field scenarios
    test_data = [
        {
            "id": "complete",
            "title": "Complete Document",
            "category": "electronics",
            "price": 99,
            "location": "-122.4194,37.7749",
            "description": "A complete document with all fields",
        },
        {
            "id": "empty_strings",
            "title": "",  # Empty title
            "category": "",  # Empty category
            "price": 150,
            "location": "-74.0060,40.7128",
            "description": "Document with empty string values",
        },
        {
            "id": "partial_missing",
            "title": "Partial Document",
            # missing category field
            "price": 75,
            # missing location field
            "description": "Document missing some fields",
        },
        {
            "id": "mostly_missing",
            # missing title, category, price, location fields
            "description": "Document with most fields missing",
        },
        {
            "id": "zero_price",
            "title": "Zero Price Item",
            "category": "free",
            "price": 0,  # Valid zero value
            "location": "-118.2437,34.0522",
            "description": "Document with zero price",
        },
    ]

    missing_index.load(test_data, id_field="id")

    yield missing_index, f"missing_{worker_id}"

    # Clean up
    missing_index.delete(drop=True)


def test_empty_string_tag_matches_the_empty_value_only(missing_fields_index):
    """`""` is a tag value of its own, as `INDEXEMPTY` makes it on the server."""
    missing_index, prefix = missing_fields_index

    def ids(expression):
        query = FilterQuery(filter_expression=expression, return_fields=["id"])
        return {result["id"] for result in missing_index.query(query)}

    assert ids(Tag("category") == "") == {f"{prefix}:empty_strings"}
    assert ids(Tag("category") == [""]) == {f"{prefix}:empty_strings"}
    assert f"{prefix}:empty_strings" not in ids(Tag("category") != "")
    assert f"{prefix}:complete" in ids(Tag("category") != "")
    assert ids((Tag("category") == "") & (Num("price") > 100)) == {
        f"{prefix}:empty_strings"
    }
    # An empty list still selects nothing, and is not the empty-string tag.
    assert ids(Tag("category") == []) == set()


def test_basic_missing_field_queries(missing_fields_index):
    """
    Test the fundamental is_missing() functionality across all supported field types.

    This test validates that Redis v2.10's INDEXMISSING feature works correctly for:
    - Text fields: Search for documents completely missing a text field
    - Tag fields: Search for documents missing tag/categorical data
    - Numeric fields: Search for documents missing numerical values
    - Geo fields: Search for documents missing location data

    Why this matters: INDEXMISSING enables data quality checks, incomplete record
    identification, and conditional processing based on field presence. This is the
    foundation test ensuring the core functionality works for each filterable field type.
    """
    missing_index, prefix = missing_fields_index

    # Test missing text field
    missing_title_query = FilterQuery(
        filter_expression=Text("title").is_missing(),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_title_query)
    assert len(results) == 1
    assert results[0]["id"] == f"{prefix}:mostly_missing"

    # Test missing tag field
    missing_category_query = FilterQuery(
        filter_expression=Tag("category").is_missing(),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_category_query)
    assert len(results) == 2  # partial_missing and mostly_missing
    result_ids = {result["id"] for result in results}
    assert f"{prefix}:partial_missing" in result_ids
    assert f"{prefix}:mostly_missing" in result_ids

    # Test missing numeric field
    missing_price_query = FilterQuery(
        filter_expression=Num("price").is_missing(), return_fields=["id", "description"]
    )
    results = missing_index.query(missing_price_query)
    assert len(results) == 1
    assert results[0]["id"] == f"{prefix}:mostly_missing"

    # Test missing geo field
    missing_location_query = FilterQuery(
        filter_expression=Geo("location").is_missing(),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_location_query)
    assert len(results) == 2  # partial_missing and mostly_missing
    result_ids = {result["id"] for result in results}
    assert f"{prefix}:partial_missing" in result_ids
    assert f"{prefix}:mostly_missing" in result_ids


def test_missing_vs_empty_field_distinction(missing_fields_index):
    """
    Test the critical distinction between missing fields and empty string values.

    This test validates that Redis v2.10's INDEXEMPTY and INDEXMISSING features work
    differently:
    - INDEXMISSING: Finds documents where the field is completely absent
    - INDEXEMPTY: Enables searching for empty string values ("") in TEXT/TAG fields

    Why this matters: Applications need to distinguish between "no data provided"
    (missing field) vs "empty data provided" (empty string). This enables more
    sophisticated data validation and quality checks. For example, a user might
    submit a form with an empty title field vs not providing a title at all.
    """
    missing_index, prefix = missing_fields_index

    # Find documents missing the title field entirely (field not present)
    missing_title_query = FilterQuery(
        filter_expression=Text("title").is_missing(),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_title_query)
    assert len(results) == 1
    assert results[0]["id"] == f"{prefix}:mostly_missing"

    # Verify that documents with empty strings are NOT found by is_missing()
    # Empty string documents have the field present but with "" value
    for result in results:
        assert result["id"] != f"{prefix}:empty_strings"

    # Test the same distinction for tag fields
    missing_category_query = FilterQuery(
        filter_expression=Tag("category").is_missing(),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_category_query)

    # Should find documents missing category field, but not those with empty categories
    missing_ids = {result["id"] for result in results}
    assert f"{prefix}:mostly_missing" in missing_ids
    assert f"{prefix}:partial_missing" in missing_ids
    assert f"{prefix}:empty_strings" not in missing_ids  # Has empty string, not missing


def test_missing_fields_business_logic_integration(missing_fields_index):
    """
    Test combining missing field filters with business logic for real-world scenarios.

    This test demonstrates practical applications where missing field detection is
    combined with business rules:
    - Inventory management: High-value items missing categorization
    - Data quality: Products missing price information
    - Content management: Articles missing required metadata

    Why this matters: Real applications rarely search for missing fields in isolation.
    They combine missing field detection with business logic to identify actionable
    data quality issues, incomplete records that need attention, or documents ready
    for specific processing workflows.
    """
    missing_index, prefix = missing_fields_index

    # Business scenario: Find high-value items (>$50) missing category information
    # This helps identify expensive products that need proper categorization
    high_value_missing_category = FilterQuery(
        filter_expression=(Num("price") > 50) & Tag("category").is_missing(),
        return_fields=["id", "price", "description"],
    )
    results = missing_index.query(high_value_missing_category)
    assert len(results) == 1  # partial_missing has price=75 and missing category
    assert results[0]["id"] == f"{prefix}:partial_missing"

    # Business scenario: Find all documents missing price data for inventory audit
    # This helps identify products that need pricing information
    missing_price_audit = FilterQuery(
        filter_expression=Num("price").is_missing(), return_fields=["id", "description"]
    )
    results = missing_index.query(missing_price_audit)
    assert len(results) == 1
    result_ids = {result["id"] for result in results}
    assert f"{prefix}:mostly_missing" in result_ids

    # Business scenario: Find items that are either free (price=0) OR have missing price
    free_or_no_price = FilterQuery(
        filter_expression=(Num("price") == 0) | Num("price").is_missing(),
        return_fields=["id", "price", "description"],
    )
    results = missing_index.query(free_or_no_price)
    assert {result["id"] for result in results} == {
        f"{prefix}:mostly_missing",
        f"{prefix}:zero_price",
    }


def test_complex_missing_field_combinations(missing_fields_index):
    """
    Test complex logical combinations of missing field filters using AND/OR operations.

    This test validates that missing field filters can be combined with logical
    operators to create sophisticated queries:
    - OR operations: Find documents missing ANY of several critical fields
    - AND operations: Find documents missing ALL of a set of fields
    - Mixed operations: Complex business rules about data completeness

    Why this matters: Real-world data quality checks often need to identify records
    with multiple types of missing data. This enables flexible data quality rules
    and completeness scoring for filterable fields.
    """
    missing_index, prefix = missing_fields_index

    # Find documents missing ANY critical business field (data quality red flags)
    missing_any_critical_field = FilterQuery(
        filter_expression=(
            Text("title").is_missing()
            | Tag("category").is_missing()
            | Num("price").is_missing()
        ),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_any_critical_field)
    assert len(results) == 2  # partial_missing and mostly_missing
    result_ids = {result["id"] for result in results}
    assert f"{prefix}:partial_missing" in result_ids
    assert f"{prefix}:mostly_missing" in result_ids

    # Find documents missing ALL critical fields (severely incomplete records)
    missing_all_critical_fields = FilterQuery(
        filter_expression=(
            Text("title").is_missing()
            & Tag("category").is_missing()
            & Num("price").is_missing()
        ),
        return_fields=["id", "description"],
    )
    results = missing_index.query(missing_all_critical_fields)
    assert len(results) == 1
    assert results[0]["id"] == f"{prefix}:mostly_missing"


def test_data_quality_completeness_analysis(missing_fields_index):
    """
    Test data quality analysis patterns using missing field detection.

    This test demonstrates how missing field queries enable data quality monitoring:
    - Calculate data completeness rates across the dataset
    - Identify records suitable for different processing workflows
    - Measure the impact of data quality issues on searchable content

    Why this matters: Organizations need to monitor and improve data quality over time.
    Missing field detection enables automated data quality dashboards, completeness
    scoring, and identification of records that need human review or automated
    enrichment. This is essential for maintaining high-quality searchable content.
    """
    missing_index, prefix = missing_fields_index

    # Calculate total searchable documents (baseline for quality metrics)
    total_docs = missing_index.query(CountQuery("*"))
    assert total_docs == 5  # Every document, so none failed to index

    # Identify incomplete records missing required business fields
    incomplete_records = FilterQuery(
        filter_expression=(Text("title").is_missing() | Num("price").is_missing()),
        return_fields=["id"],
    )
    incomplete_docs = missing_index.query(incomplete_records)
    incomplete_count = len(incomplete_docs)

    # Calculate data completeness rate for monitoring
    completion_rate = (total_docs - incomplete_count) / total_docs
    assert (
        completion_rate > 0.3
    )  # At least 30% of docs should be complete with test data


def test_missing_fields_workflow_filtering(missing_fields_index):
    """
    Test missing field filters in workflow and processing scenarios.

    This test validates using missing field detection to filter documents for
    specific processing workflows:
    - Content processing: Only process documents with sufficient text content
    - Recommendation systems: Only include items with pricing data
    - Content pipelines: Filter documents ready for each processing stage

    Why this matters: Modern applications have multi-stage processing pipelines
    where different stages require different fields to be present. Missing field
    detection enables intelligent filtering to ensure each processing step only
    receives documents it can actually process, improving efficiency and preventing
    errors in downstream systems.
    """
    missing_index, prefix = missing_fields_index

    # Workflow 1: Identify documents ready for text processing (need title content)
    text_processing_ready = FilterQuery(
        filter_expression=(
            (Text("title") == "Complete Document")
            | (Text("title") == "Partial Document")
            | (Text("title") == "Zero Price Item")
        ),
        return_fields=["id", "title", "description"],
    )
    results = missing_index.query(text_processing_ready)
    assert len(results) == 3

    # Verify all results have text content for processing
    for result in results:
        assert "title" in result and result["title"] != ""
        assert "description" in result

    # Workflow 2: Identify items suitable for price-based recommendations
    price_based_recommendations = FilterQuery(
        filter_expression=Num("price") >= 0,  # Has valid price data
        return_fields=["id", "price", "title"],
    )
    results = missing_index.query(price_based_recommendations)
    assert len(results) == 4  # Every document with a price

    # Verify all results have pricing data for recommendations
    for result in results:
        assert "price" in result

    # Workflow 3: Complete document processing (have all key fields)
    complete_processing_ready = FilterQuery(
        filter_expression=Text("title") == "Complete Document",
        return_fields=["id", "title", "category", "price"],
    )
    results = missing_index.query(complete_processing_ready)
    assert len(results) == 1
    assert results[0]["id"] == f"{prefix}:complete"
    assert results[0]["category"] == "electronics"
    assert results[0]["price"] == "99"


@pytest.mark.parametrize("storage_type", ["hash", "json"])
def test_validated_geo_values_are_the_ones_redis_indexes(
    storage_type, redis_url, worker_id
):
    """Every location `validate_on_load` accepts is indexed, at the edges too."""
    accepted = ["180,85.05112878", "-180,-85.05112878", "1e1, .5"]
    if storage_type == "json":
        accepted.append(["-122.4194,37.7749", "10,20"])
    name = f"geo_bounds_{storage_type}_{worker_id}_{uuid.uuid4().hex[:8]}"
    index = SearchIndex.from_dict(
        {
            "index": {"name": name, "prefix": name, "storage_type": storage_type},
            "fields": [{"name": "location", "type": "geo"}],
        },
        redis_url=redis_url,
        validate_on_load=True,
    )
    index.create(overwrite=True)
    try:
        index.load([{"location": location} for location in accepted])
        assert int(index.info()["hash_indexing_failures"]) == 0
        assert index.query(CountQuery("*")) == len(accepted)

        # Past the latitude Redis indexes, so Redis would drop the document.
        with pytest.raises(SchemaValidationError):
            index.load([{"location": "0,85.06"}])
    finally:
        index.delete(drop=True)


# A raw-string union filter is what exercises the parenthesization of a filter
# clause: FilterExpression unions self-parenthesize via `format_expression`, so
# only a raw string can bind across the surrounding intersection. Regression
# coverage for issue #708.
UNION_FILTER = "@credit_score:{high} | @credit_score:{medium}"


def test_vector_query_with_raw_string_union_filter(index):
    """A multi-clause KNN pre-filter must be parenthesized to be valid at all.

    Redis rejects a bare multi-clause pre-filter, so before the fix this query
    raised a syntax error rather than returning wrong results. The credit score
    assertion additionally proves the filter is applied rather than dropped.
    """
    query = VectorQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        filter_expression=UNION_FILTER,
        return_fields=["user", "credit_score"],
        num_results=10,
    )

    results = index.query(query)

    assert {result["credit_score"] for result in results} == {"high", "medium"}
    assert {result["user"] for result in results} == {
        "john",
        "nancy",
        "tyler",
        "tim",
        "joe",
    }


def test_vector_range_query_with_raw_string_union_filter(index):
    """A union filter must stay grouped inside the vector range intersection.

    Only john and mary sit at distance 0 from the query vector, and john is the
    only one of the two with a credit score the filter admits. Without its own
    parentheses the query parses as (range AND high) OR medium, which also
    returns joe -- a document whose embedding is the negation of the query
    vector and so nowhere near the range.

    `return_score=False` is load-bearing, not incidental. Redis yields no
    distance for a document matched only through the stray union branch, and
    with the distance requested `process_results` drops any such document as a
    suspected Redis 8.8 expiry race. That silently masks the extra result, so
    with the default `return_score=True` this test passes even on the unfixed
    code -- verified against v0.27.0, which returns ["john"] with the score
    requested and ["john", "joe"] without it.
    """
    query = VectorRangeQuery(
        vector=[0.1, 0.1, 0.5],
        vector_field_name="user_embedding",
        distance_threshold=0.01,
        filter_expression=UNION_FILTER,
        return_fields=["user", "credit_score"],
        num_results=10,
        return_score=False,
    )

    results = index.query(query)

    assert [result["user"] for result in results] == ["john"]


@pytest.mark.parametrize(
    "value",
    ["back`tick", "tab\tsep", "line\nbreak", "cr\rx", "vt\x0bx", "ff\x0cx"],
    ids=["backtick", "tab", "newline", "carriage-return", "vertical-tab", "form-feed"],
)
def test_tag_filter_matches_values_with_backtick_or_ascii_whitespace(
    client, redis_test_name, value
):
    """Tag values with a backtick or ASCII whitespace inside them match with `==`, `!=` and `%`."""
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": redis_test_name("tag_escape"),
                "prefix": redis_test_name("tag_escape_doc"),
                "storage_type": "hash",
            },
            "fields": [{"name": "tag", "type": "tag"}],
        },
        redis_client=client,
    )
    index.create(overwrite=True)
    try:
        index.load(
            [{"id": "1", "tag": value}, {"id": "2", "tag": "other"}], id_field="id"
        )

        def ids(expression):
            query = FilterQuery(filter_expression=expression, return_fields=["id"])
            return sorted(doc["id"].split(":")[-1] for doc in index.query(query))

        assert ids(Tag("tag") == value) == ["1"]
        assert ids(Tag("tag") != value) == ["2"]
        assert ids(Tag("tag") % (value[:-1] + "*")) == ["1"]
    finally:
        index.delete(drop=True)


@pytest.mark.parametrize("value", ["ab\n", "\tlead"], ids=["trailing", "leading"])
def test_tag_filter_matches_hash_values_with_edge_whitespace(
    client, redis_test_name, value
):
    """A HASH index trims whitespace at the ends of a tag value, and the filter still matches it."""
    index = SearchIndex.from_dict(
        {
            "index": {
                "name": redis_test_name("tag_edge"),
                "prefix": redis_test_name("tag_edge_doc"),
                "storage_type": "hash",
            },
            "fields": [{"name": "tag", "type": "tag"}],
        },
        redis_client=client,
    )
    index.create(overwrite=True)
    try:
        index.load(
            [{"id": "1", "tag": value}, {"id": "2", "tag": "other"}], id_field="id"
        )

        def ids(expression):
            query = FilterQuery(filter_expression=expression, return_fields=["id"])
            return sorted(doc["id"].split(":")[-1] for doc in index.query(query))

        assert ids(Tag("tag") == value) == ["1"]
        assert ids(Tag("tag") != value) == ["2"]
    finally:
        index.delete(drop=True)
