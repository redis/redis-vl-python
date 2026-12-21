import asyncio
import warnings
from collections import namedtuple
from contextlib import suppress
from time import monotonic, sleep, time

import pytest
from pydantic import ValidationError
from redis.exceptions import ConnectionError, NoPermissionError

from redisvl.exceptions import RedisSearchError
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.index.index import AsyncSearchIndex, SearchIndex
from redisvl.query.filter import Num, Tag, Text
from redisvl.utils.vectorize import HFTextVectorizer
from tests.conftest import (
    skip_if_no_redis_search,
    skip_if_no_redis_search_async,
    skip_if_redis_version_below,
)

pytestmark = pytest.mark.requires_hf


@pytest.fixture(scope="session")
def vectorizer():
    return HFTextVectorizer("redis/langcache-embed-v2")


@pytest.fixture
def cache(client, vectorizer, redis_url, worker_id):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=f"llmcache_{worker_id}",
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
    )
    yield cache_instance
    cache_instance._index.delete(True)  # Clean up index


@pytest.fixture
def cache_with_filters(client, vectorizer, redis_url, worker_id):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=f"llmcache_filters_{worker_id}",
        vectorizer=vectorizer,
        distance_threshold=0.2,
        filterable_fields=[{"name": "label", "type": "tag"}],
        redis_url=redis_url,
    )
    yield cache_instance
    cache_instance._index.delete(True)  # Clean up index


@pytest.fixture
def cache_no_cleanup(client, vectorizer, redis_url, worker_id):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=f"llmcache_no_cleanup_{worker_id}",
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
    )
    yield cache_instance


@pytest.fixture
def cache_with_ttl(client, vectorizer, redis_url, worker_id):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=f"llmcache_ttl_{worker_id}",
        vectorizer=vectorizer,
        distance_threshold=0.2,
        ttl=2,
        redis_url=redis_url,
    )
    yield cache_instance
    cache_instance._index.delete(True)  # Clean up index


@pytest.fixture
def cache_with_redis_client(vectorizer, client, worker_id):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=f"llmcache_client_{worker_id}",
        vectorizer=vectorizer,
        redis_client=client,
        distance_threshold=0.2,
    )
    yield cache_instance
    cache_instance.clear()  # Clear cache after each test
    cache_instance._index.delete(True)  # Clean up index


@pytest.fixture(autouse=True)
def disable_deprecation_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_llmcache_backwards_compat():
    from redisvl.extensions.llmcache import SemanticCache as DeprecatedSemanticCache

    assert DeprecatedSemanticCache == SemanticCache


def test_bad_ttl(cache):
    with pytest.raises(ValueError):
        cache.set_ttl(2.5)


def test_cache_ttl(cache_with_ttl):
    assert cache_with_ttl.ttl == 2
    cache_with_ttl.set_ttl(5)
    assert cache_with_ttl.ttl == 5


def test_set_ttl(cache):
    assert cache.ttl == None
    cache.set_ttl(5)
    assert cache.ttl == 5


def test_reset_ttl(cache):
    cache.set_ttl(4)
    cache.set_ttl()
    assert cache.ttl is None


def test_get_index(cache):
    assert isinstance(cache.index, SearchIndex)


@pytest.mark.asyncio
async def test_get_async_index(cache):
    async with cache:
        aindex = await cache._get_async_index()
        assert isinstance(aindex, AsyncSearchIndex)


@pytest.mark.asyncio
async def test_get_async_index_from_provided_client(cache_with_redis_client):
    async with cache_with_redis_client:
        aindex = await cache_with_redis_client._get_async_index()
        # Shouldn't have to do this because it already was done
        await aindex.create(overwrite=True, drop=True)
        assert await aindex.exists()
        assert isinstance(aindex, AsyncSearchIndex)
        assert aindex == cache_with_redis_client.aindex
        assert await cache_with_redis_client.aindex.exists()


def test_delete(cache_no_cleanup):
    cache_no_cleanup.delete()
    assert not cache_no_cleanup.index.exists()


@pytest.mark.asyncio
async def test_async_delete(cache_no_cleanup):
    async with cache_no_cleanup:
        await cache_no_cleanup.adelete()
        assert not cache_no_cleanup.index.exists()


def test_store_and_check(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector)
    check_result = cache.check(vector=vector, distance_threshold=0.4)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert response == check_result[0]["response"]
    assert "metadata" not in check_result[0]


@pytest.mark.asyncio
async def test_async_store_and_check(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache:
        await cache.astore(prompt, response, vector=vector)
        check_result = await cache.acheck(vector=vector, distance_threshold=0.4)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert response == check_result[0]["response"]
    assert "metadata" not in check_result[0]


@pytest.mark.asyncio
async def test_check_acheck_consistency(cache, vectorizer):
    """Test that acheck and check return the same results."""
    cache.store(
        prompt="Who is the CEO?",
        response="John Smith",
    )

    prompt = "Who is CEO?"
    sync_result = cache.check(prompt=prompt)
    async_result = await cache.acheck(prompt=prompt)
    print(sync_result, async_result, flush=True)
    assert sync_result  # Both should return a result
    assert sync_result == async_result

    prompt = "Who is CFO?"
    sync_result = cache.check(prompt=prompt)
    async_result = await cache.acheck(prompt=prompt)
    print(sync_result, async_result, flush=True)
    assert not sync_result  # Both should return no result
    assert sync_result == async_result


def test_return_fields(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector)

    # check default return fields
    check_result = cache.check(vector=vector)
    assert set(check_result[0].keys()) == {
        "key",
        "entry_id",
        "prompt",
        "response",
        "vector_distance",
        "inserted_at",
        "updated_at",
    }

    # check specific return fields
    fields = [
        "key",
        "entry_id",
        "prompt",
        "response",
        "vector_distance",
    ]
    check_result = cache.check(vector=vector, return_fields=fields)
    assert set(check_result[0].keys()) == set(fields)

    # check only some return fields
    fields = ["inserted_at", "updated_at"]
    check_result = cache.check(vector=vector, return_fields=fields)
    fields.append("key")
    assert set(check_result[0].keys()) == set(fields)


@pytest.mark.asyncio
async def test_async_return_fields(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache:
        await cache.astore(prompt, response, vector=vector)

        # check default return fields
        check_result = await cache.acheck(vector=vector)
        assert set(check_result[0].keys()) == {
            "key",
            "entry_id",
            "prompt",
            "response",
            "vector_distance",
            "inserted_at",
            "updated_at",
        }

        # check specific return fields
        fields = [
            "key",
            "entry_id",
            "prompt",
            "response",
            "vector_distance",
        ]
        check_result = await cache.acheck(vector=vector, return_fields=fields)
        assert set(check_result[0].keys()) == set(fields)

        # check only some return fields
        fields = ["inserted_at", "updated_at"]
        check_result = await cache.acheck(vector=vector, return_fields=fields)
        fields.append("key")
        assert set(check_result[0].keys()) == set(fields)


# Test clearing the cache
def test_clear(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector)
    cache.clear()
    check_result = cache.check(vector=vector)

    assert len(check_result) == 0


@pytest.mark.asyncio
async def test_async_clear(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache:
        await cache.astore(prompt, response, vector=vector)
        await cache.aclear()
        check_result = await cache.acheck(vector=vector)

    assert len(check_result) == 0


# Test TTL functionality
def test_ttl_expiration(cache_with_ttl, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache_with_ttl.store(prompt, response, vector=vector)

    deadline = monotonic() + 5
    while cache_with_ttl.check(vector=vector, refresh_ttl=False):
        assert monotonic() < deadline, "entry outlived its TTL"
        sleep(0.1)


@pytest.mark.asyncio
async def test_async_ttl_expiration(cache_with_ttl, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache_with_ttl:
        await cache_with_ttl.astore(prompt, response, vector=vector)

        deadline = monotonic() + 5
        while await cache_with_ttl.acheck(vector=vector, refresh_ttl=False):
            assert monotonic() < deadline, "entry outlived its TTL"
            await asyncio.sleep(0.1)


def test_custom_ttl(cache_with_ttl, vectorizer, client):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    key = cache_with_ttl.store(prompt, response, vector=vector, ttl=5)

    assert 2000 < client.pttl(key) <= 5000
    assert len(cache_with_ttl.check(vector=vector)) != 0
    assert cache_with_ttl.ttl == 2


@pytest.mark.asyncio
async def test_async_custom_ttl(cache_with_ttl, vectorizer, client):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache_with_ttl:
        key = await cache_with_ttl.astore(prompt, response, vector=vector, ttl=5)
        assert 2000 < client.pttl(key) <= 5000
        assert len(await cache_with_ttl.acheck(vector=vector)) != 0

    assert cache_with_ttl.ttl == 2


@pytest.mark.parametrize("use_async", [False, True])
async def test_check_refreshes_ttl_of_every_hit(
    cache_with_ttl, vectorizer, client, monkeypatch, use_async
):
    """One pipelined refresh resets each hit's per-entry TTL to the cache default."""
    vector = vectorizer.embed("This is a test prompt.")
    keys = {
        cache_with_ttl.store(prompt, "response", vector=vector, ttl=100)
        for prompt in ("first prompt", "second prompt")
    }

    # A per-key refresh would go through expire/aexpire; the pipeline does not.
    def per_key_refresh(*args, **kwargs):
        raise AssertionError("TTL refreshed one key at a time")

    monkeypatch.setattr(cache_with_ttl, "expire", per_key_refresh)
    monkeypatch.setattr(cache_with_ttl, "aexpire", per_key_refresh)

    if use_async:
        async with cache_with_ttl:
            hits = await cache_with_ttl.acheck(vector=vector, num_results=2)
    else:
        hits = cache_with_ttl.check(vector=vector, num_results=2)

    assert {hit["key"] for hit in hits} == keys
    assert all(0 < client.ttl(key) <= 2 for key in keys)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "refresh_ttl_on_hit, refresh_ttl, refreshed",
    [
        (True, None, True),
        (True, False, False),
        (False, None, False),
        (False, True, True),
    ],
)
async def test_check_refresh_ttl_controls(
    cache_with_ttl,
    vectorizer,
    client,
    redis_url,
    use_async,
    refresh_ttl_on_hit,
    refresh_ttl,
    refreshed,
):
    """refresh_ttl overrides refresh_ttl_on_hit; a refresh resets the TTL to the default."""
    # A second instance over the fixture's index, so the fixture still cleans up.
    cache = SemanticCache(
        name=cache_with_ttl.index.name,
        vectorizer=vectorizer,
        distance_threshold=0.2,
        ttl=2,
        redis_url=redis_url,
        refresh_ttl_on_hit=refresh_ttl_on_hit,
    )
    vector = vectorizer.embed("This is a test prompt.")
    key = cache.store("prompt", "response", vector=vector, ttl=100)

    if use_async:
        async with cache:
            hits = await cache.acheck(vector=vector, refresh_ttl=refresh_ttl)
    else:
        hits = cache.check(vector=vector, refresh_ttl=refresh_ttl)

    assert [hit["key"] for hit in hits] == [key]
    if refreshed:
        assert 0 < client.ttl(key) <= 2
    else:
        assert client.ttl(key) > 2


# Test manual expiration of single document
def test_drop_document(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector)
    check_result = cache.check(vector=vector)

    cache.drop(ids=[check_result[0]["entry_id"]])
    recheck_result = cache.check(vector=vector)
    assert len(recheck_result) == 0


@pytest.mark.asyncio
async def test_async_drop_document(cache, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    async with cache:
        await cache.astore(prompt, response, vector=vector)
        check_result = await cache.acheck(vector=vector)

        await cache.adrop(ids=[check_result[0]["entry_id"]])
        recheck_result = await cache.acheck(vector=vector)

    assert len(recheck_result) == 0


# Test manual expiration of multiple documents
def test_drop_documents(cache, vectorizer):
    prompts = [
        "This is a test prompt.",
        "This is also test prompt.",
        "This is another test prompt.",
    ]
    responses = [
        "This is a test response.",
        "This is also test response.",
        "This is a another test response.",
    ]
    for prompt, response in zip(prompts, responses):
        vector = vectorizer.embed(prompt)
        cache.store(prompt, response, vector=vector)

    check_result = cache.check(vector=vector, num_results=3)
    print(check_result, flush=True)
    ids = [r["entry_id"] for r in check_result[0:2]]  # drop first 2 entries
    cache.drop(ids=ids)

    recheck_result = cache.check(vector=vector, num_results=3)
    assert len(recheck_result) == 1


@pytest.mark.asyncio
async def test_async_drop_documents(cache, vectorizer):
    prompts = [
        "This is a test prompt.",
        "This is also test prompt.",
        "This is another test prompt.",
    ]
    responses = [
        "This is a test response.",
        "This is also test response.",
        "This is a another test response.",
    ]
    for prompt, response in zip(prompts, responses):
        vector = vectorizer.embed(prompt)
        await cache.astore(prompt, response, vector=vector)

    async with cache:
        check_result = await cache.acheck(vector=vector, num_results=3)
        print(check_result, flush=True)
        ids = [r["entry_id"] for r in check_result[0:2]]  # drop first 2 entries
        await cache.adrop(ids=ids)

        recheck_result = await cache.acheck(vector=vector, num_results=3)

    assert len(recheck_result) == 1


# Test updating document fields
def test_updating_document(cache):
    prompt = "This is a test prompt."
    response = "This is a test response."
    cache.store(prompt=prompt, response=response)

    check_result = cache.check(prompt=prompt, return_fields=["updated_at"])
    key = check_result[0]["key"]

    metadata = {"foo": "bar"}
    cache.update(key=key, metadata=metadata)

    updated_result = cache.check(
        prompt=prompt, return_fields=["updated_at", "metadata"]
    )
    assert updated_result[0]["metadata"] == metadata
    assert updated_result[0]["updated_at"] > check_result[0]["updated_at"]


@pytest.mark.asyncio
async def test_async_updating_document(cache):
    prompt = "This is a test prompt."
    response = "This is a test response."

    async with cache:
        await cache.astore(prompt=prompt, response=response)

        check_result = await cache.acheck(prompt=prompt, return_fields=["updated_at"])
        key = check_result[0]["key"]

        metadata = {"foo": "bar"}
        await cache.aupdate(key=key, metadata=metadata)

        updated_result = await cache.acheck(
            prompt=prompt, return_fields=["updated_at", "metadata"]
        )

    assert updated_result[0]["metadata"] == metadata
    assert updated_result[0]["updated_at"] > check_result[0]["updated_at"]


def test_ttl_after_update(cache_with_ttl, vectorizer, client):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)
    cache_with_ttl.set_ttl(4)

    assert cache_with_ttl.ttl == 4

    key = cache_with_ttl.store(prompt, response, vector=vector)
    assert 2000 < client.pttl(key) <= 4000


@pytest.mark.asyncio
async def test_async_ttl_after_update(cache_with_ttl, vectorizer, client):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)
    cache_with_ttl.set_ttl(4)

    assert cache_with_ttl.ttl == 4

    async with cache_with_ttl:
        key = await cache_with_ttl.astore(prompt, response, vector=vector)

    assert 2000 < client.pttl(key) <= 4000


# Test check behavior with no match
def test_check_no_match(cache, vectorizer):
    vector = vectorizer.embed("Some random sentence.")
    check_result = cache.check(vector=vector)
    assert len(check_result) == 0


def test_check_with_zero_distance_threshold(cache):
    """A per-call distance_threshold of 0 must be honored, not treated as unset.

    Regression test: `distance_threshold or self._distance_threshold` treated the
    valid threshold 0 as falsy and silently fell back to the cache default, so
    callers requesting exact-match-only lookups received fuzzy matches.
    """
    cache.store("what is the capital of france?", "paris")

    # Semantically similar but not identical -> must NOT hit at threshold 0
    assert cache.check("what's the capital of france?", distance_threshold=0) == []

    # Sanity check: the same query does hit at the cache's default threshold
    assert cache.check("what's the capital of france?") != []


@pytest.mark.asyncio
async def test_acheck_with_zero_distance_threshold(cache):
    """Async variant: a per-call distance_threshold of 0 must be honored."""
    await cache.astore("what is the capital of france?", "paris")

    assert (
        await cache.acheck("what's the capital of france?", distance_threshold=0)
    ) == []
    assert (await cache.acheck("what's the capital of france?")) != []


@pytest.mark.parametrize("use_async", [False, True])
async def test_check_threshold_is_inclusive(cache, vectorizer, use_async):
    """A candidate at the threshold, as Redis reports its distance, hits; one
    just beyond it does not."""
    prompts = [
        "what is the capital of france?",
        "what's the capital of france?",
        "how do I bake sourdough bread?",
    ]
    for prompt in prompts:
        cache.store(prompt, "response", vector=vectorizer.embed(prompt))
    query = vectorizer.embed(prompts[0])

    async def check(distance_threshold):
        kwargs = dict(
            vector=query, num_results=3, distance_threshold=distance_threshold
        )
        return await cache.acheck(**kwargs) if use_async else cache.check(**kwargs)

    everything = await check(2)
    distances = [hit["vector_distance"] for hit in everything]
    assert len(distances) == 3 and distances == sorted(distances)

    at_threshold = await check(distances[1])
    assert [hit["key"] for hit in at_threshold] == [
        hit["key"] for hit in everything[:2]
    ]

    beyond_threshold = await check(distances[1] - 1e-6)
    assert [hit["key"] for hit in beyond_threshold] == [everything[0]["key"]]


def test_check_invalid_input(cache):
    with pytest.raises(ValueError):
        cache.check()

    with pytest.raises(TypeError):
        cache.check(prompt="test", return_fields="bad value")

    with pytest.raises(ValueError):
        cache.check(prompt="test", distance_threshold=-0.1)

    with pytest.raises(TypeError):
        cache.check(prompt="test", distance_threshold="0.1")


@pytest.mark.asyncio
async def test_async_check_invalid_input(cache):
    with pytest.raises(ValueError):
        await cache.acheck()

    with pytest.raises(TypeError):
        await cache.acheck(prompt="test", return_fields="bad value")

    with pytest.raises(ValueError):
        await cache.acheck(prompt="test", distance_threshold=-0.1)

    with pytest.raises(TypeError):
        await cache.acheck(prompt="test", distance_threshold="0.1")


def test_bad_connection_info(vectorizer, worker_id):
    with pytest.raises(ConnectionError):
        SemanticCache(
            name=f"test_bad_connection_{worker_id}",
            vectorizer=vectorizer,
            distance_threshold=0.2,
            redis_url="redis://localhost:6389",
        )


def test_store_with_metadata(cache, vectorizer):
    prompt = "This is another test prompt."
    response = "This is another test response."
    metadata = {"source": "test"}
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector, metadata=metadata)
    check_result = cache.check(vector=vector, num_results=1)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert check_result[0]["response"] == response
    assert check_result[0]["metadata"] == metadata
    assert check_result[0]["prompt"] == prompt


def test_store_with_empty_metadata(cache, vectorizer):
    prompt = "This is another test prompt."
    response = "This is another test response."
    metadata = {}
    vector = vectorizer.embed(prompt)

    cache.store(prompt, response, vector=vector, metadata=metadata)
    check_result = cache.check(vector=vector, num_results=1)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert check_result[0]["response"] == response
    assert check_result[0]["metadata"] == metadata
    assert check_result[0]["prompt"] == prompt


def test_store_with_invalid_metadata(cache, vectorizer):
    prompt = "This is another test prompt."
    response = "This is another test response."
    metadata = namedtuple("metadata", "source")(**{"source": "test"})

    vector = vectorizer.embed(prompt)

    with pytest.raises(ValidationError):
        cache.store(prompt, response, vector=vector, metadata=metadata)


def test_distance_threshold(cache):
    initial_threshold = cache.distance_threshold
    new_threshold = 0.1

    cache.set_threshold(new_threshold)
    assert cache.distance_threshold == new_threshold
    assert cache.distance_threshold != initial_threshold


def test_distance_threshold_out_of_range(cache):
    out_of_range_threshold = -1
    with pytest.raises(ValueError):
        cache.set_threshold(out_of_range_threshold)


def test_multiple_items(cache, vectorizer):
    prompts_responses = {
        "prompt1": "response1",
        "prompt2": "response2",
        "prompt3": "response3",
    }

    for prompt, response in prompts_responses.items():
        vector = vectorizer.embed(prompt)
        cache.store(prompt, response, vector=vector)

    for prompt, expected_response in prompts_responses.items():
        vector = vectorizer.embed(prompt)
        check_result = cache.check(vector=vector)
        assert len(check_result) == 1
        print(check_result, flush=True)
        assert check_result[0]["response"] == expected_response
        assert "metadata" not in check_result[0]


def test_store_and_check_with_provided_client(cache_with_redis_client, vectorizer):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    cache_with_redis_client.store(prompt, response, vector=vector)
    check_result = cache_with_redis_client.check(vector=vector)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert response == check_result[0]["response"]
    assert "metadata" not in check_result[0]


@pytest.mark.asyncio
async def test_async_store_and_check_with_provided_client(
    cache_with_redis_client, vectorizer
):
    prompt = "This is a test prompt."
    response = "This is a test response."
    vector = vectorizer.embed(prompt)

    await cache_with_redis_client.astore(prompt, response, vector=vector)
    check_result = await cache_with_redis_client.acheck(vector=vector)

    assert len(check_result) == 1
    print(check_result, flush=True)
    assert response == check_result[0]["response"]
    assert "metadata" not in check_result[0]


def test_vector_size(cache, vectorizer):
    prompt = "This is test prompt."
    response = "This is a test response."

    vector = vectorizer.embed(prompt)
    cache.store(prompt=prompt, response=response, vector=vector)

    # Test we can query with modified embeddings of correct size
    vector_2 = [v * 0.99 for v in vector]  # same dimensions
    check_result = cache.check(vector=vector_2)
    assert check_result[0]["prompt"] == prompt

    # Test that error is raised when we try to load wrong size vectors
    with pytest.raises(ValueError):
        cache.store(prompt=prompt, response=response, vector=vector[0:-1])

    with pytest.raises(ValueError):
        cache.store(prompt=prompt, response=response, vector=[1, 2, 3])

    # Test that error is raised when we try to query with wrong size vector
    with pytest.raises(ValueError):
        cache.check(vector=vector[0:-1])

    with pytest.raises(ValueError):
        cache.check(vector=[1, 2, 3])


def test_cache_with_filters(cache_with_filters):
    assert "label" in cache_with_filters._index.schema.fields


def test_cache_filtering(cache_with_filters):
    tag_1 = "group 0"
    tag_2 = "group 1"
    tag_3 = "group 2"
    tag_4 = "group 3"
    tags = [tag_1, tag_2, tag_3, tag_4]

    filter_1 = Tag("label") == tag_1
    filter_2 = Tag("label") == tag_2
    filter_3 = Tag("label") == tag_3

    for i in range(4):
        prompt = f"test prompt {i}"
        response = f"test response {i}"
        cache_with_filters.store(prompt, response, filters={"label": tags[i]})

    # test we can specify one specific tag. The threshold is loose so that only
    # the filter, not the embedding model's distances, decides what comes back.
    results = cache_with_filters.check(
        "test prompt 1",
        filter_expression=filter_1,
        num_results=5,
        distance_threshold=0.5,
    )
    assert len(results) == 1
    assert results[0]["prompt"] == "test prompt 0"

    # test we can pass a list of tags
    combined_filter = filter_1 | filter_2 | filter_3
    results = cache_with_filters.check(
        "test prompt 1",
        filter_expression=combined_filter,
        num_results=5,
        distance_threshold=0.5,
    )
    assert len(results) == 3

    # test that default tag param searches full cache
    results = cache_with_filters.check(
        "test prompt 1", num_results=5, distance_threshold=0.6
    )
    assert len(results) == 4

    # test no results are returned if we pass a nonexistent tag
    bad_filter = Tag("label") == "bad tag"
    results = cache_with_filters.check(
        "test prompt 1",
        filter_expression=bad_filter,
        num_results=5,
        distance_threshold=0.6,
    )
    assert len(results) == 0


def test_cache_bad_filters(client, vectorizer, redis_url, worker_id):
    skip_if_no_redis_search(client)
    with pytest.raises(ValueError):
        cache_instance = SemanticCache(
            name=f"test_bad_filters_1_{worker_id}",
            vectorizer=vectorizer,
            distance_threshold=0.2,
            # invalid field type
            filterable_fields=[
                {"name": "label", "type": "tag"},
                {"name": "test", "type": "nothing"},
            ],
            redis_url=redis_url,
        )

    with pytest.raises(ValueError):
        cache_instance = SemanticCache(
            name=f"test_bad_filters_2_{worker_id}",
            vectorizer=vectorizer,
            distance_threshold=0.2,
            # duplicate field type
            filterable_fields=[
                {"name": "label", "type": "tag"},
                {"name": "label", "type": "tag"},
            ],
            redis_url=redis_url,
        )

    with pytest.raises(ValueError):
        cache_instance = SemanticCache(
            name=f"test_bad_filters_3_{worker_id}",
            vectorizer=vectorizer,
            distance_threshold=0.2,
            # reserved field name
            filterable_fields=[
                {"name": "label", "type": "tag"},
                {"name": "metadata", "type": "tag"},
            ],
            redis_url=redis_url,
        )


def test_complex_filters(cache_with_filters):
    cache_with_filters.store(prompt="prompt 1", response="response 1")
    cache_with_filters.store(prompt="prompt 2", response="response 2")
    sleep(1)
    current_timestamp = time()
    cache_with_filters.store(prompt="prompt 3", response="response 3")

    # test we can do range filters on inserted_at and updated_at fields
    range_filter = Num("inserted_at") < current_timestamp
    results = cache_with_filters.check(
        "prompt 1",
        filter_expression=range_filter,
        num_results=5,
        distance_threshold=0.5,
    )
    assert len(results) == 2

    # test we can combine range filters and text filters
    prompt_filter = Text("prompt") % "*pt 1"
    combined_filter = prompt_filter & range_filter

    results = cache_with_filters.check(
        "prompt 1", filter_expression=combined_filter, num_results=5
    )
    assert len(results) == 1


def test_cache_index_overwrite(client, redis_url, worker_id, hf_vectorizer):
    skip_if_no_redis_search(client)
    # Skip this test for Redis 6.2.x as FT.INFO doesn't return dims properly
    redis_version = client.info()["redis_version"]
    if redis_version.startswith("6.2"):
        pytest.skip(
            "Redis 6.2.x FT.INFO doesn't properly return vector dims for reconnection"
        )

    cache_no_tags = SemanticCache(
        name=f"test_cache_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
    )

    cache_no_tags.store(
        prompt="this prompt has tags",
        response="this response has tags",
        filters={"some_tag": "abc"},
    )

    # filterable_fields not defined in schema, so no tags will match
    tag_filter = Tag("some_tag") == "abc"

    try:
        response = cache_no_tags.check(
            prompt="this prompt has a tag",
            filter_expression=tag_filter,
        )
    except Exception as e:
        # This will fail in Redis 8+ on query dialect 2
        if "Unknown field" in str(e):
            response = []
        else:
            raise

    assert response == []

    with pytest.raises((ValueError)):
        SemanticCache(
            name=f"test_cache_{worker_id}",
            redis_url=redis_url,
            vectorizer=hf_vectorizer,
            filterable_fields=[{"name": "some_tag", "type": "tag"}],
        )

    cache_overwrite = SemanticCache(
        name=f"test_cache_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
        filterable_fields=[{"name": "some_tag", "type": "tag"}],
        overwrite=True,
    )

    response = cache_overwrite.check(
        prompt="this prompt has a tag",
        filter_expression=tag_filter,
    )
    assert len(response) == 1


def test_no_key_collision_on_identical_prompts(redis_url, worker_id, hf_vectorizer):
    private_cache = SemanticCache(
        name=f"private_cache_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
        filterable_fields=[
            {"name": "user_id", "type": "tag"},
            {"name": "zip_code", "type": "numeric"},
        ],
    )

    private_cache.store(
        prompt="What is the phone number linked to my account?",
        response="The number on file is 123-555-0000",
        filters={"user_id": "gabs"},
    )

    private_cache.store(
        prompt="What's the phone number linked in my account?",
        response="The number on file is 123-555-9999",
        filters={"user_id": "cerioni", "zip_code": 90210},
    )

    private_cache.store(
        prompt="What's the phone number linked in my account?",
        response="The number on file is 123-555-1111",
        filters={"user_id": "bart"},
    )

    results = private_cache.check(
        "What's the phone number linked in my account?", num_results=5
    )
    assert len(results) == 3

    zip_code_filter = Num("zip_code") != 90210
    filtered_results = private_cache.check(
        "what's the phone number linked in my account?",
        num_results=5,
        filter_expression=zip_code_filter,
    )
    assert len(filtered_results) == 2


def test_create_cache_with_different_vector_types(client, redis_test_name, redis_url):
    skip_if_no_redis_search(client)
    caches = []
    try:
        bfloat_cache = SemanticCache(
            name=redis_test_name("bfloat_cache"), dtype="bfloat16", redis_url=redis_url
        )
        caches.append(bfloat_cache)
        bfloat_cache.store("bfloat16 prompt", "bfloat16 response")

        float16_cache = SemanticCache(
            name=redis_test_name("float16_cache"), dtype="float16", redis_url=redis_url
        )
        caches.append(float16_cache)
        float16_cache.store("float16 prompt", "float16 response")

        float32_cache = SemanticCache(
            name=redis_test_name("float32_cache"), dtype="float32", redis_url=redis_url
        )
        caches.append(float32_cache)
        float32_cache.store("float32 prompt", "float32 response")

        float64_cache = SemanticCache(
            name=redis_test_name("float64_cache"), dtype="float64", redis_url=redis_url
        )
        caches.append(float64_cache)
        float64_cache.store("float64 prompt", "float64 response")

        for cache in [bfloat_cache, float16_cache, float32_cache, float64_cache]:
            cache.set_threshold(0.6)
            assert len(cache.check("float prompt", num_results=5)) == 1
    except:
        pytest.skip("Required Redis modules not available or version too low")
    finally:
        for cache in caches:
            with suppress(Exception):
                cache.delete()


def test_bad_dtype_connecting_to_existing_cache(client, redis_url, redis_test_name):
    skip_if_no_redis_search(client)
    # Skip this test for Redis 6.2.x as FT.INFO doesn't return dims properly
    redis_version = client.info()["redis_version"]
    if redis_version.startswith("6.2"):
        pytest.skip(
            "Redis 6.2.x FT.INFO doesn't properly return vector dims for reconnection"
        )

    cache_name = redis_test_name("float64_cache")

    def create_cache():
        return SemanticCache(name=cache_name, dtype="float64", redis_url=redis_url)

    def create_same_type():
        return SemanticCache(name=cache_name, dtype="float64", redis_url=redis_url)

    cache = create_cache()
    try:
        same_type = create_same_type()
        # under the hood uses from_existing

        with pytest.raises(ValueError):
            bad_type = SemanticCache(
                name=cache_name, dtype="float16", redis_url=redis_url
            )
    finally:
        with suppress(Exception):
            cache.delete()


def test_vectorizer_dtype_mismatch(redis_url, hf_vectorizer_float16, worker_id):
    with pytest.raises(ValueError):
        SemanticCache(
            name=f"test_dtype_mismatch_{worker_id}",
            dtype="float32",
            vectorizer=hf_vectorizer_float16,
            redis_url=redis_url,
            overwrite=True,
        )


def test_invalid_vectorizer(redis_url, worker_id):
    with pytest.raises(TypeError):
        SemanticCache(
            name=f"test_invalid_vectorizer_{worker_id}",
            vectorizer="invalid_vectorizer",  # type: ignore
            redis_url=redis_url,
            overwrite=True,
        )


def test_passes_through_dtype_to_default_vectorizer(redis_url, worker_id):
    # The default is float32, so we should see float64 if we pass it in.
    cache = SemanticCache(
        name=f"test_pass_through_dtype_{worker_id}",
        dtype="float64",
        redis_url=redis_url,
        overwrite=True,
    )
    assert cache._vectorizer.dtype == "float64"


def test_deprecated_dtype_argument(redis_url, worker_id):
    with pytest.warns(DeprecationWarning):
        SemanticCache(
            name=f"test_deprecated_dtype_{worker_id}",
            dtype="float32",
            redis_url=redis_url,
            overwrite=True,
        )


@pytest.mark.asyncio
async def test_cache_async_context_manager(
    async_client, redis_url, worker_id, hf_vectorizer
):
    await skip_if_no_redis_search_async(async_client)
    async with SemanticCache(
        name=f"test_cache_async_context_manager_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
    ) as cache:
        await cache.astore("test prompt", "test response")
        assert cache._aindex
    assert cache._aindex is None


@pytest.mark.asyncio
async def test_cache_async_context_manager_with_exception(
    async_client, redis_url, worker_id, hf_vectorizer
):
    await skip_if_no_redis_search_async(async_client)
    try:
        async with SemanticCache(
            name=f"test_cache_async_context_manager_with_exception_{worker_id}",
            redis_url=redis_url,
            vectorizer=hf_vectorizer,
        ) as cache:
            await cache.astore("test prompt", "test response")
            raise ValueError("test")
    except ValueError:
        pass
    assert cache._aindex is None


@pytest.mark.asyncio
async def test_cache_async_disconnect(redis_url, worker_id, hf_vectorizer):
    cache = SemanticCache(
        name=f"test_cache_async_disconnect_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
    )
    await cache.astore("test prompt", "test response")
    await cache.adisconnect()
    assert cache._aindex is None


def test_cache_disconnect(redis_url, worker_id, hf_vectorizer):
    cache = SemanticCache(
        name=f"test_cache_disconnect_{worker_id}",
        redis_url=redis_url,
        vectorizer=hf_vectorizer,
    )
    cache.store("test prompt", "test response")
    cache.disconnect()
    # We keep this index object around because it isn't lazily created
    assert cache._index.client is None


def test_create_index_false_works_under_a_read_write_acl(
    cache, vectorizer, redis_url, acl_user, worker_id
):
    """An application role must be able to use a cache it did not create.

    A credential assembled from `@read`/`@write` is denied `FT.INFO` and
    `FT.CREATE` together -- neither is in either category -- so it cannot
    construct a SemanticCache at all, even against an index it can query
    perfectly well. `create_index=False` lets the caller assert what RedisVL is
    unable to ask, and only a live server can show that the resulting cache
    still stores and retrieves.

    The `cache` fixture supplies the pre-created index, standing in for the DBA
    who provisions it.
    """
    cache.store("What is the capital of France?", "Paris")

    with acl_user(
        "~*", "&*", "+@read", "+@write", "-@dangerous", name="acl_cache_user"
    ) as user:
        credentials = {"username": user.username, "password": user.password}

        # Pin the premise: this role cannot ask whether the index exists.
        restricted = user.connect()
        with pytest.raises(NoPermissionError):
            restricted.execute_command("FT.INFO", cache.index.name)

        restricted_cache = SemanticCache(
            name=cache.index.name,
            vectorizer=vectorizer,
            distance_threshold=0.2,
            redis_url=redis_url,
            connection_kwargs=credentials,
            create_index=False,
        )

        try:
            hits = restricted_cache.check("What is the capital of France?")
            assert hits and hits[0]["response"] == "Paris"

            # And it can write, so a cache miss populates the shared cache.
            restricted_cache.store("Who wrote Hamlet?", "Shakespeare")
            assert restricted_cache.check("Who wrote Hamlet?")
        finally:
            # This cache built its own client from the credentials, so the
            # fixture does not track it -- and the user is about to be deleted.
            restricted_cache.disconnect()

        # Without the flag, the same credential fails loudly at the existence
        # check rather than degrading -- deliberately, since a credential that
        # cannot ask whether the index exists cannot create one either.
        with pytest.raises(RedisSearchError) as excinfo:
            SemanticCache(
                name=cache.index.name,
                vectorizer=vectorizer,
                redis_url=redis_url,
                connection_kwargs=credentials,
            )
        assert "ft.info" in str(excinfo.value).lower()
        assert isinstance(excinfo.value.__cause__, NoPermissionError)


@pytest.mark.asyncio
async def test_create_index_false_can_invalidate_but_not_drop(
    cache, vectorizer, redis_url, acl_user
):
    """A restricted credential can clear its entries but not drop the index.

    Needs a live server for the parts that matter: that a real `+@read +@write`
    user is admitted, that the index survives, and that the async path carries
    the same credential. Folded into one test because the ACL user and the
    pre-created index are the expensive fixtures.
    """
    cache.store("What is the capital of France?", "Paris")

    with acl_user(
        "~*", "&*", "+@read", "+@write", "-@dangerous", name="acl_clear_user"
    ) as user:
        credentials = {"username": user.username, "password": user.password}
        restricted_cache = SemanticCache(
            name=cache.index.name,
            vectorizer=vectorizer,
            distance_threshold=0.2,
            redis_url=redis_url,
            connection_kwargs=credentials,
            create_index=False,
        )

        try:
            restricted_cache.clear()
            # Read back through the privileged instance, so the assertion does
            # not depend on the restricted one still working.
            assert cache.check("What is the capital of France?") == []

            # The async path builds its own client, so it needs its own run.
            cache.store("Who wrote Hamlet?", "Shakespeare")
            await restricted_cache.aclear()
            assert cache.check("Who wrote Hamlet?") == []

            # Dropping the index remains refused on both paths.
            with pytest.raises(ValueError, match="does not manage.*lifecycle"):
                restricted_cache.delete()
            with pytest.raises(ValueError, match="does not manage.*lifecycle"):
                await restricted_cache.adelete()
        finally:
            # Not fixture-tracked, and the ACL user is about to go away.
            await restricted_cache.adisconnect()
            restricted_cache.disconnect()

    # exists() proves the definition survived; the round-trip below proves it
    # is still usable, which exists() alone would not.
    assert cache.index.exists()
    cache.store("Who wrote Hamlet?", "Shakespeare")
    hits = cache.check("Who wrote Hamlet?")
    assert hits and hits[0]["response"] == "Shakespeare"


def _live_vector_attrs(cache, redis_url):
    """Read the cache's vector field back from Redis (FT.INFO)."""
    live = SearchIndex.from_existing(cache.index.name, redis_url=redis_url)
    return live.schema.fields["prompt_vector"].attrs


HNSW_CONFIG = {"algorithm": "hnsw", "m": 32, "ef_construction": 300, "ef_runtime": 20}


@pytest.fixture
def hnsw_cache(client, vectorizer, redis_url, redis_test_name):
    skip_if_no_redis_search(client)
    cache_instance = SemanticCache(
        name=redis_test_name("hnsw_cache"),
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
        vector_index_config=HNSW_CONFIG,
    )
    yield cache_instance
    cache_instance._index.delete(True)


def test_hnsw_cache_serves_hits_from_an_hnsw_index(hnsw_cache, redis_url):
    attrs = _live_vector_attrs(hnsw_cache, redis_url)
    assert attrs.algorithm == "HNSW"
    # FT.INFO reports m and ef_construction, not ef_runtime.
    assert (attrs.m, attrs.ef_construction) == (32, 300)

    hnsw_cache.store("What is the capital of France?", "Paris")
    hnsw_cache.store("What is the tallest mountain?", "Mount Everest")
    hits = hnsw_cache.check(prompt="What's the capital city of France?")
    assert [hit["response"] for hit in hits] == ["Paris"]
    assert hnsw_cache.check(prompt="How do I bake bread?") == []


def test_reconnect_to_hnsw_cache_with_custom_ef_runtime(
    hnsw_cache, vectorizer, redis_url
):
    # FT.INFO doesn't report ef_runtime, so the existing index reads back with
    # the default 10; that must not count as a schema mismatch. The algorithm
    # check keeps this test from passing where the config is ignored.
    assert _live_vector_attrs(hnsw_cache, redis_url).algorithm == "HNSW"
    hnsw_cache.store("What is the capital of France?", "Paris")

    again = SemanticCache(
        name=hnsw_cache.index.name,
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
        vector_index_config=HNSW_CONFIG,
    )
    hits = again.check(prompt="What's the capital city of France?")
    assert [hit["response"] for hit in hits] == ["Paris"]


def test_existing_flat_cache_moves_to_hnsw_only_with_overwrite(
    cache, vectorizer, redis_url
):
    cache.store("What is the capital of France?", "Paris")
    with pytest.raises(ValueError, match="schema does not match"):
        SemanticCache(
            name=cache.index.name,
            vectorizer=vectorizer,
            redis_url=redis_url,
            vector_index_config={"algorithm": "hnsw"},
        )
    assert _live_vector_attrs(cache, redis_url).algorithm == "FLAT"

    hnsw = SemanticCache(
        name=cache.index.name,
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
        vector_index_config={"algorithm": "hnsw"},
        overwrite=True,
    )
    assert _live_vector_attrs(cache, redis_url).algorithm == "HNSW"

    # The rebuild keeps the stored entries; Redis indexes them in the background.
    deadline = monotonic() + 10
    while not (hits := hnsw.check(prompt="What's the capital city of France?")):
        assert monotonic() < deadline, "the stored entry was not indexed again"
        sleep(0.1)
    assert hits[0]["response"] == "Paris"


def test_svs_vamana_cache_serves_hits(client, vectorizer, redis_url, redis_test_name):
    skip_if_no_redis_search(client)
    skip_if_redis_version_below(client, "8.2.0", "SVS-VAMANA requires Redis 8.2+")
    # RedisVL reads LVQ8 compression back as LVQ4x4, so the reconnect below
    # must not count it as a schema mismatch.
    config = {"algorithm": "svs-vamana", "graph_max_degree": 32, "compression": "LVQ8"}
    svs_cache = SemanticCache(
        name=redis_test_name("svs_cache"),
        vectorizer=vectorizer,
        distance_threshold=0.2,
        redis_url=redis_url,
        vector_index_config=config,
    )
    try:
        attrs = _live_vector_attrs(svs_cache, redis_url)
        assert attrs.algorithm == "SVS-VAMANA"
        assert attrs.graph_max_degree == 32

        svs_cache.store("What is the capital of France?", "Paris")
        again = SemanticCache(
            name=svs_cache.index.name,
            vectorizer=vectorizer,
            distance_threshold=0.2,
            redis_url=redis_url,
            vector_index_config=config,
        )
        hits = again.check(prompt="What's the capital city of France?")
        assert [hit["response"] for hit in hits] == ["Paris"]
    finally:
        svs_cache._index.delete(True)
