"""Async APIs must parse query replies off the event loop.

Result parsing (redis-py's ``_parse_results`` and redisvl's ``process_results`` /
``to_search_result`` / aggregate and hybrid conversions) is synchronous,
CPU-bound Python. When it runs on the event loop thread it stalls every other
task for the duration of the parse, which grows with the number of returned
documents and with the size of any vector payload they carry.

These tests drive the real async code paths with canned replies and record the
thread the parse ran on.
"""

import asyncio
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace

from redis.commands.search.result import Result

import redisvl.index.index as index_module
import redisvl.redis.utils as redis_utils
from redisvl.index import AsyncSearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema


def _schema() -> IndexSchema:
    return IndexSchema.from_dict(
        {
            "index": {
                "name": "offload_test",
                "prefix": "offload_test",
                "storage_type": "hash",
            },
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


def _query() -> VectorQuery:
    return VectorQuery(
        vector=[0.1, 0.1, 0.5, 0.15],
        vector_field_name="user_embedding",
        return_fields=["brand"],
    )


def _reply() -> Result:
    return Result(
        [
            2,
            "offload_test:1",
            ["vector_distance", "0.1", "brand", "Nike"],
            "offload_test:2",
            ["vector_distance", "0.2", "brand", "Adidas"],
        ],
        True,
    )


@dataclass
class _ThreadLog:
    """Threads a parse callback ran on."""

    threads: list[threading.Thread] = field(default_factory=list)

    def record(self) -> None:
        self.threads.append(threading.current_thread())

    def offsets(self) -> list[int]:
        main_ident = threading.main_thread().ident
        return [t.ident for t in self.threads if t.ident != main_ident]


class _FakePipeline:
    """Async pipeline returning canned raw replies."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    def execute_command(self, *args, **kwargs) -> None:
        return None

    async def execute(self):
        return [["raw-reply-1"], ["raw-reply-2"]]


class _FakeSearch:
    """Minimal ``AsyncSearch`` stand-in."""

    def __init__(self, log: _ThreadLog) -> None:
        self.log = log
        self.client = _FakeRedisClient()

    def _mk_query_args(self, query, query_params=None):
        return ["PREFIX", "0", "LIMIT", "0", "10"], "built-query"

    async def search(self, query, query_params=None):
        # Base implementation parses here, synchronously, on the loop thread.
        self.log.record()
        return _reply()

    async def execute_command(self, *args, **kwargs):
        return ["raw-reply"]

    async def hybrid_search(self, **kwargs):
        return SimpleNamespace(results=[])

    def _parse_results(self, command, response, query=None, duration=0):
        self.log.record()
        return _reply()


class _FakeRedisClient:
    """Minimal redis-py async client."""

    def __init__(self, search: _FakeSearch | None = None) -> None:
        self._search = search

    def ft(self, name):
        return self._search

    def pipeline(self, transaction=False):
        return _FakePipeline()

    def get_default_node(self) -> object:
        return object()


def _index_with_client(index: AsyncSearchIndex, client: _FakeRedisClient) -> None:
    async def fake_get_client():
        return client

    index._get_client = fake_get_client  # type: ignore[method-assign]


def test_async_query_parses_results_off_the_event_loop(monkeypatch):
    log = _ThreadLog()

    def recording_process_results(results, query=None, schema=None):
        log.record()
        return [{"id": "offload_test:1"}, {"id": "offload_test:2"}]

    monkeypatch.setattr(index_module, "process_results", recording_process_results)

    index = AsyncSearchIndex(_schema())

    async def fake_search(*args, **kwargs):
        return _reply()

    index.search = fake_search  # type: ignore[method-assign]

    results = asyncio.run(index.query(_query()))

    assert [doc["id"] for doc in results] == ["offload_test:1", "offload_test:2"]
    assert len(log.threads) == 1
    assert log.offsets(), "process_results ran on the event loop thread"


def test_async_batch_query_parses_results_off_the_event_loop(monkeypatch):
    """Only the ``process_results`` step of ``batch_query`` is under test here.

    The heavier per-document parse lives in ``batch_search`` and is covered by
    ``test_async_batch_search_parses_replies_off_the_event_loop``.
    """
    log = _ThreadLog()

    def recording_process_results(results, query=None, schema=None):
        log.record()
        return [{"id": f"batch:{len(log.threads)}"}]

    monkeypatch.setattr(index_module, "process_results", recording_process_results)

    index = AsyncSearchIndex(_schema())

    async def fake_batch_search(queries, batch_size=10):
        return [_reply(), _reply()]

    index.batch_search = fake_batch_search  # type: ignore[method-assign]

    parsed = asyncio.run(index.batch_query([_query(), _query()]))

    assert [docs[0]["id"] for docs in parsed] == ["batch:1", "batch:2"]
    assert len(log.threads) == 2
    assert log.offsets(), "process_results ran on the event loop thread"


def test_async_batch_search_parses_replies_off_the_event_loop(monkeypatch):
    log = _ThreadLog()

    def recording_parse(search, result, query, duration):
        log.record()
        return f"parsed-{len(log.threads)}"

    monkeypatch.setattr(index_module, "_parse_batch_search_result", recording_parse)

    index = AsyncSearchIndex(_schema())
    _index_with_client(index, _FakeRedisClient(_FakeSearch(log)))

    results = asyncio.run(index.batch_search([_query(), _query()]))

    assert results == ["parsed-1", "parsed-2"]
    assert len(log.threads) == 2
    assert log.offsets(), "_parse_results ran on the event loop thread"


def test_async_search_parses_reply_off_the_event_loop(monkeypatch):
    log = _ThreadLog()
    search = _FakeSearch(log)
    index = AsyncSearchIndex(_schema())
    _index_with_client(index, _FakeRedisClient(search))

    result = asyncio.run(index.search(_query()))

    assert isinstance(result, Result)
    assert len(log.threads) == 1
    assert log.offsets(), "_parse_results ran on the event loop thread"


def test_async_aggregate_parses_results_off_the_event_loop(monkeypatch):
    log = _ThreadLog()

    def recording_process_aggregate_results(results, query=None, storage_type=None):
        log.record()
        return []

    monkeypatch.setattr(
        index_module, "process_aggregate_results", recording_process_aggregate_results
    )

    index = AsyncSearchIndex(_schema())

    async def fake_aggregate(*args, **kwargs):
        return SimpleNamespace(rows=[], total=0)

    index.aggregate = fake_aggregate  # type: ignore[method-assign]

    aggregation_query = SimpleNamespace(params={})
    asyncio.run(index._aggregate(aggregation_query))

    assert len(log.threads) == 1
    assert log.offsets(), "process_aggregate_results ran on the event loop thread"


def test_async_hybrid_search_parses_results_off_the_event_loop(monkeypatch):
    log = _ThreadLog()

    def recording_to_hybrid_result(results, query):
        log.record()
        return SimpleNamespace(results=[])

    monkeypatch.setattr(index_module, "to_hybrid_result", recording_to_hybrid_result)

    index = AsyncSearchIndex(_schema())
    _index_with_client(index, _FakeRedisClient(_FakeSearch(log)))
    index._validate_hybrid_query = lambda query: None  # type: ignore[method-assign]

    hybrid_query = SimpleNamespace(
        query="hello",
        combination_method=None,
        postprocessing_config=SimpleNamespace(build_args=lambda: {}),
        params=None,
    )
    asyncio.run(index._hybrid_search(hybrid_query))

    assert len(log.threads) == 1
    assert log.offsets(), "to_hybrid_result ran on the event loop thread"


def test_async_cluster_search_parses_reply_off_the_event_loop(monkeypatch):
    log = _ThreadLog()
    client = _FakeSearch(log)

    monkeypatch.setattr(
        redis_utils, "get_protocol_version", lambda client: "2", raising=True
    )

    result = asyncio.run(redis_utils.async_cluster_search(client, "PREFIX *"))

    assert isinstance(result, Result)
    assert len(log.threads) == 1
    assert log.offsets(), "_parse_results ran on the event loop thread"
