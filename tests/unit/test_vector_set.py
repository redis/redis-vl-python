"""Unit tests for vector set support: schema, filter translation, query and
reply parsing. None of these touch Redis."""

import datetime
import json
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from redisvl.exceptions import RedisVLError
from redisvl.index import AsyncVectorSet, VectorSet
from redisvl.index.vector_set import BaseVectorSet
from redisvl.query import VectorSetQuery
from redisvl.query.filter import Geo, GeoRadius, Num, Tag, Text, Timestamp
from redisvl.query.vector_set import to_vector_set_filter
from redisvl.schema import VectorSetQuantization, VectorSetSchema

# -- schema -----------------------------------------------------------------


def test_schema_defaults_and_vadd_options():
    schema = VectorSetSchema(name="vs", dims=4)
    assert schema.quantization == VectorSetQuantization.Q8
    assert schema.vadd_options() == ([], ["Q8"])


def test_schema_full_vadd_options_place_reduce_before_the_vector():
    schema = VectorSetSchema(
        name="vs",
        dims=8,
        quantization="NOQUANT",
        reduce=4,
        m=32,
        ef_construction=400,
        cas=True,
    )
    assert schema.vadd_options() == (
        ["REDUCE", 4],
        ["CAS", "NOQUANT", "EF", 400, "M", 32],
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "vs", "dims": 0},
        {"name": "", "dims": 4},
        {"name": "vs", "dims": 4, "reduce": 4},
        {"name": "vs", "dims": 4, "quantization": "int4"},
        {"name": "vs", "dims": 4, "unknown": 1},
    ],
)
def test_schema_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        VectorSetSchema.from_dict(bad)


def test_schema_yaml_round_trip(tmp_path):
    path = tmp_path / "vs.yaml"
    schema = VectorSetSchema(name="vs", dims=8, quantization="bin", reduce=4)
    schema.to_yaml(str(path))
    assert VectorSetSchema.from_yaml(str(path)) == schema
    assert schema.to_dict() == {
        "name": "vs",
        "dims": 8,
        "quantization": "bin",
        "reduce": 4,
        "cas": False,
    }


def test_schema_from_vinfo_recovers_reduce_and_quantization():
    info = {
        "quant-type": "f32",
        "hnsw-m": 16,
        "vector-dim": 2,
        "projection-input-dim": 4,
    }
    schema = VectorSetSchema._from_vinfo("vs", info)
    assert (schema.dims, schema.reduce, schema.quantization, schema.m) == (
        4,
        2,
        VectorSetQuantization.NOQUANT,
        16,
    )


# -- filter translation -------------------------------------------------------


@pytest.mark.parametrize(
    "expr, expected",
    [
        (Tag("genre") == "jazz", '(.genre == "jazz")'),
        (Tag("genre") == ["jazz", "blues"], '(.genre in ["jazz", "blues"])'),
        (Tag("genre") != "jazz", 'not (.genre == "jazz")'),
        (Text("title") == "Kind of Blue", '(.title == "Kind of Blue")'),
        (Text("title") != "x", 'not (.title == "x")'),
        (Num("year") == 1959, "(.year == 1959)"),
        (Num("year") != 1959, "(.year != 1959)"),
        (Num("year") > 1959, "(.year > 1959)"),
        (Num("year") < 1959, "(.year < 1959)"),
        (Num("year") >= 1959, "(.year >= 1959)"),
        (Num("year") <= 1959, "(.year <= 1959)"),
        (Num("rating") > 0.00001, "(.rating > 0.00001)"),
        (Num("year").between(1950, 1960), "(.year >= 1950 and .year <= 1960)"),
        (
            Num("year").between(1950, 1960, inclusive="neither"),
            "(.year > 1950 and .year < 1960)",
        ),
        (
            Num("year").between(1950, 1960, inclusive="left"),
            "(.year >= 1950 and .year < 1960)",
        ),
        (
            Num("year").between(1950, 1960, inclusive="right"),
            "(.year > 1950 and .year <= 1960)",
        ),
        (Timestamp("ts") > 1700000000, "(.ts > 1700000000)"),
        ((Tag("a") == "x") & (Num("b") > 1), '((.a == "x") and (.b > 1))'),
        ((Tag("a") == "x") | (Num("b") > 1), '((.a == "x") or (.b > 1))'),
        (Tag("my-field") == "x", '(.my-field == "x")'),
        (Tag("q") == 'say "hi"', "(.q == 'say \"hi\"')"),
        (Tag("q") == "it's", '(.q == "it\'s")'),
    ],
)
def test_translation_table(expr, expected):
    assert to_vector_set_filter(expr) == expected


def test_timestamp_date_equality_is_the_whole_utc_day():
    start = datetime.datetime(2024, 1, 2, tzinfo=datetime.timezone.utc).timestamp()
    rendered = to_vector_set_filter(Timestamp("ts") == datetime.date(2024, 1, 2))
    assert rendered == f"(.ts >= {int(start)} and .ts <= {int(start) + 86399}.999999)"
    negated = to_vector_set_filter(Timestamp("ts") != datetime.date(2024, 1, 2))
    assert negated.startswith("not (.ts >= ")


def test_reused_filter_field_keeps_each_leaf_separate():
    genre = Tag("genre")
    jazz = genre == "jazz"
    rock = genre == "rock"
    assert to_vector_set_filter(jazz | rock) == (
        '((.genre == "jazz") or (.genre == "rock"))'
    )


def test_match_all_leaves_collapse():
    assert to_vector_set_filter(Tag("t") == []) is None
    assert to_vector_set_filter((Tag("t") == []) & (Num("n") > 1)) == "(.n > 1)"
    assert to_vector_set_filter((Tag("t") == []) | (Num("n") > 1)) is None
    assert to_vector_set_filter(None) is None
    assert to_vector_set_filter("  ") is None


def test_raw_strings_pass_through():
    assert to_vector_set_filter('"a" in .tags') == '"a" in .tags'


@pytest.mark.parametrize(
    "expr",
    [
        Tag("t") % "ja*",
        Text("t") % "jaz*",
        Geo("loc") == GeoRadius(-122.4, 37.7, 10),
        Tag("t").is_missing(),
        Tag("t") == "both ' and \"",
        Tag("bad name") == "x",
        Tag("été") == "x",
        Tag("a\n") == "x",
    ],
)
def test_untranslatable_filters_raise(expr):
    with pytest.raises(ValueError):
        to_vector_set_filter(expr)


def test_untranslatable_filter_raises_when_the_query_is_built():
    with pytest.raises(ValueError, match="no vector set equivalent"):
        VectorSetQuery(vector=[0.1], filter_expression=Tag("t") % "ja*")


def test_filter_type_is_checked():
    with pytest.raises(TypeError):
        to_vector_set_filter(42)  # type: ignore[arg-type]


# -- query --------------------------------------------------------------------


def test_query_options():
    q = VectorSetQuery(
        vector=[0.1],
        num_results=5,
        filter_expression=Num("y") > 1,
        distance_threshold=0.4,
        ef=200,
        filter_ef=1,
        exact=True,
        no_thread=True,
    )
    assert q._vsim_options() == [
        "WITHSCORES",
        "WITHATTRIBS",
        "COUNT",
        5,
        "EPSILON",
        0.2,
        "EF",
        200,
        "FILTER",
        "(.y > 1)",
        "FILTER-EF",
        1,
        "TRUTH",
        "NOTHREAD",
    ]
    assert VectorSetQuery(element="a", return_attributes=False)._vsim_options() == [
        "WITHSCORES",
        "COUNT",
        10,
    ]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({}, ValueError),
        ({"vector": [0.1], "element": "a"}, ValueError),
        ({"vector": [0.1], "num_results": 0}, ValueError),
        ({"vector": [0.1], "num_results": 1.5}, TypeError),
        ({"vector": [0.1], "distance_threshold": 2.5}, ValueError),
        ({"vector": [0.1], "ef": 0}, ValueError),
        ({"vector": [0.1], "filter_ef": 0}, ValueError),
        ({"element": 3}, TypeError),
    ],
)
def test_query_validation(kwargs, error):
    with pytest.raises(error):
        VectorSetQuery(**kwargs)


# -- reply parsing and command building ---------------------------------------


def _vs(**kwargs):
    return VectorSet(VectorSetSchema(name="vs", dims=3), **kwargs)


@pytest.mark.parametrize(
    "reply",
    [
        # RESP3 map, or redis-py's callback output
        {b"a": [0.9, b'{"g": "x"}'], b"b": [0.5, None]},
        # RESP2 flat array
        [b"a", b"0.9", b'{"g": "x"}', b"b", b"0.5", None],
    ],
)
def test_parse_vsim_with_attributes(reply):
    hits = BaseVectorSet._parse_vsim(reply, VectorSetQuery(vector=[0.1]))
    assert hits == [
        {
            "id": "a",
            "score": 0.9,
            "vector_distance": pytest.approx(0.2),
            "attributes": {"g": "x"},
        },
        {"id": "b", "score": 0.5, "vector_distance": 1.0, "attributes": {}},
    ]


@pytest.mark.parametrize("reply", [{"a": 0.75}, ["a", "0.75"]])
def test_parse_vsim_without_attributes(reply):
    q = VectorSetQuery(vector=[0.1], return_attributes=False)
    assert BaseVectorSet._parse_vsim(reply, q) == [
        {"id": "a", "score": 0.75, "vector_distance": 0.5}
    ]


def test_parse_vsim_rejects_odd_shapes():
    with pytest.raises(RedisVLError):
        BaseVectorSet._parse_vsim([b"a"], VectorSetQuery(vector=[0.1]))


def test_vector_encoding():
    vs = _vs()
    blob = vs._vector_blob([1, 2, 3])
    assert blob == np.array([1, 2, 3], dtype="<f4").tobytes()
    assert vs._vector_blob(blob) == blob
    with pytest.raises(ValueError, match="3 values"):
        vs._vector_blob([1, 2])
    with pytest.raises(ValueError, match="12 bytes"):
        vs._vector_blob(b"\x00" * 8)
    with pytest.raises(ValueError, match="finite"):
        vs._vector_blob([1, float("nan"), 3])


def test_vadd_args_serialise_attributes_without_ascii_escapes():
    vs = VectorSet(VectorSetSchema(name="vs", dims=3, reduce=2, quantization="bin"))
    args = vs._vadd_args("e1", [1, 2, 3], {"name": "été"})
    assert args[:5] == ["VADD", "vs", "REDUCE", 2, "FP32"]
    assert args[6:9] == ["e1", "BIN", "SETATTR"]
    assert args[9] == '{"name": "été"}'
    with pytest.raises(ValueError):
        vs._vadd_args("", [1, 2, 3], None)
    with pytest.raises(ValueError):
        vs._vadd_args("e", [1, 2, 3], {"x": float("nan")})


def test_load_pipelines_in_batches_and_keeps_order():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [1] * 100
    vs = _vs(redis_client=client)
    data = [{"id": i, "vector": [i, 1, 0], "n": i} for i in range(1000)]
    ids = vs.load(data, batch_size=100)
    assert ids == [str(i) for i in range(1000)]
    assert pipe.execute.call_count == 10
    first = pipe.execute_command.call_args_list[0].args
    assert first[0] == "VADD" and first[4] == "0"
    assert json.loads(first[-1]) == {"n": 0}


def test_load_attribute_selection_and_preprocess():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [1]
    vs = _vs(redis_client=client)
    vs.load(
        [{"key": "a", "emb": [1, 0, 0], "keep": 1, "drop": 2}],
        id_field="key",
        vector_field="emb",
        attributes=["keep", "absent"],
        preprocess=lambda r: {**r, "keep": r["keep"] + 1},
    )
    args = pipe.execute_command.call_args.args
    assert args[4] == "a"
    assert json.loads(args[-1]) == {"keep": 2}


def test_load_surfaces_server_errors():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [Exception("WRONGTYPE Operation against a key")]
    with pytest.raises(RedisVLError, match="not a vector set"):
        _vs(redis_client=client).load([{"id": "a", "vector": [1, 0, 0]}])


def test_load_rejects_records_without_vectors_or_ids():
    vs = _vs(redis_client=MagicMock())
    with pytest.raises(ValueError, match="id field"):
        vs.load([{"vector": [1, 0, 0]}])
    with pytest.raises(ValueError, match="no 'vector'"):
        vs.load([{"id": "a"}])
    with pytest.raises(ValueError, match="vectorizer"):
        vs.load([{"id": "a", "text": "hi"}], embed_field="text")


class _FakeVectorizer:
    dims = 3

    def embed(self, text):
        return [float(len(text)), 0.0, 0.0]

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]

    async def aembed(self, text):
        return self.embed(text)

    async def aembed_many(self, texts):
        return self.embed_many(texts)


def test_vectorizer_embeds_records_and_text_queries():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [1, 1]
    client.execute_command.return_value = {b"a": [1.0, None]}
    vs = _vs(redis_client=client, vectorizer=_FakeVectorizer())
    vs.load(
        [{"id": "a", "text": "hey"}, {"id": "b", "vector": [0, 1, 0]}],
        embed_field="text",
    )
    sent = pipe.execute_command.call_args_list[0].args
    assert sent[3] == np.array([3, 0, 0], dtype="<f4").tobytes()
    assert json.loads(sent[-1]) == {"text": "hey"}
    hits = vs.query(VectorSetQuery(text="abcd"))
    assert hits[0]["id"] == "a"
    assert (
        client.execute_command.call_args.args[3]
        == np.array([4, 0, 0], dtype="<f4").tobytes()
    )


def test_vectorizer_dims_must_match():
    class Wrong(_FakeVectorizer):
        dims = 4

    with pytest.raises(ValueError, match="dims"):
        _vs(vectorizer=Wrong())


def test_text_query_without_vectorizer_raises():
    with pytest.raises(ValueError, match="vectorizer"):
        _vs(redis_client=MagicMock()).query(VectorSetQuery(text="hi"))


def test_client_flavours_are_checked():
    from redis import Redis
    from redis.asyncio import Redis as AsyncRedis

    with pytest.raises(TypeError, match="sync"):
        VectorSet(VectorSetSchema(name="vs", dims=3), redis_client=AsyncRedis())
    with pytest.raises(TypeError, match="async"):
        AsyncVectorSet(VectorSetSchema(name="vs", dims=3), redis_client=Redis())


def test_unknown_keyword_is_rejected():
    with pytest.raises(TypeError, match="Unexpected"):
        _vs(not_a_kwarg=1)


def test_disconnect_closes_only_an_owned_client():
    client = MagicMock()
    vs = _vs(redis_client=client)
    vs.disconnect()
    client.close.assert_not_called()
    owned = _vs(redis_client=client, owns_client=True)
    owned.disconnect()
    client.close.assert_called_once()
    with pytest.raises(RedisVLError, match="closed"):
        owned.count()


def test_huge_integers_are_written_exactly():
    assert to_vector_set_filter(Num("x") > 10**30) == f"(.x > {10**30})"


def test_attributes_already_parsed_by_a_redis_py_callback():
    # redis-py's vset() installs a VGETATTR callback that returns a dict.
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [1, {"g": "x"}]
    assert _vs(redis_client=client).fetch("a") == {"id": "a", "attributes": {"g": "x"}}


def test_fetch_reports_a_rejected_vemb_and_a_concurrent_removal():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    vs = _vs(redis_client=client)
    pipe.execute.return_value = [1, None, Exception("NOPERM VEMB")]
    with pytest.raises(RedisVLError, match="NOPERM"):
        vs.fetch("a", with_vector=True)
    pipe.execute.return_value = [1, None, None]
    assert vs.fetch("a", with_vector=True) is None


def test_from_existing_attaches_and_checks_the_vectorizer():
    client = MagicMock()
    client.execute_command.return_value = {
        b"quant-type": b"int8",
        b"vector-dim": 3,
        b"projection-input-dim": 0,
        b"hnsw-m": 16,
    }
    vs = VectorSet.from_existing(
        "vs", redis_client=client, vectorizer=_FakeVectorizer()
    )
    assert vs.schema.dims == 3 and vs.vectorizer is not None

    class Wrong(_FakeVectorizer):
        dims = 4

    with pytest.raises(ValueError, match="dims=3"):
        VectorSet.from_existing("vs", redis_client=client, vectorizer=Wrong())


def test_batch_query_embeds_text_queries_together():
    client = MagicMock()
    pipe = client.pipeline.return_value.__enter__.return_value
    pipe.execute.return_value = [{b"a": [1.0, None]}] * 3
    vectorizer = _FakeVectorizer()
    vectorizer.embed_many = MagicMock(wraps=vectorizer.embed_many)
    vs = _vs(redis_client=client, vectorizer=vectorizer)
    vs.batch_query(
        [
            VectorSetQuery(text="ab"),
            VectorSetQuery(vector=[0, 1, 0]),
            VectorSetQuery(text="abc"),
        ]
    )
    vectorizer.embed_many.assert_called_once_with(["ab", "abc"])
    blobs = [c.args[3] for c in pipe.execute_command.call_args_list]
    assert blobs == [
        np.array(v, dtype="<f4").tobytes() for v in ([2, 0, 0], [0, 1, 0], [3, 0, 0])
    ]


@pytest.mark.asyncio
async def test_async_vectorizer_embeds_records_and_text_queries():
    client = MagicMock()
    pipe = MagicMock()
    pipe.execute = AsyncMock(return_value=[1, 1])
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=pipe)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=False)
    client.execute_command = AsyncMock(return_value={b"a": [1.0, None]})
    vs = AsyncVectorSet(
        VectorSetSchema(name="vs", dims=3),
        redis_client=client,
        vectorizer=_FakeVectorizer(),
    )
    await vs.load(
        [{"id": "a", "text": "hey"}, {"id": "b", "vector": [0, 1, 0]}],
        embed_field="text",
    )
    sent = pipe.execute_command.call_args_list[0].args
    assert sent[3] == np.array([3, 0, 0], dtype="<f4").tobytes()
    hits = await vs.query(VectorSetQuery(text="abcd"))
    assert hits[0]["id"] == "a"
    assert (
        client.execute_command.call_args.args[3]
        == np.array([4, 0, 0], dtype="<f4").tobytes()
    )
    pipe.execute = AsyncMock(return_value=[{b"a": [1.0, None]}])
    await vs.batch_query([VectorSetQuery(text="ab")])
    assert (
        pipe.execute_command.call_args.args[3]
        == np.array([2, 0, 0], dtype="<f4").tobytes()
    )


def test_from_existing_routes_connection_arguments_like_search_index(monkeypatch):
    captured = {}

    def fake_connection(redis_url=None, **kwargs):
        captured.update(redis_url=redis_url, **kwargs)
        client = MagicMock()
        client.execute_command.return_value = {
            b"quant-type": b"bin",
            b"vector-dim": 4,
            b"hnsw-m": 16,
        }
        return client

    monkeypatch.setattr(
        "redisvl.index.vector_set.RedisConnectionFactory.get_redis_connection",
        fake_connection,
    )
    vs = VectorSet.from_existing(
        "vs",
        redis_url="redis://example:6379",
        socket_timeout=1,
        connection_kwargs={"ssl": True},
    )
    assert captured == {
        "redis_url": "redis://example:6379",
        "socket_timeout": 1,
        "ssl": True,
    }
    assert vs.schema.quantization == VectorSetQuantization.BIN
    assert vs._owns_redis_client
    with pytest.raises(ValueError, match="redis_url or redis_client"):
        VectorSet.from_existing("vs")
