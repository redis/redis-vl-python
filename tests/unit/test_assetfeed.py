import asyncio
import sys
import types

import pytest

from redisvl.utils.rerank import AssetFeedReranker
from redisvl.utils.vectorize import AssetFeedVectorizer, vectorizer_from_dict


class _Embeddings:
    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        data = [
            types.SimpleNamespace(embedding=[float(len(t))] * kwargs["dimensions"])
            for t in kwargs["input"]
        ]
        return types.SimpleNamespace(data=data)


class _AsyncEmbeddings(_Embeddings):
    async def create(self, **kwargs):
        return _Embeddings.create(self, **kwargs)


class _Client:
    def __init__(self, **kwargs):
        self.init = kwargs
        self.calls = []
        self.posts = []
        self.embeddings = _Embeddings(self.calls)

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        n = len(kwargs["body"]["documents"])
        return {
            "results": [
                {"index": i, "relevance_score": 1.0 - i / 100}
                for i in reversed(range(n))
            ][: kwargs["body"]["top_n"]]
        }


class _AsyncClient(_Client):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.embeddings = _AsyncEmbeddings(self.calls)

    async def post(self, path, **kwargs):
        return _Client.post(self, path, **kwargs)


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    module = types.ModuleType("openai")
    module.OpenAI = _Client
    module.AsyncOpenAI = _AsyncClient
    monkeypatch.setitem(sys.modules, "openai", module)


def test_vectorizer_defaults_and_env_key(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "env-key")
    vec = AssetFeedVectorizer()
    assert vec.dims == 1024 and vec.type == "assetfeed"
    assert vec._client.init["api_key"] == "env-key"
    assert vec._client.init["base_url"] == "https://api.assetfeed.com/api/v1/models"


def test_vectorizer_requires_key_and_valid_dims():
    with pytest.raises(ValueError, match="API key is required"):
        AssetFeedVectorizer()
    with pytest.raises(ValueError, match="dims"):
        AssetFeedVectorizer(dims=768, api_config={"api_key": "k"})


def test_embed_many_batches_at_64_and_sends_input_type():
    vec = AssetFeedVectorizer(dims=256, api_config={"api_key": "k"})
    out = vec.embed_many(["x"] * 150, batch_size=500, input_type="document")
    assert len(out) == 150 and len(out[0]) == 256
    calls = vec._client.calls
    assert [len(c["input"]) for c in calls] == [64, 64, 22]
    assert all(c["extra_body"] == {"input_type": "document"} for c in calls)
    assert all(c["dimensions"] == 256 and c["model"] == vec.model for c in calls)


def test_embed_without_input_type_and_bad_input_type():
    vec = AssetFeedVectorizer(api_config={"api_key": "k"})
    vec.embed("hello")
    assert "extra_body" not in vec._client.calls[-1]
    with pytest.raises(TypeError):
        vec.embed("hello", input_type="other")


def test_aembed_many_batches():
    vec = AssetFeedVectorizer(dims=512, api_config={"api_key": "k"})
    out = asyncio.run(vec.aembed_many(["a"] * 70, input_type="query"))
    assert len(out) == 70
    assert [len(c["input"]) for c in vec._aclient.calls] == [10] * 7


def test_vectorizer_from_dict_registered(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "k")
    vec = vectorizer_from_dict(
        {"type": "assetfeed", "model": "assetfeed/assetfeed-embed-v1", "dims": 512}
    )
    assert isinstance(vec, AssetFeedVectorizer) and vec.dims == 512


def test_reranker_clamps_documents_and_top_n():
    rr = AssetFeedReranker(api_config={"api_key": "k"}, limit=150)
    docs = [{"content": f"doc {i}"} for i in range(120)]
    ranked, scores = rr.rank("q", docs)
    path, kwargs = rr._client.posts[-1]
    assert path == "/rerank"
    assert len(kwargs["body"]["documents"]) == 100 and kwargs["body"]["top_n"] == 100
    assert ranked[0] == docs[99] and scores[0] == pytest.approx(0.01)


def test_reranker_rank_by_and_async():
    rr = AssetFeedReranker(api_config={"api_key": "k"}, rank_by=["a", "b"], limit=1)
    docs = [{"a": "x", "b": "y"}, {"a": "z", "b": "w"}]
    ranked = asyncio.run(rr.arank("q", docs, return_score=False))
    assert ranked == [docs[1]]
    assert rr._aclient.posts[-1][1]["body"]["documents"] == ["x y", "z w"]
    with pytest.raises(ValueError, match="missing rank_by"):
        rr.rank("q", [{"a": "x"}])
