"""Retry exhaustion must surface the provider error, not tenacity's RetryError.

Without ``reraise=True`` tenacity raises ``RetryError`` once the attempts run
out, so callers catching ``ValueError`` (as documented) miss it and the provider
message is hidden behind ``RetryError[<Future ...>]``.
"""

import inspect

import pytest

from redisvl.utils.vectorize.bedrock import BedrockVectorizer
from redisvl.utils.vectorize.text.cohere import CohereTextVectorizer
from redisvl.utils.vectorize.text.mistral import MistralAITextVectorizer
from redisvl.utils.vectorize.text.openai import OpenAITextVectorizer
from redisvl.utils.vectorize.vertexai import VertexAIVectorizer
from redisvl.utils.vectorize.voyageai import VoyageAIVectorizer

ERROR = "503 service unavailable"


class _FailingClient:
    """Any attribute chain resolves to itself; any call raises the provider error."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError(ERROR)


def _no_sleep(monkeypatch, cls, inner_name):
    async def _async_no_sleep(_):
        return None

    controller = getattr(cls, inner_name).retry
    sleep = _async_no_sleep if inner_name.startswith("_a") else (lambda _: None)
    monkeypatch.setattr(controller, "sleep", sleep)


def _vectorizer(cls, client_attrs):
    vectorizer = cls.model_construct(model="m", dims=3, dtype="float32")
    client = _FailingClient()
    for attr in client_attrs:
        setattr(vectorizer, attr, client)
    if cls is VoyageAIVectorizer:
        # Normally set by __init__; keep batching off the (fake) tokenizer.
        vectorizer._token_batching_supported = False
    return vectorizer, client


CASES = [
    (OpenAITextVectorizer, ["_client"], "_embed", ("hi",), {}),
    (OpenAITextVectorizer, ["_client"], "_embed_many", (["hi"],), {}),
    (OpenAITextVectorizer, ["_aclient"], "_aembed", ("hi",), {}),
    (OpenAITextVectorizer, ["_aclient"], "_aembed_many", (["hi"],), {}),
    (MistralAITextVectorizer, ["_client"], "_embed", ("hi",), {}),
    (MistralAITextVectorizer, ["_client"], "_embed_many", (["hi"],), {}),
    (MistralAITextVectorizer, ["_client"], "_aembed", ("hi",), {}),
    (MistralAITextVectorizer, ["_client"], "_aembed_many", (["hi"],), {}),
    (
        CohereTextVectorizer,
        ["_client"],
        "_embed_many",
        (["hi"],),
        {"input_type": "search_document"},
    ),
    (
        CohereTextVectorizer,
        [],
        "_aembed_many_with",
        (["hi"], 10),
        {"input_type": "search_document"},
    ),
    (BedrockVectorizer, ["_client"], "_embed", ("hi",), {}),
    (BedrockVectorizer, ["_client"], "_embed_many", (["hi"],), {}),
    (
        VoyageAIVectorizer,
        ["_client", "_embed_fn"],
        "_embed_many",
        (["hi"],),
        {"batch_size": 1},
    ),
    (
        VoyageAIVectorizer,
        ["_aclient", "_aembed_fn"],
        "_aembed_many",
        (["hi"],),
        {"batch_size": 1},
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls,client_attrs,inner_name,args,kwargs",
    CASES,
    ids=[f"{c[0].__name__}.{c[2]}" for c in CASES],
)
async def test_retry_exhaustion_surfaces_underlying_error(
    monkeypatch, cls, client_attrs, inner_name, args, kwargs
):
    vectorizer, client = _vectorizer(cls, client_attrs)
    _no_sleep(monkeypatch, cls, inner_name)

    if inner_name == "_aembed_many_with":
        args = (client, *args)

    with pytest.raises(ValueError, match=ERROR):
        result = getattr(vectorizer, inner_name)(*args, **kwargs)
        if inspect.isawaitable(result):
            await result

    assert client.calls == 6


def test_vertexai_multimodal_batch_is_not_retried(monkeypatch):
    """A multimodal model has no batch API, so the error must surface at once."""
    vectorizer = VertexAIVectorizer.model_construct(
        model="multimodalembedding", dims=3, dtype="float32"
    )
    sleeps = {"n": 0}

    def _sleep(_):
        sleeps["n"] += 1

    monkeypatch.setattr(VertexAIVectorizer._embed_many.retry, "sleep", _sleep)

    with pytest.raises(NotImplementedError, match="not supported for multimodal"):
        vectorizer._embed_many(["hi"])

    assert sleeps["n"] == 0
