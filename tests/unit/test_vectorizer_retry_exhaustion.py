"""Retry exhaustion must surface the provider error, not tenacity's RetryError.

Every embed method wraps provider failures in ``ValueError`` and is decorated
with ``@retry``. Without ``reraise=True`` tenacity raises ``RetryError`` once the
attempts run out, so callers catching ``ValueError`` (as documented) miss it and
the provider message is hidden behind ``RetryError[<Future ...>]``. Azure, Ollama
and Google GenAI already set ``reraise=True``; this covers the rest.
"""

import inspect
import sys
import types

import pytest

from redisvl.utils.vectorize.bedrock import BedrockVectorizer
from redisvl.utils.vectorize.text.cohere import CohereTextVectorizer
from redisvl.utils.vectorize.text.mistral import MistralAITextVectorizer
from redisvl.utils.vectorize.text.openai import OpenAITextVectorizer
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


@pytest.fixture(autouse=True)
def fake_provider_error_modules(monkeypatch):
    # Bedrock and VoyageAI import provider exception types inside the method.
    botocore = types.ModuleType("botocore")
    botocore_exceptions = types.ModuleType("botocore.exceptions")
    botocore_exceptions.ValidationError = type("ValidationError", (Exception,), {})
    for _name in (
        "CredentialRetrievalError",
        "NoCredentialsError",
        "PartialCredentialsError",
        "SSOTokenLoadError",
        "TokenRetrievalError",
        "UnauthorizedSSOTokenError",
    ):
        setattr(botocore_exceptions, _name, type(_name, (Exception,), {}))
    botocore.exceptions = botocore_exceptions
    voyageai = types.ModuleType("voyageai")
    voyageai_error = types.ModuleType("voyageai.error")
    voyageai_error.InvalidRequestError = type("InvalidRequestError", (Exception,), {})
    voyageai.error = voyageai_error
    for name, module in {
        "botocore": botocore,
        "botocore.exceptions": botocore_exceptions,
        "voyageai": voyageai,
        "voyageai.error": voyageai_error,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _no_sleep(monkeypatch, cls, inner_name):
    async def _async_no_sleep(_):
        return None

    controller = getattr(cls, inner_name).retry
    sleep = _async_no_sleep if inner_name.startswith("_a") else (lambda _: None)
    monkeypatch.setattr(controller, "sleep", sleep)


def _vectorizer(cls, model, client_attrs):
    vectorizer = cls.model_construct(model=model, dims=3, dtype="float32")
    client = _FailingClient()
    for attr in client_attrs:
        setattr(vectorizer, attr, client)
    if cls is VoyageAIVectorizer:
        # Normally set by __init__; keep batching off the (fake) tokenizer.
        vectorizer._token_batching_supported = False
    return vectorizer, client


CASES = [
    (
        OpenAITextVectorizer,
        "text-embedding-3-small",
        ["_client"],
        "_embed",
        ("hi",),
        {},
    ),
    (
        OpenAITextVectorizer,
        "text-embedding-3-small",
        ["_client"],
        "_embed_many",
        (["hi"],),
        {},
    ),
    (
        OpenAITextVectorizer,
        "text-embedding-3-small",
        ["_aclient"],
        "_aembed",
        ("hi",),
        {},
    ),
    (
        OpenAITextVectorizer,
        "text-embedding-3-small",
        ["_aclient"],
        "_aembed_many",
        (["hi"],),
        {},
    ),
    (MistralAITextVectorizer, "mistral-embed", ["_client"], "_embed", ("hi",), {}),
    (
        MistralAITextVectorizer,
        "mistral-embed",
        ["_client"],
        "_embed_many",
        (["hi"],),
        {},
    ),
    (MistralAITextVectorizer, "mistral-embed", ["_client"], "_aembed", ("hi",), {}),
    (
        MistralAITextVectorizer,
        "mistral-embed",
        ["_client"],
        "_aembed_many",
        (["hi"],),
        {},
    ),
    (
        CohereTextVectorizer,
        "embed-english-v3.0",
        ["_client"],
        "_embed_many",
        (["hi"],),
        {"input_type": "search_document"},
    ),
    (
        CohereTextVectorizer,
        "embed-english-v3.0",
        [],
        "_aembed_many_with",
        (["hi"], 10),
        {"input_type": "search_document"},
    ),
    (
        BedrockVectorizer,
        "amazon.titan-embed-text-v2:0",
        ["_client"],
        "_embed",
        ("hi",),
        {},
    ),
    (
        BedrockVectorizer,
        "amazon.titan-embed-text-v2:0",
        ["_client"],
        "_embed_many",
        (["hi"],),
        {},
    ),
    (
        VoyageAIVectorizer,
        "voyage-3",
        ["_client", "_embed_fn"],
        "_embed_many",
        (["hi"],),
        {"batch_size": 1},
    ),
    (
        VoyageAIVectorizer,
        "voyage-3",
        ["_aclient", "_aembed_fn"],
        "_aembed_many",
        (["hi"],),
        {"batch_size": 1},
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls,model,client_attrs,inner_name,args,kwargs",
    CASES,
    ids=[f"{c[0].__name__}.{c[3]}" for c in CASES],
)
async def test_retry_exhaustion_surfaces_underlying_error(
    monkeypatch, cls, model, client_attrs, inner_name, args, kwargs
):
    vectorizer, client = _vectorizer(cls, model, client_attrs)
    _no_sleep(monkeypatch, cls, inner_name)

    if inner_name == "_aembed_many_with":
        args = (client, *args)

    with pytest.raises(ValueError, match=ERROR):
        result = getattr(vectorizer, inner_name)(*args, **kwargs)
        if inspect.isawaitable(result):
            await result

    assert client.calls == 6
