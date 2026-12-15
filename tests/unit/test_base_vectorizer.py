from dataclasses import FrozenInstanceError
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from redisvl.utils.vectorize.base import BaseVectorizer, MultimodalInput


def test_base_vectorizer_defaults():
    """
    Test that the base vectorizer defaults are set correctly, with
    a default for dtype. Versions before 0.3.8 did not have this field.

    A regression test for langchain-redis/#48
    """

    class SimpleVectorizer(BaseVectorizer):
        model: str = "simple"
        dims: int = 10

        def embed(self, content: Any = "", text: Any = "", **kwargs) -> list[float]:
            return [0.0] * self.dims

        async def aembed(
            self, content: Any = "", text: Any = "", **kwargs
        ) -> list[float]:
            return [0.0] * self.dims

        async def aembed_many(
            self,
            contents: list[Any] | None = None,
            texts: list[Any] | None = None,
            **kwargs,
        ) -> list[list[float]]:
            return [[0.0] * self.dims] * len(contents)

        def embed_many(
            self,
            contents: list[Any] | None = None,
            texts: list[Any] | None = None,
            **kwargs,
        ) -> list[list[float]]:
            return [[0.0] * self.dims] * len(contents)

    vectorizer = SimpleVectorizer()
    assert vectorizer.model == "simple"
    assert vectorizer.dims == 10
    assert vectorizer.dtype == "float32"


# --- MultimodalInput ---


class _NoProviderVectorizer(BaseVectorizer):
    """Raises if the provider is called."""

    model: str = "no-provider"

    def _embed(self, content: Any, **kwargs) -> list[float]:
        raise AssertionError("provider called")

    def _embed_many(self, contents, batch_size=10, **kwargs):
        raise AssertionError("provider called")


class _CountingMultimodalVectorizer(BaseVectorizer):
    """Accepts MultimodalInput and counts provider calls."""

    model: str = "counting"
    calls: int = 0

    @property
    def supports_multimodal_input(self) -> bool:
        return True

    def _embed(self, content: Any, **kwargs) -> list[float]:
        self.calls += 1
        return [float(self.calls)]


class _DictCache:
    """The slice of EmbeddingsCache that embed() uses, kept in a dict."""

    def __init__(self):
        self.entries = {}

    def get(self, content, model_name):
        return self.entries.get((content, model_name))

    def set(self, content, model_name, embedding, metadata=None):
        self.entries[(content, model_name)] = {"embedding": embedding}


@pytest.mark.parametrize(
    "parts,error",
    [
        ([], ValueError),
        ("text", TypeError),
        (["caption", ""], TypeError),
        ([MultimodalInput(["nested"])], TypeError),
    ],
    ids=["empty", "str-not-sequence", "empty-string", "nested"],
)
def test_multimodal_input_rejects_invalid_parts(parts, error):
    with pytest.raises(error):
        MultimodalInput(parts)


def test_multimodal_input_is_immutable_and_unhashable():
    item = MultimodalInput(["caption"])
    assert isinstance(item.parts, tuple)
    with pytest.raises(FrozenInstanceError):
        item.parts = ("other",)
    # Unhashable even with text-only parts, not only once an image is added.
    with pytest.raises(TypeError):
        hash(item)


def test_multimodal_input_cache_key_is_deterministic_and_order_sensitive():
    vectorizer = _CountingMultimodalVectorizer.model_construct(cache=_DictCache())

    def embed(*parts):
        return vectorizer.embed(MultimodalInput(list(parts)))

    first = embed("caption", Image.new("RGB", (2, 2), "red"))
    # Equal parts hit the cache, even from a separately built image.
    assert embed("caption", Image.new("RGB", (2, 2), "red")) == first
    assert vectorizer.calls == 1
    # Reordered parts miss it.
    embed(Image.new("RGB", (2, 2), "red"), "caption")
    # So do parts whose bytes would run together without a length prefix:
    # "T" is the text tag, so "aTb" alone reads like "a" then "b".
    embed("a", "b")
    embed("aTb")
    assert vectorizer.calls == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["embed", "embed_many", "aembed", "aembed_many"])
async def test_unsupported_vectorizer_refuses_multimodal_input(method):
    cache = MagicMock()
    vectorizer = _NoProviderVectorizer.model_construct(cache=cache)
    item = MultimodalInput(["caption"])
    arg = [item] if method.endswith("_many") else item

    with pytest.raises(TypeError, match="_NoProviderVectorizer.*'no-provider'"):
        result = getattr(vectorizer, method)(arg)
        if method.startswith("a"):
            await result

    assert not cache.method_calls
