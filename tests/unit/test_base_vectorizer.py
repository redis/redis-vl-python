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


class _RecordingVectorizer(BaseVectorizer):
    """Fails the test if a MultimodalInput reaches the provider or the cache."""

    model: str = "recording"

    def _embed(self, content: Any, **kwargs) -> list[float]:
        raise AssertionError("provider called")

    def _embed_many(self, contents, batch_size=10, **kwargs):
        raise AssertionError("provider called")


@pytest.mark.parametrize(
    "parts,error",
    [
        ([], ValueError),
        ("text", TypeError),
        (["caption", ""], TypeError),
        ([MultimodalInput(["nested"])], TypeError),
        (["caption", b"bytes"], TypeError),
    ],
    ids=["empty", "str-not-sequence", "empty-string", "nested", "bytes"],
)
def test_multimodal_input_rejects_invalid_parts(parts, error):
    with pytest.raises(error):
        MultimodalInput(parts)


def test_multimodal_input_is_immutable():
    item = MultimodalInput(["caption", Image.new("RGB", (2, 2), "red")])
    assert isinstance(item.parts, tuple)
    with pytest.raises(FrozenInstanceError):
        item.parts = ("other",)


def test_multimodal_input_cache_key_is_deterministic_and_order_sensitive():
    vectorizer = _RecordingVectorizer()

    def key(*parts):
        return vectorizer._serialize_for_cache(MultimodalInput(list(parts)))

    image = Image.new("RGB", (2, 2), "red")
    same_image = Image.new("RGB", (2, 2), "red")
    assert key("caption", image) == key("caption", same_image)
    assert key("caption", image) != key(image, "caption")
    # Length prefixes keep part boundaries apart.
    assert key("ab", "c") != key("a", "bc")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["embed", "embed_many", "aembed", "aembed_many"])
async def test_unsupported_vectorizer_refuses_multimodal_input(method):
    cache = MagicMock()
    vectorizer = _RecordingVectorizer.model_construct(model="recording", cache=cache)
    item = MultimodalInput(["caption"])
    arg = [item] if method.endswith("_many") else item

    with pytest.raises(TypeError, match="_RecordingVectorizer.*'recording'"):
        result = getattr(vectorizer, method)(arg)
        if method.startswith("a"):
            await result

    assert not cache.method_calls
