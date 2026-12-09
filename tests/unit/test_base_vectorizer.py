from typing import Any
from unittest.mock import MagicMock

import pytest

from redisvl.extensions.cache.embeddings import EmbeddingsCache
from redisvl.utils.vectorize import MultimodalInput
from redisvl.utils.vectorize.base import BaseVectorizer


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


def test_multimodal_input_freezes_the_part_sequence():
    source = ["first", "second"]
    item = MultimodalInput(parts=source)
    source.reverse()
    assert item.parts == ("first", "second")
    with pytest.raises(AttributeError):
        item.parts = ()


@pytest.mark.parametrize(
    "parts", [[], "caption", [""], [b"image"], [MultimodalInput(["nested"])], {1, 2}]
)
def test_multimodal_input_rejects_invalid_parts(parts):
    with pytest.raises(TypeError):
        MultimodalInput(parts)


def test_multimodal_cache_encoding_preserves_order_and_boundaries():
    Image = pytest.importorskip("PIL.Image")
    serialize = BaseVectorizer(model="test")._serialize_for_cache
    image = Image.new("RGB", (2, 2), "red")
    encoded = serialize(MultimodalInput(["é", image]))
    assert isinstance(encoded, bytes)
    assert encoded == serialize(MultimodalInput(["é", image.copy()]))
    assert encoded != serialize(MultimodalInput([image, "é"]))
    assert encoded != serialize(
        MultimodalInput(["é", Image.new("RGB", image.size, "blue")])
    )
    assert serialize(MultimodalInput(["ab", "c"])) != serialize(
        MultimodalInput(["a", "bc"])
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["embed", "aembed", "embed_many", "aembed_many"])
async def test_unsupported_multimodal_input_rejected_before_cache(entry):
    cache = MagicMock(spec=EmbeddingsCache)
    vec = BaseVectorizer(model="text-only", cache=cache)
    item = MultimodalInput(["caption"])
    content = ["plain", item] if entry.endswith("_many") else item
    cache.reset_mock()
    with pytest.raises(TypeError, match="BaseVectorizer.*text-only"):
        if entry.startswith("a"):
            await getattr(vec, entry)(content)
        else:
            getattr(vec, entry)(content)
    assert not cache.mock_calls
