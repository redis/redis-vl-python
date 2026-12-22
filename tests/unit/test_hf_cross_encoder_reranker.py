import asyncio
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from redisvl.utils.rerank import HFCrossEncoderReranker


@pytest.fixture
def reranker():
    # Replace sentence_transformers so no model is downloaded.
    with patch.dict(sys.modules, {"sentence_transformers": MagicMock()}):
        reranker = HFCrossEncoderReranker()
    # Score each (query, text) pair by the length of the text.
    reranker._client.predict.side_effect = lambda pairs: [len(t) for _, t in pairs]
    return reranker


@pytest.mark.parametrize(
    "docs",
    [[{"text": "a"}, {"text": "b"}], [{"content": "a"}, {"text": "b"}]],
    ids=["no-content", "mixed"],
)
def test_dict_docs_without_content_raise(reranker, docs):
    with pytest.raises(ValueError, match='"content"'):
        reranker.rank("query", docs)


def test_dict_docs_are_scored_on_content(reranker):
    docs = [{"content": "a", "id": "1"}, {"content": "a longer one", "id": "2"}]

    reranked, scores = reranker.rank("query", docs)

    assert reranked == [docs[1], docs[0]]
    assert scores == [12.0, 1.0]


@pytest.mark.asyncio
async def test_arank_keeps_the_event_loop_running(reranker):
    loop_ran = threading.Event()

    def predict(pairs):
        # Returns only once the event loop has run another task.
        if not loop_ran.wait(timeout=2):
            raise RuntimeError("the event loop was blocked")
        return [1.0 for _ in pairs]

    reranker._client.predict.side_effect = predict
    asyncio.get_running_loop().call_later(0.05, loop_ran.set)

    docs, scores = await reranker.arank("query", ["a"])

    assert docs == [{"content": "a"}]
    assert scores == [1.0]
