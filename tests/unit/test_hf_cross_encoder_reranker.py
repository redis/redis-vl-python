import sys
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
