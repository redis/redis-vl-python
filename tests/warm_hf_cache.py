"""Download every Hugging Face model the test suite loads.

CI runs this online, then runs the tests with ``HF_HUB_OFFLINE=1`` so the
suite's model loads skip the Hub's metadata requests. A test that loads a
model missing from this list fails under offline mode with "couldn't find
them in the cached files"; add the model here.

Usage:
    uv run python -m tests.warm_hf_cache
"""

from redisvl.utils.rerank import HFCrossEncoderReranker
from redisvl.utils.vectorize import HFTextVectorizer

TEXT_MODELS = (
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "redis/langcache-embed-v1",
)
CROSS_ENCODERS = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/stsb-distilroberta-base",
)

if __name__ == "__main__":
    for model in TEXT_MODELS:
        HFTextVectorizer(model)
        print("cached", model)
    for model in CROSS_ENCODERS:
        HFCrossEncoderReranker(model)
        print("cached", model)
