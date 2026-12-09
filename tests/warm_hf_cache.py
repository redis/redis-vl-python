"""Download every Hugging Face model and tokenizer the test suite loads.

CI runs this online, then runs the tests with ``HF_HUB_OFFLINE=1`` so the
suite's model loads skip the Hub's metadata requests. A test that loads a
model missing from this list fails under offline mode with "couldn't find
them in the cached files"; add the model here. A missing VoyageAI tokenizer
fails no test by itself: VoyageAIVectorizer falls back to item-count
batching, which test_vectorizer_embed_many asserts against.

Usage:
    uv run python -m tests.warm_hf_cache
"""

from tokenizers import Tokenizer

from redisvl.utils.rerank import HFCrossEncoderReranker
from redisvl.utils.vectorize import HFTextVectorizer

TEXT_MODELS = (
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    # v1 is SemanticCache's default vectorizer; tests/integration/test_llmcache.py
    # loads v2 explicitly.
    "redis/langcache-embed-v1",
    "redis/langcache-embed-v2",
)
CROSS_ENCODERS = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/stsb-distilroberta-base",
)
# The voyageai client counts tokens with the Hub tokenizer named after the
# model, for token-aware batching in the API-gated VoyageAIVectorizer tests.
TOKENIZERS = ("voyageai/voyage-large-2",)

if __name__ == "__main__":
    for model in TEXT_MODELS:
        HFTextVectorizer(model)
        print("cached", model)
    for model in CROSS_ENCODERS:
        HFCrossEncoderReranker(model)
        print("cached", model)
    for model in TOKENIZERS:
        Tokenizer.from_pretrained(model)
        print("cached", model)
