import os
from typing import Any

from pydantic import PrivateAttr

from redisvl.utils.rerank.base import BaseReranker

ASSETFEED_BASE_URL = "https://api.assetfeed.com/api/v1/models"
# One request accepts at most 100 documents.
ASSETFEED_MAX_DOCUMENTS = 100


class AssetFeedReranker(BaseReranker):
    """
    The AssetFeedReranker class uses AssetFeed's rerank API to rerank documents
    based on an input query.

    The API key can be provided in the `api_config` dictionary or through the
    ``ASSETFEED_API_KEY`` environment variable. Keys are created at
    https://assetfeed.com/api-keys, and the model is described at
    https://assetfeed.com/models/reranker. Requests go through the ``openai``
    python client, which must be installed with `pip install openai`.

    One request takes at most 100 documents; each document is truncated at 4096
    tokens. Only the first 100 documents are sent, so the reranked output never
    contains documents beyond that.

    .. code-block:: python

        from redisvl.utils.rerank import AssetFeedReranker

        # set ASSETFEED_API_KEY in your environment
        reranker = AssetFeedReranker(rank_by=["content"], limit=2)
        # rerank raw search results based on user input/query
        results = reranker.rank(
            query="your input query text here",
            docs=[
                {"content": "document 1"},
                {"content": "document 2"},
                {"content": "document 3"}
            ]
        )
    """

    _client: Any = PrivateAttr()
    _aclient: Any = PrivateAttr()

    def __init__(
        self,
        model: str = "assetfeed/assetfeed-rerank-v1",
        rank_by: list[str] | None = None,
        limit: int = 5,
        return_score: bool = True,
        api_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        """
        Initialize the AssetFeedReranker with specified model, ranking criteria,
        and API configuration.

        Parameters:
            model (str): The identifier for the AssetFeed model used for
                reranking. Defaults to 'assetfeed/assetfeed-rerank-v1'.
            rank_by (Optional[List[str]]): Optional list of keys specifying the
                attributes in the documents that should be considered for
                ranking. None means ranking will rely on the document's
                `content` key, or on the document itself for strings.
            limit (int): The maximum number of results to return after
                reranking. Must be a positive integer.
            return_score (bool): Whether to return scores alongside the
                reranked results.
            api_config (Optional[Dict], optional): Dictionary containing the API
                key and any additional client options such as `base_url`.
                Missing or empty keys fall back to the ``ASSETFEED_API_KEY``
                environment variable. Defaults to None.

        Raises:
            ImportError: If the openai library is not installed.
            ValueError: If the API key is not provided.
        """
        super().__init__(
            model=model, rank_by=rank_by, limit=limit, return_score=return_score
        )
        self._initialize_clients(api_config, **kwargs)

    def _initialize_clients(self, api_config: dict[str, Any] | None, **kwargs):
        api_config = dict(api_config or {})
        try:
            from openai import AsyncOpenAI, OpenAI
        except ImportError:
            raise ImportError(
                "AssetFeed reranker requires the openai library. "
                "Please install with `pip install openai`"
            )

        api_key = api_config.pop("api_key", None) or os.getenv("ASSETFEED_API_KEY")
        if not api_key:
            raise ValueError(
                "AssetFeed API key is required. "
                "Provide it in api_config or set the ASSETFEED_API_KEY environment variable."
            )
        api_config.setdefault("base_url", ASSETFEED_BASE_URL)
        self._client = OpenAI(api_key=api_key, **api_config, **kwargs)
        self._aclient = AsyncOpenAI(api_key=api_key, **api_config, **kwargs)

    def _preprocess(self, query: str, docs: list[dict[str, Any]] | list[str], **kwargs):
        """
        Prepare and validate the request body based on provided input and
        optional overrides.
        """
        limit = kwargs.get("limit", self.limit)
        return_score = kwargs.get("return_score", self.return_score)

        if not isinstance(docs, list):
            raise ValueError("Docs to rerank should either be a list of str or dict.")

        rank_by = kwargs.get("rank_by", self.rank_by) or []
        rank_by = [rank_by] if isinstance(rank_by, str) else rank_by

        if rank_by and all(isinstance(doc, dict) for doc in docs):
            texts = []
            for doc in docs:
                missing = [key for key in rank_by if key not in doc]
                if missing:
                    raise ValueError(f"Document is missing rank_by field(s): {missing}")
                texts.append(" ".join(str(doc[key]) for key in rank_by))
        elif all(isinstance(doc, dict) and "content" in doc for doc in docs):
            texts = [str(doc["content"]) for doc in docs]  # type: ignore
        else:
            texts = [str(doc) for doc in docs]

        texts = texts[:ASSETFEED_MAX_DOCUMENTS]
        body = {
            "model": self.model,
            "query": query,
            "documents": texts,
            "top_n": min(limit, len(texts)),
        }
        return body, return_score

    @staticmethod
    def _postprocess(
        docs: list[dict[str, Any]] | list[str], response: Any
    ) -> tuple[list[Any], list[float]]:
        """Map the ranked indexes in the response back to the input documents."""
        reranked_docs, scores = [], []
        for item in response["results"]:
            scores.append(item["relevance_score"])
            reranked_docs.append(docs[item["index"]])
        return reranked_docs, scores

    def rank(
        self, query: str, docs: list[dict[str, Any]] | list[str], **kwargs
    ) -> tuple[list[dict[str, Any]], list[float]] | list[dict[str, Any]]:
        """
        Rerank documents based on the provided query using the AssetFeed rerank API.

        Parameters:
            query (str): The user's search query.
            docs (Union[List[Dict[str, Any]], List[str]]): The list of documents
                to be ranked, either as dictionaries or strings. Only the first
                100 are sent to the API.

        Returns:
            Union[Tuple[Union[List[Dict[str, Any]], List[str]], float], List[Dict[str, Any]]]: The reranked list of documents and optionally associated scores.
        """
        body, return_score = self._preprocess(query, docs, **kwargs)
        response = self._client.post("/rerank", body=body, cast_to=object)
        reranked_docs, scores = self._postprocess(docs, response)
        if return_score:
            return reranked_docs, scores
        return reranked_docs

    async def arank(
        self, query: str, docs: list[dict[str, Any]] | list[str], **kwargs
    ) -> tuple[list[dict[str, Any]], list[float]] | list[dict[str, Any]]:
        """
        Asynchronously rerank documents based on the provided query using the
        AssetFeed rerank API.

        Parameters:
            query (str): The user's search query.
            docs (Union[List[Dict[str, Any]], List[str]]): The list of documents
                to be ranked, either as dictionaries or strings. Only the first
                100 are sent to the API.

        Returns:
            Union[Tuple[Union[List[Dict[str, Any]], List[str]], float], List[Dict[str, Any]]]: The reranked list of documents and optionally associated scores.
        """
        body, return_score = self._preprocess(query, docs, **kwargs)
        response = await self._aclient.post("/rerank", body=body, cast_to=object)
        reranked_docs, scores = self._postprocess(docs, response)
        if return_score:
            return reranked_docs, scores
        return reranked_docs
