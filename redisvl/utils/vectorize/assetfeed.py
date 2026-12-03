import os
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict
from tenacity import retry, stop_after_attempt, wait_random_exponential
from tenacity.retry import retry_if_not_exception_type

if TYPE_CHECKING:
    from redisvl.extensions.cache.embeddings.embeddings import EmbeddingsCache

from redisvl.utils.vectorize.base import BaseVectorizer

# ignore that openai isn't imported
# mypy: disable-error-code="name-defined"

ASSETFEED_BASE_URL = "https://api.assetfeed.com/api/v1/models"
ASSETFEED_DIMENSIONS = (1024, 512, 256)
# One request accepts at most 64 inputs.
ASSETFEED_MAX_BATCH_SIZE = 64


class AssetFeedVectorizer(BaseVectorizer):
    """The AssetFeedVectorizer class utilizes AssetFeed's embeddings API to
    generate embeddings for text data.

    The API follows the OpenAI embeddings format, so this vectorizer uses the
    ``openai`` python client with AssetFeed's base URL. An API key is required.
    It can be provided in the `api_config` dictionary or through the
    ``ASSETFEED_API_KEY`` environment variable. Keys are created at
    https://assetfeed.com/api-keys, and the model is described at
    https://assetfeed.com/models/embeddings. The `openai` python client must be
    installed with `pip install openai`.

    Embeddings have 1024, 512 or 256 dimensions (set with `dims`). A single
    request takes at most 64 inputs, so `embed_many` sends larger lists in
    batches of at most 64. Queries are truncated at 512 tokens and documents at
    1024 tokens. Pass ``input_type="query"`` or ``input_type="document"`` to
    `embed`, `embed_many`, `aembed` or `aembed_many` to say which one is being
    embedded.

    .. code-block:: python

        vectorizer = AssetFeedVectorizer(
            model="assetfeed/assetfeed-embed-v1",
            dims=512,
            api_config={"api_key": "your_api_key"}  # OR set ASSETFEED_API_KEY in your env
        )
        doc_vectors = vectorizer.embed_many(
            ["first document", "second document"], input_type="document"
        )
        query_vector = vectorizer.embed("my question", input_type="query")

        # Asynchronous embedding
        query_vector = await vectorizer.aembed("my question", input_type="query")

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        model: str = "assetfeed/assetfeed-embed-v1",
        dims: int = 1024,
        api_config: dict[str, Any] | None = None,
        dtype: str = "float32",
        cache: "EmbeddingsCache | None" = None,
        **kwargs,
    ):
        """Initialize the AssetFeed vectorizer.

        Args:
            model (str): Model to use for embedding. Defaults to
                'assetfeed/assetfeed-embed-v1'.
            dims (int): Embedding dimensions: 1024, 512 or 256. Defaults to 1024.
            api_config (Optional[Dict], optional): Dictionary containing the
                API key and any additional client options such as `base_url`.
                The API key falls back to the ``ASSETFEED_API_KEY`` environment
                variable when it is missing or empty. Defaults to None.
            dtype (str): the default datatype to use when embedding text as byte arrays.
                Used when setting `as_buffer=True` in calls to embed() and embed_many().
                Defaults to 'float32'.
            cache (Optional[EmbeddingsCache]): Optional EmbeddingsCache instance to cache embeddings for
                better performance with repeated texts. Defaults to None.

        Raises:
            ImportError: If the openai library is not installed.
            ValueError: If the API key is not provided or `dims` is not supported.
            ValueError: If an invalid dtype is provided.
        """
        if dims not in ASSETFEED_DIMENSIONS:
            raise ValueError(
                f"AssetFeed embeddings support dims {ASSETFEED_DIMENSIONS}, got {dims}."
            )
        super().__init__(model=model, dtype=dtype, dims=dims, cache=cache)
        self._initialize_clients(api_config, **kwargs)

    def _initialize_clients(self, api_config: dict[str, Any] | None, **kwargs):
        # Copy so we never mutate the caller's dict.
        api_config = dict(api_config or {})

        try:
            from openai import AsyncOpenAI, OpenAI
        except ImportError:
            raise ImportError(
                "AssetFeed vectorizer requires the openai library. "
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

    def _request_args(
        self, inputs: list[str], kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        kwargs = dict(kwargs)
        input_type = kwargs.pop("input_type", None)
        if input_type is not None:
            if input_type not in ("query", "document"):
                raise TypeError("input_type must be 'query' or 'document'.")
            kwargs["extra_body"] = {
                **kwargs.get("extra_body", {}),
                "input_type": input_type,
            }
        return {
            "input": inputs,
            "model": self.model,
            "dimensions": self.dims,
            "encoding_format": "float",
            **kwargs,
        }

    @staticmethod
    def _check_contents(contents: Any) -> None:
        if not isinstance(contents, list):
            raise TypeError("Must pass in a list of str values to embed.")
        if contents and not isinstance(contents[0], str):
            raise TypeError("Must pass in a list of str values to embed.")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
    )
    def _embed(self, content: str, **kwargs) -> list[float]:
        """Generate a vector embedding for a single text using the AssetFeed API.

        Raises:
            TypeError: If content is not a string
            ValueError: If embedding fails
        """
        if not isinstance(content, str):
            raise TypeError("Must pass in a str value to embed.")
        args = self._request_args([content], kwargs)
        try:
            result = self._client.embeddings.create(**args)
            return result.data[0].embedding
        except Exception as e:
            raise ValueError(f"Embedding text failed: {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
    )
    def _embed_many(
        self, contents: list[str], batch_size: int = 10, **kwargs
    ) -> list[list[float]]:
        """Generate vector embeddings for a batch of texts using the AssetFeed API.

        `batch_size` is capped at 64, the API limit per request.

        Raises:
            TypeError: If contents is not a list of strings
            ValueError: If embedding fails
        """
        self._check_contents(contents)
        batch_size = min(batch_size, ASSETFEED_MAX_BATCH_SIZE)
        embeddings: list[Any] = []
        for batch in self.batchify(contents, batch_size):
            args = self._request_args(batch, kwargs)
            try:
                response = self._client.embeddings.create(**args)
                embeddings += [r.embedding for r in response.data]
            except Exception as e:
                raise ValueError(f"Embedding texts failed: {e}")
        return embeddings

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
    )
    async def _aembed(self, content: str, **kwargs) -> list[float]:
        """Asynchronously generate a vector embedding for a single text.

        Raises:
            TypeError: If content is not a string
            ValueError: If embedding fails
        """
        if not isinstance(content, str):
            raise TypeError("Must pass in a str value to embed.")
        args = self._request_args([content], kwargs)
        try:
            result = await self._aclient.embeddings.create(**args)
            return result.data[0].embedding
        except Exception as e:
            raise ValueError(f"Embedding text failed: {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
    )
    async def _aembed_many(
        self, contents: list[str], batch_size: int = 10, **kwargs
    ) -> list[list[float]]:
        """Asynchronously generate vector embeddings for a batch of texts.

        `batch_size` is capped at 64, the API limit per request.

        Raises:
            TypeError: If contents is not a list of strings
            ValueError: If embedding fails
        """
        self._check_contents(contents)
        batch_size = min(batch_size, ASSETFEED_MAX_BATCH_SIZE)
        embeddings: list[Any] = []
        for batch in self.batchify(contents, batch_size):
            args = self._request_args(batch, kwargs)
            try:
                response = await self._aclient.embeddings.create(**args)
                embeddings += [r.embedding for r in response.data]
            except Exception as e:
                raise ValueError(f"Embedding texts failed: {e}")
        return embeddings

    @property
    def type(self) -> str:
        return "assetfeed"
