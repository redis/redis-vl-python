import asyncio
import os
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict
from tenacity import retry, stop_after_attempt, wait_random_exponential
from tenacity.retry import retry_if_not_exception_type

if TYPE_CHECKING:
    from redisvl.extensions.cache.embeddings.embeddings import EmbeddingsCache

from redisvl.utils.vectorize.base import BaseVectorizer

# ignore that cohere isn't imported
# mypy: disable-error-code="name-defined"


class CohereTextVectorizer(BaseVectorizer):
    """The CohereTextVectorizer class utilizes Cohere's API to generate
    embeddings for text data.

    This vectorizer is designed to interact with Cohere's /embed API,
    requiring an API key for authentication. The key can be provided
    directly in the `api_config` dictionary or through the `COHERE_API_KEY`
    environment variable. User must obtain an API key from Cohere's website
    (https://dashboard.cohere.com/). Additionally, the `cohere` python
    client must be installed with `pip install cohere`.

    The vectorizer supports both synchronous and asynchronous operations,
    allows for batch processing of texts and flexibility in handling
    preprocessing tasks.

    You can optionally enable caching to improve performance when generating
    embeddings for repeated text inputs.

    .. code-block:: python

        from redisvl.utils.vectorize import CohereTextVectorizer

        # Basic usage
        vectorizer = CohereTextVectorizer(
            model="embed-english-v3.0",
            api_config={"api_key": "your-cohere-api-key"} # OR set COHERE_API_KEY in your env
        )
        query_embedding = vectorizer.embed(
            text="your input query text here",
            input_type="search_query"
        )
        doc_embeddings = vectorizer.embed_many(
            texts=["your document text", "more document text"],
            input_type="search_document"
        )

        # With caching enabled
        from redisvl.extensions.cache.embeddings import EmbeddingsCache
        cache = EmbeddingsCache(name="cohere_embeddings_cache")

        vectorizer = CohereTextVectorizer(
            model="embed-english-v3.0",
            api_config={"api_key": "your-cohere-api-key"},
            cache=cache
        )

        # First call will compute and cache the embedding
        embedding1 = vectorizer.embed(
            text="your input query text here",
            input_type="search_query"
        )

        # Second call will retrieve from cache
        embedding2 = vectorizer.embed(
            text="your input query text here",
            input_type="search_query"
        )

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        model: str = "embed-english-v3.0",
        api_config: dict[str, Any] | None = None,
        dtype: str = "float32",
        cache: "EmbeddingsCache | None" = None,
        **kwargs,
    ):
        """Initialize the Cohere vectorizer.

        Visit https://cohere.ai/embed to learn about embeddings.

        Args:
            model (str): Model to use for embedding. Defaults to 'embed-english-v3.0'.
            api_config (Optional[Dict], optional): Dictionary containing the API key.
                Missing or empty keys fall back to the
                ``COHERE_API_KEY`` environment variable. Defaults to None.
            dtype (str): the default datatype to use when embedding text as byte arrays.
                Used when setting `as_buffer=True` in calls to embed() and embed_many().
                'float32' will use Cohere's float embeddings, 'int8' and 'uint8' will map
                to Cohere's corresponding embedding types. Defaults to 'float32'.
            cache (Optional[EmbeddingsCache]): Optional EmbeddingsCache instance to cache embeddings for
                better performance with repeated texts. Defaults to None.
            **kwargs: Passed to the Cohere ``Client`` and ``AsyncClient``, for
                example ``timeout`` or ``base_url``. A custom ``httpx_client`` is
                synchronous, so it goes to the sync client only and the async
                methods fall back to it; pass ``async_httpx_client`` (an
                ``httpx.AsyncClient``) to give the async client its own.

        Raises:
            ImportError: If the cohere library is not installed.
            ValueError: If the API key is not provided.
            ValueError: If an invalid dtype is provided.
        """
        super().__init__(model=model, dtype=dtype, cache=cache)
        # Initialize client and set up the model
        self._setup(api_config, **kwargs)

    def _setup(self, api_config: dict[str, Any] | None, **kwargs):
        """Set up the Cohere client and determine the embedding dimensions."""
        # Initialize client
        self._initialize_client(api_config, **kwargs)
        # Set model dimensions after initialization
        self.dims = self._set_model_dims()

    def _initialize_client(self, api_config: dict[str, Any] | None, **kwargs):
        """
        Setup the Cohere client using the provided API key or an
        environment variable.

        Args:
            api_config: Dictionary with API configuration options
            **kwargs: Additional arguments to pass to the Cohere clients; see
                ``__init__`` for ``httpx_client`` and ``async_httpx_client``.

        Raises:
            ImportError: If the cohere library is not installed
            ValueError: If no API key is provided
        """
        if api_config is None:
            api_config = {}

        # Dynamic import of the cohere module
        try:
            from cohere import AsyncClient, Client
        except ImportError:
            raise ImportError(
                "Cohere vectorizer requires the cohere library. "
                "Please install with `pip install cohere`"
            )

        api_key = (api_config or {}).get("api_key") or os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError(
                "Cohere API key is required. "
                "Provide it in api_config or set the COHERE_API_KEY environment variable."
            )

        async_httpx_client = kwargs.pop("async_httpx_client", None)
        self._client = Client(api_key=api_key, client_name="redisvl", **kwargs)

        # A user-supplied httpx_client is sync and can't be awaited, so without
        # an async one the async methods keep falling back to the sync client.
        self._aclient_factory: Callable[[], Any] | None = None
        self._aclient: Any = None
        self._aclient_loop: asyncio.AbstractEventLoop | None = None
        # A user-supplied async httpx client is bound to the caller's loop, so
        # it is created once and never rebuilt.
        self._aclient_rebuild_on_new_loop = async_httpx_client is None
        if kwargs.get("httpx_client") is None or async_httpx_client is not None:
            async_kwargs = dict(kwargs)
            if async_httpx_client is not None:
                async_kwargs["httpx_client"] = async_httpx_client
            self._aclient_factory = lambda: AsyncClient(
                api_key=api_key, client_name="redisvl", **async_kwargs
            )

    def _get_aclient(self) -> Any:
        """Return the async Cohere client, or ``None`` if async is disabled.

        The client's HTTP connection pool is tied to the event loop it was
        created on, so a vectorizer that outlives a loop gets a fresh client
        on the next one rather than ``Event loop is closed`` errors.
        """
        if self._aclient_factory is None:
            return None
        loop = asyncio.get_running_loop()
        if self._aclient is None or (
            self._aclient_rebuild_on_new_loop and self._aclient_loop is not loop
        ):
            self._aclient = self._aclient_factory()
            self._aclient_loop = loop
        return self._aclient

    def _set_model_dims(self) -> int:
        """
        Determine the dimensionality of the embedding model by making a test call.

        Returns:
            int: Dimensionality of the embedding model

        Raises:
            ValueError: If embedding dimensions cannot be determined
        """
        try:
            # Call the protected _embed method to avoid caching this test embedding
            embedding = self._embed("dimension check", input_type="search_document")
            return len(embedding)
        except (KeyError, IndexError) as ke:
            raise ValueError(f"Unexpected response from the Cohere API: {str(ke)}")
        except Exception as e:  # pylint: disable=broad-except
            # fall back (TODO get more specific)
            raise ValueError(f"Error setting embedding model dimensions: {str(e)}")

    def _get_cohere_embedding_type(self, dtype: str) -> list[str]:
        """
        Map dtype to appropriate Cohere embedding_types value.

        Args:
            dtype: The data type to map to Cohere embedding types

        Returns:
            List of embedding type strings compatible with Cohere API
        """
        # check_dtype accepts any case and keeps the value as given.
        dtype = dtype.lower()
        if dtype == "int8":
            return ["int8"]
        elif dtype == "uint8":
            return ["uint8"]
        else:
            return ["float"]

    def _validate_input_type(self, input_type) -> None:
        """
        Validate that a proper input_type parameter was provided.

        Args:
            input_type: The input type parameter to validate

        Raises:
            TypeError: If input_type is not a string
        """
        if not isinstance(input_type, str):
            raise TypeError(
                "Must pass in a str value for cohere embedding input_type. "
                "See https://docs.cohere.com/reference/embed."
            )

    def _prepare_request(self, kwargs: dict[str, Any]) -> tuple[str, list[str]]:
        """
        Pop and validate input_type, drop any embedding_types override, and map
        the vectorizer dtype to Cohere embedding_types.

        Args:
            kwargs: Keyword arguments for the Cohere API; modified in place.

        Returns:
            Tuple of (input_type, embedding_types)

        Raises:
            TypeError: If input_type is not provided as a string
        """
        input_type = kwargs.pop("input_type", None)
        self._validate_input_type(input_type)

        # Check if embedding_types was provided and warn user
        if "embedding_types" in kwargs:
            warnings.warn(
                "The 'embedding_types' parameter is not supported in CohereTextVectorizer. "
                "Please use the 'dtype' parameter instead. Your 'embedding_types' value will be ignored.",
                UserWarning,
                stacklevel=3,
            )
            kwargs.pop("embedding_types")

        # Map dtype to appropriate embedding_type
        return input_type, self._get_cohere_embedding_type(self.dtype)

    @staticmethod
    def _extract_embeddings(response: Any, embedding_types: list[str]) -> list[Any]:
        """Extract the embeddings matching embedding_types from a Cohere response."""
        embed_type = embedding_types[0]
        if hasattr(response.embeddings, embed_type):
            return getattr(response.embeddings, embed_type)
        # Fallback for older API versions
        return response.embeddings

    @staticmethod
    def _validate_contents(contents: Any) -> None:
        if not isinstance(contents, list):
            raise TypeError("Must pass in a list of str values to embed.")
        if contents and not isinstance(contents[0], str):
            raise TypeError("Must pass in a list of str values to embed.")

    def _embed(self, content: str, **kwargs) -> list[float | int]:
        """
        Generate a vector embedding for a single text using the Cohere API.

        Args:
            content: Text to embed
            **kwargs: Additional parameters to pass to the Cohere API,
                      must include 'input_type'

        Returns:
            Union[List[float], List[int], bytes]:
            - If as_buffer=True: Returns a bytes object
            - If as_buffer=False:
              - For dtype="float32": Returns a list of floats
              - For dtype="int8" or "uint8": Returns a list of integers

        Raises:
            TypeError: If content is not a string or input_type is not provided
            ValueError: If embedding fails
        """
        if not isinstance(content, str):
            raise TypeError("Must pass in a str value to embed.")

        input_type, embedding_types = self._prepare_request(kwargs)

        try:
            response = self._client.embed(
                texts=[content],
                model=self.model,
                input_type=input_type,
                embedding_types=embedding_types,
                **kwargs,
            )
            return self._extract_embeddings(response, embedding_types)[0]
        except Exception as e:
            raise ValueError(f"Embedding text failed: {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
        reraise=True,
    )
    def _embed_many(
        self,
        contents: list[str],
        batch_size: int = 10,
        **kwargs,
    ) -> list[list[float | int]]:
        """
        Generate vector embeddings for a batch of texts using the Cohere API.

        Args:
            contents: List of texts to embed
            batch_size: Number of texts to process in each API call
            **kwargs: Additional parameters to pass to the Cohere API,
                      must include 'input_type'

        Returns:
            List[List[Union[float, int]]]: List of vector embeddings

        Raises:
            TypeError: If contents is not a list of strings or input_type is not provided
            ValueError: If embedding fails
        """
        self._validate_contents(contents)
        input_type, embedding_types = self._prepare_request(kwargs)

        embeddings: list[Any] = []
        for batch in self.batchify(contents, batch_size):
            try:
                response = self._client.embed(
                    texts=batch,
                    model=self.model,
                    input_type=input_type,
                    embedding_types=embedding_types,
                    **kwargs,
                )
                embeddings.extend(self._extract_embeddings(response, embedding_types))
            except Exception as e:
                raise ValueError(f"Embedding texts failed: {e}")

        return embeddings

    async def _aembed(self, content: str, **kwargs) -> list[float | int]:
        """
        Asynchronously generate a vector embedding for a single text using the
        Cohere API.

        Args:
            content: Text to embed
            **kwargs: Additional parameters to pass to the Cohere API,
                      must include 'input_type'

        Returns:
            List[Union[float, int]]: Vector embedding

        Raises:
            TypeError: If content is not a string or input_type is not provided
            ValueError: If embedding fails
        """
        aclient = self._get_aclient()
        if aclient is None:
            return await super()._aembed(content, **kwargs)

        if not isinstance(content, str):
            raise TypeError("Must pass in a str value to embed.")

        input_type, embedding_types = self._prepare_request(kwargs)

        try:
            response = await aclient.embed(
                texts=[content],
                model=self.model,
                input_type=input_type,
                embedding_types=embedding_types,
                **kwargs,
            )
            return self._extract_embeddings(response, embedding_types)[0]
        except Exception as e:
            raise ValueError(f"Embedding text failed: {e}")

    async def _aembed_many(
        self,
        contents: list[str],
        batch_size: int = 10,
        **kwargs,
    ) -> list[list[float | int]]:
        """
        Asynchronously generate vector embeddings for a batch of texts using
        the Cohere API.

        Args:
            contents: List of texts to embed
            batch_size: Number of texts to process in each API call
            **kwargs: Additional parameters to pass to the Cohere API,
                      must include 'input_type'

        Returns:
            List[List[Union[float, int]]]: List of vector embeddings

        Raises:
            TypeError: If contents is not a list of strings or input_type is not provided
            ValueError: If embedding fails
        """
        aclient = self._get_aclient()
        if aclient is None:
            return await super()._aembed_many(contents, batch_size=batch_size, **kwargs)
        return await self._aembed_many_with(aclient, contents, batch_size, **kwargs)

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_not_exception_type(TypeError),
        reraise=True,
    )
    async def _aembed_many_with(
        self, aclient: Any, contents: list[str], batch_size: int, **kwargs
    ) -> list[list[float | int]]:
        """Embed a batch of texts with the async Cohere client, with retries."""
        self._validate_contents(contents)
        input_type, embedding_types = self._prepare_request(kwargs)

        embeddings: list[Any] = []
        for batch in self.batchify(contents, batch_size):
            try:
                response = await aclient.embed(
                    texts=batch,
                    model=self.model,
                    input_type=input_type,
                    embedding_types=embedding_types,
                    **kwargs,
                )
                embeddings.extend(self._extract_embeddings(response, embedding_types))
            except Exception as e:
                raise ValueError(f"Embedding texts failed: {e}")

        return embeddings

    @property
    def type(self) -> str:
        return "cohere"
