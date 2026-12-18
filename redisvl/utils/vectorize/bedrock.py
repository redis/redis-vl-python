import base64
import io
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ConfigDict, PrivateAttr
from tenacity import retry, stop_after_attempt, wait_random_exponential
from tenacity.retry import retry_if_exception

if TYPE_CHECKING:
    from redisvl.extensions.cache.embeddings.embeddings import EmbeddingsCache

from redisvl.utils.vectorize.base import BaseVectorizer

try:
    from PIL import Image
except ImportError:
    _PILLOW_INSTALLED = False
else:
    _PILLOW_INSTALLED = True


def _credential_errors() -> tuple[type[Exception], ...]:
    from botocore.exceptions import (
        CredentialRetrievalError,
        NoCredentialsError,
        PartialCredentialsError,
        SSOTokenLoadError,
        TokenRetrievalError,
        UnauthorizedSSOTokenError,
    )

    return (
        CredentialRetrievalError,
        NoCredentialsError,
        PartialCredentialsError,
        SSOTokenLoadError,
        TokenRetrievalError,
        UnauthorizedSSOTokenError,
    )


def _is_retryable(exc: BaseException) -> bool:
    """Do not retry programming errors or credential and login failures."""
    return not isinstance(exc, (TypeError, *_credential_errors()))


def _image_format(data: bytes) -> str:
    """Nova's `format` for an image, read from its bytes (Nova checks they match)."""
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"GIF8"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise TypeError("Amazon Nova models accept PNG, JPEG, GIF or WEBP images.")


class BedrockVectorizer(BaseVectorizer):
    """The BedrockVectorizer class utilizes Amazon Bedrock's API to generate
    embeddings for text or image data.

    Supply explicit AWS credentials in `api_config` or as constructor keyword
    arguments. When explicit credentials are omitted, each vectorizer uses a
    fresh boto3 session and its default credential chain. The chain can resolve
    credentials from environment variables, shared profiles, AWS IAM Identity
    Center (SSO), assumed IAM roles, containers, or instance metadata, with
    refresh handled by the SDK where supported. The region defaults to
    us-east-1 when neither `aws_region` nor `AWS_REGION` is set.

    Model IDs starting with `amazon.nova` use the Amazon Nova Multimodal
    Embeddings request and response schema, one text or image per request.
    Other model IDs use the Amazon Titan schema.

    The vectorizer supports synchronous operations with batch processing and
    preprocessing capabilities.

    You can optionally enable caching to improve performance when generating
    embeddings for repeated inputs.

    .. code-block:: python

        # Explicit temporary credentials
        vectorizer = BedrockVectorizer(
            model="amazon.titan-embed-text-v2:0",
            api_config={
                "aws_access_key_id": "your_access_key",
                "aws_secret_access_key": "your_secret_key",
                "aws_session_token": "your_session_token",
                "aws_region": "us-east-1"
            }
        )

        # With environment variables and caching
        from redisvl.extensions.cache.embeddings import EmbeddingsCache
        cache = EmbeddingsCache(name="bedrock_embeddings_cache")

        vectorizer = BedrockVectorizer(
            model="amazon.titan-embed-text-v2:0",
            cache=cache
        )

        # First call will compute and cache the embedding
        embedding1 = vectorizer.embed("Hello, world!")

        # Second call will retrieve from cache
        embedding2 = vectorizer.embed("Hello, world!")

        # Generate batch embeddings
        embeddings = vectorizer.embed_many(["Hello", "World"], batch_size=2)

        # Multimodal usage
        from pathlib import Path
        vectorizer = BedrockVectorizer(
            model="amazon.titan-embed-image-v1:0",
            api_config={
                "aws_access_key_id": "your_access_key",
                "aws_secret_access_key": "your_secret_key",
                "aws_region": "us-east-1"
            }
        )
        image_embedding = vectorizer.embed(Path("path/to/your/image.jpg"))

        # Embedding a list of mixed modalities
        embeddings = vectorizer.embed_many(
            ["Hello", "world!", Path("path/to/your/image.jpg")],
            batch_size=2
        )

        # Amazon Nova Multimodal Embeddings, 1024 dimensions
        vectorizer = BedrockVectorizer(
            model="amazon.nova-2-multimodal-embeddings-v1:0",
            embedding_dimension=1024,
        )
        # Content is indexed with the default GENERIC_INDEX purpose
        image_embedding = vectorizer.embed(Path("path/to/your/image.jpg"))
        # A text query for searching image embeddings
        query_embedding = vectorizer.embed(
            "Hello", embedding_purpose="IMAGE_RETRIEVAL"
        )

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _embedding_purpose: str = PrivateAttr(default="GENERIC_INDEX")
    _embedding_dimension: int | None = PrivateAttr(default=None)

    def __init__(
        self,
        model: str = "amazon.titan-embed-text-v2:0",
        api_config: dict[str, str] | None = None,
        dtype: str = "float32",
        cache: "EmbeddingsCache | None" = None,
        *,
        embedding_purpose: str = "GENERIC_INDEX",
        embedding_dimension: int | None = None,
        **kwargs,
    ) -> None:
        """Initialize the AWS Bedrock Vectorizer.

        Args:
            model (str): The Bedrock model ID to use. Defaults to amazon.titan-embed-text-v2:0
            api_config (Optional[Dict[str, str]]): AWS credentials and config.
                Can include: aws_access_key_id, aws_secret_access_key,
                aws_session_token, aws_region. If explicit credentials are omitted,
                boto3 uses its default credential chain.
            dtype (str): the default datatype to use when embedding text as byte arrays.
                Used when setting `as_buffer=True` in calls to embed() and embed_many().
                Defaults to 'float32'.
            cache (Optional[EmbeddingsCache]): Optional EmbeddingsCache instance to cache embeddings for
                better performance with repeated texts. Defaults to None.
            embedding_purpose (str): Amazon Nova `embeddingPurpose`, e.g.
                'GENERIC_INDEX' or 'GENERIC_RETRIEVAL'. Overridable per call with
                `embed(..., embedding_purpose=...)`. Titan models ignore it.
                Defaults to 'GENERIC_INDEX'.
            embedding_dimension (Optional[int]): Amazon Nova `embeddingDimension`
                (256, 384, 1024 or 3072); sets `dims`. Fixed for the vectorizer's
                lifetime. Defaults to None, which uses the model default (3072).

        Raises:
            ValueError: If the explicit key pair is incomplete or empty, a session
                token is supplied without both keys, credential values conflict
                between api_config and keyword arguments, the dtype is invalid, or
                embedding_dimension is set for a model that is not Amazon Nova.
            ImportError: If boto3 is not installed.
            botocore.exceptions.NoCredentialsError: If the SDK cannot find credentials.
            botocore.exceptions.CredentialRetrievalError: If a provider fails to
                retrieve credentials. Other SDK credential and login errors also
                propagate directly.
        """
        super().__init__(model=model, dtype=dtype, cache=cache)
        if embedding_dimension is not None and not self._is_nova:
            raise ValueError(
                "embedding_dimension is only supported for Amazon Nova models."
            )
        # Set before _setup so the dimension probe sends the same parameters.
        self._embedding_purpose = embedding_purpose
        self._embedding_dimension = embedding_dimension
        # Initialize client and set up the model
        self._setup(api_config, **kwargs)

    def embed_image(self, image_path: str, **kwargs) -> list[float] | bytes:
        """Embed an image (from its path on disk) using a Bedrock multimodal model."""
        return self.embed(Path(image_path), **kwargs)

    def _setup(self, api_config: dict[str, Any] | None, **kwargs):
        """Set up the Bedrock client and determine the embedding dimensions."""
        # Initialize client
        self._initialize_client(api_config, **kwargs)
        # Set model dimensions after initialization
        self.dims = self._set_model_dims()

    def _initialize_client(self, api_config: dict[str, Any] | None, **kwargs):
        """
        Set up the Bedrock client with explicit credentials or the default chain.

        Args:
            api_config: Dictionary with AWS credentials and configuration
            **kwargs: Additional arguments to pass to boto3 client

        Raises:
            ImportError: If boto3 is not installed.
            ValueError: If the explicit key pair is incomplete or empty, a session
                token is supplied without both keys, or credential values conflict
                between api_config and keyword arguments.
            botocore.exceptions.CredentialRetrievalError: If a provider fails to
                retrieve credentials during client setup. Other SDK credential
                and login errors also propagate directly.
        """
        try:
            import boto3  # type: ignore
        except ImportError:
            raise ImportError(
                "Amazon Bedrock vectorizer requires boto3. "
                "Please install with `pip install boto3`"
            )

        if api_config is None:
            api_config = {}

        aws_region = api_config.get("aws_region", os.getenv("AWS_REGION", "us-east-1"))

        # Explicit credentials come from api_config and/or constructor kwargs.
        # Environment credentials are deliberately not copied here: when the
        # caller supplies none, boto3 resolves them itself (including refresh).
        credential_names = (
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
        )
        explicit: dict[str, Any] = {}
        for name in credential_names:
            from_config = api_config.get(name)
            from_kwargs = kwargs.pop(name, None)
            if name == "aws_session_token":
                # An empty token means "no token" (long-lived keys).
                from_config = from_config or None
                from_kwargs = from_kwargs or None
            if None not in (from_config, from_kwargs) and from_config != from_kwargs:
                raise ValueError(
                    f"Conflicting values for {name} in api_config and the "
                    "constructor arguments."
                )
            value = from_kwargs if from_config is None else from_config
            # An empty key must not fall through to the default chain, which
            # could silently pick up unrelated credentials.
            if value == "":
                raise ValueError(
                    f"{name} is empty. Omit it to use the default AWS "
                    "credential chain."
                )
            if value is not None:
                explicit[name] = value

        # Static keys must be supplied as a pair, and a session token only
        # makes sense together with them. When no explicit credentials are
        # given, fall back to boto3's default chain (env, SSO, IAM roles...).
        has_key = "aws_access_key_id" in explicit
        has_secret = "aws_secret_access_key" in explicit
        if has_key != has_secret:
            raise ValueError(
                "Both aws_access_key_id and aws_secret_access_key must be provided "
                "together, or neither to use the default AWS credential chain."
            )
        if "aws_session_token" in explicit and not has_key:
            raise ValueError(
                "aws_session_token requires aws_access_key_id and "
                "aws_secret_access_key to be provided as well."
            )

        client_kwargs: dict[str, Any] = {"region_name": aws_region}
        client_kwargs.update(explicit)
        client_kwargs.update(kwargs)

        # Store client as a regular attribute instead of PrivateAttr
        self._client = boto3.session.Session().client(
            "bedrock-runtime", **client_kwargs
        )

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
            embedding = self._embed("dimension check")
            return len(embedding)
        except (KeyError, IndexError) as ke:
            raise ValueError(f"Unexpected response from the Bedrock API: {str(ke)}")
        except _credential_errors():
            raise
        except Exception as e:  # pylint: disable=broad-except
            # fall back (TODO get more specific)
            raise ValueError(f"Error setting embedding model dimensions: {str(e)}")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def _embed(self, content: Any, **kwargs) -> list[float]:
        """
        Generate a vector embedding for a single input using the AWS Bedrock API.

        Args:
            content: Text or PIL.Image.Image or Path to image-file to embed
            **kwargs: Additional parameters to pass to the AWS Bedrock API

        Returns:
            List[float]: Vector embedding as a list of floats

        Raises:
            TypeError: If content is not a string, Path, or PIL.Image.Image
            TypeError: If an image for a Nova model is not PNG, JPEG, GIF or WEBP
            ValueError: If attempting to embed an image with a text model
            ValueError: If embedding fails
        """
        from botocore.exceptions import ValidationError

        purpose = kwargs.pop("embedding_purpose", self._embedding_purpose)
        body = self._request_body(content, purpose)

        try:
            response = self._client.invoke_model(
                modelId=self.model, body=json.dumps(body), **kwargs
            )
            response_body = json.loads(response["body"].read())
            return self._parse_embedding(response_body)
        except ValidationError as e:
            if "Malformed input request" in str(e) and "inputImage" in body:
                raise ValueError("Attempted to embed image with text model.") from e
            raise ValueError(f"Embedding text failed: {e}")
        except _credential_errors():
            raise
        except Exception as e:
            raise ValueError(f"Embedding text failed: {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    def _embed_many(
        self, contents: list[Any], batch_size: int = 10, **kwargs
    ) -> list[list[float]]:
        """
        Generate vector embeddings for a batch of inputs using the AWS Bedrock API.

        Args:
            contents: List of text/images to embed. Images must be Paths to image-file or PIL.Image.Image
            batch_size: Number of inputs to process in each API call
            **kwargs: Additional parameters to pass to the AWS Bedrock API

        Returns:
            List[List[float]]: List of vector embeddings as lists of floats

        Raises:
            TypeError: If `contents` is not a list
            TypeError: If each item in `contents` is not a string, Path, or PIL.Image.Image
            TypeError: If an image for a Nova model is not PNG, JPEG, GIF or WEBP
            ValueError: If attempting to embed an image with a text model
            ValueError: If embedding fails
        """
        from botocore.exceptions import ValidationError

        if not isinstance(contents, list):
            raise TypeError("`contents` must be a list")

        purpose = kwargs.pop("embedding_purpose", self._embedding_purpose)
        try:
            embeddings: list[list[float]] = []

            for batch in self.batchify(contents, batch_size):
                # Process each text in the batch individually since Bedrock
                # doesn't support batch embedding
                batch_embeddings = []
                for content in batch:
                    body = self._request_body(content, purpose)

                    try:
                        response = self._client.invoke_model(
                            modelId=self.model,
                            body=json.dumps(body),
                            **kwargs,
                        )
                    except ValidationError as e:
                        if "Malformed input request" in str(e) and "inputImage" in body:
                            raise ValueError(
                                "Attempted to embed image with text model."
                            ) from e
                        raise e

                    response_body = json.loads(response["body"].read())
                    batch_embeddings.append(self._parse_embedding(response_body))

                embeddings.extend(batch_embeddings)

            return embeddings
        except TypeError:
            raise
        except _credential_errors():
            raise
        except Exception as e:
            raise ValueError(f"Embedding texts failed: {e}")

    @property
    def _is_nova(self) -> bool:
        return self.model.startswith("amazon.nova")

    def _request_body(self, content: Any, purpose: str) -> dict[Any, Any]:
        """Serialize one input in the request schema of the model."""
        if self._is_nova:
            return self._serialize_nova_request_body(content, purpose)
        return self._serialize_request_body(content)

    def _parse_embedding(self, response_body: dict[str, Any]) -> list[float]:
        """Read the embedding from a response in the schema of the model."""
        if self._is_nova:
            # A text or image request returns exactly one entry.
            return response_body["embeddings"][0]["embedding"]
        return response_body["embedding"]

    def _serialize_request_body(
        self, content: Any
    ) -> dict[Literal["inputText", "inputImage"], str]:
        """Serialize the request body for Amazon Titan models."""
        if isinstance(content, str):
            return {"inputText": content}
        return {"inputImage": self._b64encode_image(self._image_bytes(content))}

    def _serialize_nova_request_body(
        self, content: Any, purpose: str
    ) -> dict[str, Any]:
        """Serialize the request body for Amazon Nova models."""
        params: dict[str, Any] = {"embeddingPurpose": purpose}
        if self._embedding_dimension is not None:
            params["embeddingDimension"] = self._embedding_dimension
        if isinstance(content, str):
            # NONE: text over the model's limit fails with the provider's error
            # instead of being cut.
            params["text"] = {"truncationMode": "NONE", "value": content}
        else:
            image = self._image_bytes(content)
            params["image"] = {
                "format": _image_format(image),
                "source": {"bytes": self._b64encode_image(image)},
            }
        return {
            "schemaVersion": "nova-multimodal-embed-v1",
            "taskType": "SINGLE_EMBEDDING",
            "singleEmbeddingParams": params,
        }

    @staticmethod
    def _image_bytes(content: Any) -> bytes:
        """Read a Path to an image file, or encode a PIL image as PNG."""
        if isinstance(content, Path):
            return content.read_bytes()
        if _PILLOW_INSTALLED and isinstance(content, Image.Image):
            bytes_data = io.BytesIO()
            content.save(bytes_data, format="PNG")
            return bytes_data.getvalue()
        raise TypeError(
            "Content must be a string, Path to image-file, or PIL.Image.Image"
        )

    @staticmethod
    def _b64encode_image(bytes_data: bytes) -> str:
        """Encode an image as a base64 string."""
        return base64.b64encode(bytes_data).decode("utf-8")

    @property
    def type(self) -> str:
        return "bedrock"
