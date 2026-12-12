import json
import logging
import mimetypes
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict, ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from redisvl.utils.vectorize.base import BaseVectorizer, image_to_png

if TYPE_CHECKING:
    from redisvl.extensions.cache.embeddings.embeddings import EmbeddingsCache

try:
    from PIL.Image import Image
except ImportError:
    _PILLOW_INSTALLED = False
else:
    _PILLOW_INSTALLED = True

logger = logging.getLogger(__name__)

# Models that embed images and video. Every other model is text-only.
_MULTIMODAL_MODEL_PREFIX = "gemini-embedding-2"

# Image formats Google lists for gemini-embedding-2 that ``mimetypes`` does not
# know on every platform.
_EXTRA_MIME_TYPES = {
    ".avif": "image/avif",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".webp": "image/webp",
}

# From this google-genai release, embed_content sends several contents for a
# Gemini model on Vertex AI to the batchEmbedContents endpoint. Earlier
# releases send them to embedContent, which takes one content per request.
_VERTEX_BATCH_EMBED_SDK_VERSION = (3, 4)

# The status codes the google-genai SDK itself treats as retryable: request
# timeout, rate limiting and server-side faults. Every other API error (a bad
# key, a missing permission, an invalid argument) fails the same way on retry.
_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _is_retryable(error: BaseException) -> bool:
    """Return whether a failed embed call is worth retrying.

    Only errors known to fail the same way every time are refused. Timeouts,
    dropped connections and anything else the SDK raises are retried, because
    the transports beneath it (requests, httpx, aiohttp and google-auth's
    token refresh) vary between SDK versions and raise different exception
    types for the same transient failure.
    """
    # Every google-genai release depends on google-auth, and the constructor
    # has already imported both.
    from google.auth.exceptions import DefaultCredentialsError, RefreshError
    from google.genai.errors import APIError

    # Invalid input to embed, or an invalid per-call config option.
    if isinstance(error, (TypeError, ValidationError)):
        return False
    if isinstance(error, APIError):
        return error.code in _TRANSIENT_STATUS_CODES
    if isinstance(error, DefaultCredentialsError):  # no credentials found
        return False
    if isinstance(error, RefreshError):
        # Rejected credentials, unless google-auth marks the failure (say, a
        # token endpoint returning 503) as temporary.
        return getattr(error, "retryable", False)
    if isinstance(error, ValueError) and not isinstance(error, OSError):
        # google-genai raises ValueError for a request it won't send to this
        # backend, which fails the same way on every retry. A truncated or
        # garbled response body that fails to decode can succeed on retry,
        # though. Connection failures (OSError) stay retried even when they
        # are ValueErrors too, as aiohttp's certificate error is.
        return isinstance(error, (json.JSONDecodeError, UnicodeDecodeError))
    return True


def _release(version: str) -> tuple[int, ...]:
    """Return the major and minor numbers of a version string."""
    return tuple(int(number) for number in re.findall(r"\d+", version)[:2])


_retry_unless_permanent = retry(
    wait=wait_random_exponential(min=1, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception(_is_retryable),
    reraise=True,
)


class GoogleGenAIVectorizer(BaseVectorizer):
    """The GoogleGenAIVectorizer creates embeddings with Google's `google-genai`
    SDK, the supported replacement for the deprecated Vertex AI model-garden SDK
    used by :class:`VertexAIVectorizer`.

    One client, two backends. `google-genai` reaches both of Google's embedding
    backends; this vectorizer auto-selects one from your config/environment (or an
    explicit override):

    - **Vertex AI / Gemini Enterprise** (GCP project auth) — for existing Vertex users.
    - **Gemini Developer API** (a single API key) — the simplest way to get started.

    Credentials are resolved in this order (explicit beats ambient):

    1. Explicit override — ``api_config={"backend": "vertex" | "gemini"}``.
    2. Explicit creds in ``api_config`` — ``api_key`` selects Gemini; ``project_id``
       (+ ``location``) selects Vertex.
    3. Environment — a project (``GOOGLE_CLOUD_PROJECT`` | ``GCP_PROJECT_ID`` with
       ``GOOGLE_CLOUD_LOCATION`` | ``GCP_LOCATION`` and Application Default
       Credentials via ``GOOGLE_APPLICATION_CREDENTIALS``) selects Vertex; otherwise
       ``GEMINI_API_KEY`` | ``GOOGLE_API_KEY`` selects Gemini. If both a project and a
       key are present, Vertex wins.

    Install the client with ``pip install redisvl[google-genai]``.

    .. note::
        The default model ``gemini-embedding-001`` returns **3072-dimensional**
        vectors (≈4× the width of the legacy ``textembedding-gecko``, so ≈4× the
        index memory). A reduced ``output_dimensionality`` returns shorter vectors that
        Google does **not** re-normalize; this is invisible under the COSINE metric
        (scale-invariant) but matters for inner-product / L2 — normalize yourself if your
        index needs it. Embeddings from different models (or dimensions) are not
        interchangeable — reindex when you change them.

    .. code-block:: python

        # Vertex AI backend
        from redisvl.utils.vectorize import GoogleGenAIVectorizer

        vectorizer = GoogleGenAIVectorizer(
            model="gemini-embedding-001",
            api_config={
                "project_id": "your-gcp-project",  # or set GOOGLE_CLOUD_PROJECT
                "location": "us-central1",         # or set GOOGLE_CLOUD_LOCATION
            },
        )
        embedding = vectorizer.embed("Hello, world!")

        # Gemini Developer API backend
        vectorizer = GoogleGenAIVectorizer(
            model="gemini-embedding-001",
            api_config={"api_key": "your-gemini-api-key"},  # or set GEMINI_API_KEY
        )

        # Reduced dimensions (Matryoshka) + caching
        from redisvl.extensions.cache.embeddings import EmbeddingsCache

        vectorizer = GoogleGenAIVectorizer(
            model="gemini-embedding-001",
            output_dimensionality=768,
            cache=EmbeddingsCache(name="genai_embeddings_cache"),
        )

        # Asynchronous batch embedding
        embeddings = await vectorizer.aembed_many(
            ["Hello, world!", "How are you?"], batch_size=2
        )

    Multimodal models (``gemini-embedding-2``) also embed images and video, on
    both backends. Each input is one modality and gets its own vector:

    - a ``PIL.Image.Image`` (sent as PNG; requires ``pip install pillow``),
    - a ``pathlib.Path`` to an image or video file (sent as the file's bytes,
      with the MIME type guessed from the file extension),
    - a ``google.genai.types.Part``, passed through as is (for example
      ``Part.from_uri(...)`` for a ``gs://`` file on Vertex AI).

    Text-only models raise ``TypeError`` for these inputs before any API call.
    On Vertex AI, ``gemini-embedding-2`` is served from the ``global``, ``us``
    and ``eu`` locations; ``us`` and ``eu`` need google-genai 1.72.0 or later,
    because earlier releases send them to a host that rejects the request.
    With google-genai older than 3.4.0, each input is sent there in its own
    request, because those releases accept only one content per request for
    this model on Vertex AI.
    Google's limits apply to each input, for example a video of up to 120
    seconds, or 80 seconds with audio on Vertex AI; there is no client-side
    chunking.
    With ``gemini-embedding-2``, you can pass multiple images or videos as
    separate inputs to ``embed_many`` with the default ``batch_size``; each
    input gets its own embedding.

    .. code-block:: python

        vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2")

        image_embedding = vectorizer.embed_image("path/to/your/image.png")
        video_embedding = vectorizer.embed_video("path/to/your/video.mp4")

        from pathlib import Path
        from PIL import Image

        embeddings = vectorizer.embed_many(
            ["a photo of a cat", Image.open("cat.jpg"), Path("cat.mp4")]
        )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        api_config: dict[str, Any] | None = None,
        dtype: str = "float32",
        cache: "EmbeddingsCache | None" = None,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
        **kwargs,
    ):
        """Initialize the Google GenAI vectorizer.

        Args:
            model (str): The embedding model to use. Defaults to
                'gemini-embedding-001', which works on both backends.
            api_config (Optional[Dict]): Auth/client configuration. Recognized keys:
                ``backend`` ("vertex"|"gemini"), ``project_id``, ``location``,
                ``credentials`` (Vertex), and ``api_key`` (Gemini). Model-behavior
                options are the ``task_type``/``output_dimensionality`` arguments
                below, not ``api_config`` keys. Defaults to None.
            dtype (str): The default datatype to use when embedding text as byte
                arrays. Used when setting ``as_buffer=True``. Defaults to 'float32'.
            cache (Optional[EmbeddingsCache]): Optional cache for repeated inputs.
            task_type (Optional[str]): Default embedding task type (e.g.
                'RETRIEVAL_DOCUMENT', 'RETRIEVAL_QUERY'). Overridable per call.
                Google documents ``task_type`` as unsupported on
                ``gemini-embedding-2``, so setting it with that model logs a
                warning; put task instructions in the text instead.
            output_dimensionality (Optional[int]): Request shorter (Matryoshka)
                embeddings of this width; sets ``dims`` accordingly. Fixed for the
                vectorizer's lifetime (cannot be overridden per call). Note Google does
                not re-normalize reduced vectors.
            **kwargs: Additional arguments forwarded to ``google.genai.Client``
                (e.g. ``http_options``).

        Raises:
            ImportError: If the google-genai library is not installed.
            ValueError: If a backend cannot be resolved, or an invalid dtype is given.
        """
        super().__init__(model=model, dtype=dtype, cache=cache)
        self._setup(api_config, task_type, output_dimensionality, **kwargs)

    def _setup(
        self,
        api_config: dict[str, Any] | None,
        task_type: str | None,
        output_dimensionality: int | None,
        **kwargs,
    ):
        """Build the default embed config, initialize the client, and set dims."""
        # Default embed config is set BEFORE _set_model_dims so the dimension-probe
        # embed uses the same config (e.g. output_dimensionality) as real calls.
        self._embed_config: dict[str, Any] = {}
        if task_type is not None:
            self._warn_if_task_type_ignored()
            self._embed_config["task_type"] = task_type
        if output_dimensionality is not None:
            self._embed_config["output_dimensionality"] = output_dimensionality

        self._initialize_client(api_config, **kwargs)
        self.dims = self._set_model_dims()

    def _initialize_client(self, api_config: dict[str, Any] | None, **kwargs):
        """Resolve the backend and construct a single google-genai client.

        Raises:
            ImportError: If the google-genai library is not installed.
            ValueError: If no backend can be resolved from config or environment.
        """
        # Copy so we never mutate the caller's dict.
        api_config = dict(api_config or {})

        try:
            from google import genai
            from google.genai.types import Content, EmbedContentConfig, Part
        except ImportError:
            raise ImportError(
                "GoogleGenAIVectorizer requires the google-genai library. "
                "Please install with `pip install redisvl[google-genai]`"
            )

        self._sdk_batches_on_vertex = (
            _release(getattr(genai, "__version__", "0"))
            >= _VERTEX_BATCH_EMBED_SDK_VERSION
        )
        self._config_cls = EmbedContentConfig
        self._content_cls = Content
        self._part_cls = Part
        backend = self._resolve_backend(api_config)

        if backend == "vertex":
            project = (
                api_config.get("project_id")
                or os.getenv("GOOGLE_CLOUD_PROJECT")
                or os.getenv("GCP_PROJECT_ID")
            )
            location = (
                api_config.get("location")
                or os.getenv("GOOGLE_CLOUD_LOCATION")
                or os.getenv("GCP_LOCATION")
            )
            if not location:
                raise ValueError(
                    "Vertex AI backend selected but no location was provided. "
                    "Set api_config['location'] or the GOOGLE_CLOUD_LOCATION "
                    "(or GCP_LOCATION) environment variable."
                )
            self._client = genai.Client(
                vertexai=True,
                project=project,
                location=location,
                credentials=api_config.get("credentials"),
                **kwargs,
            )
        else:
            api_key = (
                api_config.get("api_key")
                or os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
            )
            self._client = genai.Client(api_key=api_key, **kwargs)

        self._backend = backend

    @staticmethod
    def _resolve_backend(api_config: dict[str, Any]) -> str:
        """Return 'vertex' or 'gemini' using explicit-beats-ambient precedence."""
        # 1. Explicit override.
        explicit = api_config.get("backend")
        if explicit is not None:
            if explicit not in ("vertex", "gemini"):
                raise ValueError(
                    f"Invalid api_config['backend']: {explicit!r}. "
                    "Must be 'vertex' or 'gemini'."
                )
            return explicit
        if "vertexai" in api_config:
            return "vertex" if api_config["vertexai"] else "gemini"

        # 2. Explicit credentials in api_config.
        if api_config.get("api_key"):
            return "gemini"
        if api_config.get("project_id"):
            return "vertex"

        # 3. Ambient environment (project beats key).
        if os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT_ID"):
            return "vertex"
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"

        raise ValueError(
            "Could not resolve a Google backend. Provide Vertex AI config "
            "(api_config={'project_id': ..., 'location': ...} or set "
            "GOOGLE_CLOUD_PROJECT/GOOGLE_CLOUD_LOCATION [or GCP_PROJECT_ID/GCP_LOCATION] "
            "with Application Default Credentials), or a Gemini Developer API key "
            "(api_config={'api_key': ...} or set GEMINI_API_KEY/GOOGLE_API_KEY)."
        )

    @property
    def backend(self) -> str:
        """The resolved backend: 'vertex' or 'gemini'."""
        return self._backend

    @property
    def is_multimodal(self) -> bool:
        """Whether the configured model embeds images and video."""
        return self.model.rsplit("/", 1)[-1].startswith(_MULTIMODAL_MODEL_PREFIX)

    def embed_image(self, image_path: str, **kwargs) -> list[float] | bytes:
        """Embed an image (from its path on disk) using a multimodal model.

        Raises:
            TypeError: If the model is not multimodal, or the file extension is
                not an image type.
            FileNotFoundError: If there is no file at ``image_path``.
        """
        path = Path(image_path)
        self._media_mime_type(path, ("image",))
        return self.embed(path, **kwargs)

    def embed_video(self, video_path: str, **kwargs) -> list[float] | bytes:
        """Embed a video (from its path on disk) using a multimodal model.

        Raises:
            TypeError: If the model is not multimodal, or the file extension is
                not a video type.
            FileNotFoundError: If there is no file at ``video_path``.
        """
        path = Path(video_path)
        self._media_mime_type(path, ("video",))
        return self.embed(path, **kwargs)

    @staticmethod
    def _media_mime_type(
        path: Path, kinds: tuple[str, ...] = ("image", "video")
    ) -> str:
        """Return a file's MIME type, checking it is one of ``kinds``.

        Raises:
            TypeError: If the MIME type guessed from the extension is not one
                of ``kinds`` (for example ``image/*``).
        """
        mime_type = GoogleGenAIVectorizer._guess_mime_type(path)
        if not mime_type or mime_type.split("/")[0] not in kinds:
            raise TypeError(
                f"Cannot embed {path.name!r} as {' or '.join(kinds)}: its MIME "
                f"type is {mime_type or 'unknown'}."
            )
        return mime_type

    @staticmethod
    def _guess_mime_type(path: Path) -> str | None:
        """Guess a file's MIME type from its extension."""
        extra = _EXTRA_MIME_TYPES.get(path.suffix.lower())
        return extra or mimetypes.guess_type(path.name)[0]

    def _warn_if_task_type_ignored(self) -> None:
        """Warn that ``task_type`` is documented as unsupported on this model."""
        if self.is_multimodal:
            logger.warning(
                f"task_type is not supported on {self.model} according to "
                "Google's documentation and may have no effect; put task "
                "instructions in the text instead."
            )

    def _one_content_per_request(self) -> bool:
        """Whether each request may carry only one content.

        This follows the installed google-genai. On Vertex AI, releases before
        3.4.0 send Gemini embedding models other than ``gemini-embedding-001``
        (for example ``gemini-embedding-2``), and MaaS models, to the
        ``embedContent`` endpoint, which accepts one content per request. From
        3.4.0 they send several contents for a Gemini model to
        ``batchEmbedContents``, and only MaaS models take one at a time.
        """
        if self._backend != "vertex":
            return False
        if self._sdk_batches_on_vertex:
            return "maas" in self.model.rsplit("/", 1)[-1]
        return (
            "gemini" in self.model and self.model != "gemini-embedding-001"
        ) or "maas" in self.model

    def _set_model_dims(self) -> int:
        """Determine embedding dimensionality via a single probe embed."""
        try:
            embedding = self._embed("dimension check")
            return len(embedding)
        except (KeyError, IndexError, AttributeError) as e:
            raise ValueError(f"Unexpected response from the Google GenAI API: {e}")
        except Exception as e:  # pylint: disable=broad-except
            # Avoid interpolating provider/transport errors, which can embed
            # credentials, into the message. Chain the original for debugging.
            raise ValueError(
                "Error setting embedding model dimensions with the Google GenAI API. "
                "Verify the model name, backend selection, and credentials."
            ) from e

    def _build_config(self, extra: dict[str, Any]) -> Any:
        """Merge stored config defaults with per-call kwargs into an EmbedContentConfig.

        ``output_dimensionality`` is fixed at construction (it determines ``self.dims``),
        so it cannot be overridden per call — that would desync returned embeddings from
        the index's vector width. Other fields (e.g. ``task_type``) may vary per call.
        """
        if "output_dimensionality" in extra:
            raise TypeError(
                "output_dimensionality cannot be overridden per call; set it on the "
                "GoogleGenAIVectorizer(...) constructor instead (it determines dims)."
            )
        if "task_type" in extra:
            self._warn_if_task_type_ignored()
        merged = {**self._embed_config, **extra}
        return self._config_cls(**merged) if merged else None

    @staticmethod
    def _embeddings_from_response(response: Any, expected: int) -> list:
        """Return the response embeddings, guarding against None / count mismatch."""
        embeddings = response.embeddings
        if not embeddings or len(embeddings) != expected:
            count = 0 if not embeddings else len(embeddings)
            raise ValueError(
                f"Google GenAI API returned {count} embedding(s) for {expected} "
                "input(s)."
            )
        return embeddings

    @staticmethod
    def _values(embedding: Any) -> list[float]:
        """Return an embedding's raw values, guarding against a null payload."""
        if embedding.values is None:
            raise ValueError("No embedding returned from the Google GenAI API.")
        return list(embedding.values)

    def _is_media(self, content: Any) -> bool:
        """Whether ``content`` is an image, video or other non-text input."""
        if isinstance(content, self._part_cls):
            return content.text is None
        return isinstance(content, Path) or (
            _PILLOW_INSTALLED and isinstance(content, Image)
        )

    def _validate_item(self, content: Any) -> None:
        """Check one input's type, and that the model can embed it.

        Raises:
            TypeError: For an unsupported type, or a media input on a text-only
                model. Raised before any API call, and never retried.
        """
        if isinstance(content, str):
            return
        if not self._is_media(content) and not isinstance(content, self._part_cls):
            raise TypeError(
                "Input content must be a string, PIL.Image.Image, pathlib.Path "
                f"or google.genai.types.Part to embed, got {type(content)}"
            )
        if self._is_media(content) and not self.is_multimodal:
            raise TypeError(
                f"Cannot embed {type(content).__name__} input with {self.model}: "
                "image and video input needs a multimodal model such as "
                "gemini-embedding-2."
            )
        if isinstance(content, Path):
            self._media_mime_type(content)
            if not content.is_file():
                # Checked before any request, so a batch with a missing file
                # fails at once instead of after its earlier inputs are sent.
                raise FileNotFoundError(f"No such file: {str(content)!r}")

    def _validate_many(self, contents: list[Any]) -> None:
        """Validate batch input without masking the validation error."""
        if not isinstance(contents, list):
            raise TypeError(
                f"Input contents must be a list to embed, got {type(contents)}"
            )
        for content in contents:
            self._validate_item(content)

    def _to_part(self, content: Any) -> Any:
        """Convert one validated input to a ``Part``."""
        if isinstance(content, self._part_cls):
            return content
        if isinstance(content, str):
            return self._part_cls(text=content)
        if isinstance(content, Path):
            return self._part_cls.from_bytes(
                data=content.read_bytes(), mime_type=self._media_mime_type(content)
            )
        # A PIL image, sent as the same PNG bytes as the base class's cache key.
        return self._part_cls.from_bytes(
            data=image_to_png(content), mime_type="image/png"
        )

    def _batch_contents(self, batch: list[Any]) -> list[Any]:
        """Wrap each input in its own ``Content``.

        A plain list of strings is not guaranteed to map to one embedding per
        string: ``gemini-embedding-2`` aggregates it into a single vector.
        One ``Content`` per input yields one embedding per input on all models.
        """
        return [self._content_cls(parts=[self._to_part(item)]) for item in batch]

    def _single_contents(self, content: Any) -> Any:
        """Return the ``contents`` argument for a single input.

        Strings are sent as is, as before multimodal support; any other input
        becomes one ``Content`` holding one ``Part``.
        """
        self._validate_item(content)
        if isinstance(content, str):
            return content
        return self._batch_contents([content])

    def _request_batch_size(self, batch_size: int) -> int:
        """Return the number of inputs to send per request."""
        return 1 if self._one_content_per_request() else batch_size

    def _serialize_for_cache(self, content: Any) -> bytes | str:
        """Convert content to a cacheable format.

        A ``Part`` is keyed on everything the request sends for it, such as
        ``video_metadata`` and ``media_resolution``: its JSON form, followed
        by its inline bytes if it holds any.
        """
        if isinstance(content, self._part_cls):
            inline = content.inline_data
            if inline is not None and inline.data is not None:
                fields = content.model_dump_json(
                    exclude={"inline_data": {"data"}}, exclude_none=True
                )
                return fields.encode() + b"\x00" + inline.data
            return content.model_dump_json(exclude_none=True)
        return super()._serialize_for_cache(content)

    @_retry_unless_permanent
    def _request(self, contents: Any, config: Any) -> Any:
        """Send one embed request, retrying transient provider failures.

        Retrying per request means a failure re-sends only the failed request,
        not the requests of a batch that already succeeded.
        """
        return self._client.models.embed_content(
            model=self.model, contents=contents, config=config
        )

    @_retry_unless_permanent
    async def _arequest(self, contents: Any, config: Any) -> Any:
        """Asynchronously send one embed request, retrying transient failures."""
        return await self._client.aio.models.embed_content(
            model=self.model, contents=contents, config=config
        )

    def _embed(self, content: Any, **kwargs) -> list[float]:
        """Generate a vector embedding for a single input."""
        contents = self._single_contents(content)
        config = self._build_config(kwargs)
        response = self._request(contents, config)
        embeddings = self._embeddings_from_response(response, 1)
        return self._values(embeddings[0])

    def _embed_many(
        self, contents: list[Any], batch_size: int = 10, **kwargs
    ) -> list[list[float]]:
        """Generate vector embeddings for a batch of inputs."""
        self._validate_many(contents)
        config = self._build_config(kwargs)
        embeddings: list[list[float]] = []
        for batch in self.batchify(contents, self._request_batch_size(batch_size)):
            response = self._request(self._batch_contents(batch), config)
            batch_embeddings = self._embeddings_from_response(response, len(batch))
            embeddings.extend(self._values(e) for e in batch_embeddings)
        return embeddings

    async def _aembed(self, content: Any, **kwargs) -> list[float]:
        """Asynchronously generate a vector embedding for a single input."""
        contents = self._single_contents(content)
        config = self._build_config(kwargs)
        response = await self._arequest(contents, config)
        embeddings = self._embeddings_from_response(response, 1)
        return self._values(embeddings[0])

    async def _aembed_many(
        self, contents: list[Any], batch_size: int = 10, **kwargs
    ) -> list[list[float]]:
        """Asynchronously generate vector embeddings for a batch of inputs."""
        self._validate_many(contents)
        config = self._build_config(kwargs)
        embeddings: list[list[float]] = []
        for batch in self.batchify(contents, self._request_batch_size(batch_size)):
            response = await self._arequest(self._batch_contents(batch), config)
            batch_embeddings = self._embeddings_from_response(response, len(batch))
            embeddings.extend(self._values(e) for e in batch_embeddings)
        return embeddings

    @property
    def type(self) -> str:
        return "google_genai"
