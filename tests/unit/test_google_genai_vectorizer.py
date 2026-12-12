import builtins
import io
import json
import logging
import ssl
import sys
import types
from pathlib import Path

import aiohttp
import pytest
import requests
from google.auth.exceptions import RefreshError, TransportError
from google.genai import types as genai_types
from PIL import Image
from pydantic import TypeAdapter, ValidationError

from redisvl.utils.vectorize.base import BaseVectorizer
from redisvl.utils.vectorize.googlegenai import GoogleGenAIVectorizer

# Environment variables that would otherwise steer backend auto-detection.
# Scrubbed so each test sets only what it exercises, rather than inheriting
# GCP_* from a developer's shell or .env.
_GOOGLE_ENV_VARS = (
    "GCP_PROJECT_ID",
    "GCP_LOCATION",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_GENAI_USE_VERTEXAI",
)


def _vec(content: str, dim):
    """Fake embedding: reduced-dim vectors are intentionally NON-normalized so
    tests can verify the vectorizer normalizes them."""
    if dim:
        return [float(i + 1) for i in range(dim)]
    base = float(len(content))
    return [base, base + 1.0, base + 2.0]


class FakeContentEmbedding:
    def __init__(self, values):
        self.values = values


class FakeEmbedResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeEmbedContentConfig:
    _allowed = {
        "task_type",
        "output_dimensionality",
        "title",
        "mime_type",
        "auto_truncate",
    }

    def __init__(self, **kwargs):
        unknown = set(kwargs) - self._allowed
        if unknown:
            raise TypeError(f"Unexpected EmbedContentConfig fields: {unknown}")
        for field in self._allowed:
            setattr(self, field, kwargs.get(field))


class FakeBlob:
    def __init__(self, data, mime_type):
        self.data = data
        self.mime_type = mime_type


class FakeFileData:
    def __init__(self, file_uri, mime_type):
        self.file_uri = file_uri
        self.mime_type = mime_type


class FakePart:
    def __init__(self, text=None, inline_data=None, file_data=None):
        self.text = text
        self.inline_data = inline_data
        self.file_data = file_data

    @classmethod
    def from_bytes(cls, *, data, mime_type):
        return cls(inline_data=FakeBlob(data, mime_type))

    @classmethod
    def from_uri(cls, *, file_uri, mime_type):
        return cls(file_data=FakeFileData(file_uri, mime_type))


class FakeContent:
    def __init__(self, parts=None, role=None):
        self.parts = parts
        self.role = role


def _part_text(part):
    """A text stand-in for a part, so media inputs get distinct fake vectors."""
    if part.text is not None:
        return part.text
    media = part.inline_data or part.file_data
    return f"<{media.mime_type}>"


def _text_of(item):
    if isinstance(item, FakeContent):
        return "".join(_part_text(p) for p in item.parts)
    return item


def _one_content_per_request(model, sdk_version):
    """Mirrors google-genai's rule for Vertex AI models that take one content
    per request: before 3.4.0, Gemini models other than gemini-embedding-001
    and MaaS models; from 3.4.0, MaaS models only."""
    if sdk_version >= (3, 4):
        return "maas" in model.rsplit("/", 1)[-1]
    return ("gemini" in model and model != "gemini-embedding-001") or "maas" in model


def _response_for(model, contents, config, vertex=False, sdk_version=(1, 75)):
    dim = getattr(config, "output_dimensionality", None) if config else None
    items = [contents] if isinstance(contents, str) else list(contents)
    if vertex and _one_content_per_request(model, sdk_version) and len(items) > 1:
        raise ValueError(
            "The embedContent API for this model only supports one content at a"
            " time."
        )
    if model == "gemini-embedding-2" and all(isinstance(i, str) for i in items):
        # gemini-embedding-2 aggregates a list of plain strings into a single
        # embedding; only one Content per input yields one embedding each.
        items = ["".join(items)]
    return FakeEmbedResponse(
        [FakeContentEmbedding(_vec(_text_of(c), dim)) for c in items]
    )


class FakeModels:
    def __init__(self, client):
        self._client = client

    def embed_content(self, *, model, contents, config=None):
        self._client.calls.append(
            {"model": model, "contents": contents, "config": config, "async": False}
        )
        if self._client.raise_exc is not None:
            raise self._client.raise_exc
        return _response_for(
            model,
            contents,
            config,
            self._client.kwargs.get("vertexai", False),
            self._client.sdk_version,
        )


class FakeAioModels:
    def __init__(self, client):
        self._client = client

    async def embed_content(self, *, model, contents, config=None):
        self._client.calls.append(
            {"model": model, "contents": contents, "config": config, "async": True}
        )
        if self._client.raise_exc is not None:
            raise self._client.raise_exc
        return _response_for(
            model,
            contents,
            config,
            self._client.kwargs.get("vertexai", False),
            self._client.sdk_version,
        )


class FakeAio:
    def __init__(self, client):
        self.models = FakeAioModels(client)


class FakeAPIError(Exception):
    """Mirrors google.genai.errors.APIError: an HTTP status code plus details."""

    def __init__(self, code, details=""):
        super().__init__(f"{code} {details}")
        self.code = code


class FakeClient:
    instances: list = []
    # Set on the class to force a failure during __init__'s dimension probe.
    raise_exc_on_init = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list = []
        self.raise_exc = self.__class__.raise_exc_on_init
        version = sys.modules["google.genai"].__version__
        self.sdk_version = tuple(int(n) for n in version.split(".")[:2])
        self.models = FakeModels(self)
        self.aio = FakeAio(self)
        FakeClient.instances.append(self)


@pytest.fixture(autouse=True)
def _scrub_google_env(monkeypatch):
    for var in _GOOGLE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def fake_genai(monkeypatch):
    FakeClient.instances = []
    FakeClient.raise_exc_on_init = None

    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")
    types_mod.EmbedContentConfig = FakeEmbedContentConfig
    types_mod.Content = FakeContent
    types_mod.Part = FakePart
    errors_mod = types.ModuleType("google.genai.errors")
    errors_mod.APIError = FakeAPIError
    genai_mod.Client = FakeClient
    genai_mod.__version__ = "1.75.0"
    genai_mod.types = types_mod
    genai_mod.errors = errors_mod

    import google

    monkeypatch.setattr(google, "genai", genai_mod, raising=False)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    monkeypatch.setitem(sys.modules, "google.genai.errors", errors_mod)
    return genai_mod


# --------------------------------------------------------------------------- #
# Backend resolution                                                          #
# --------------------------------------------------------------------------- #


def test_init_vertex_backend_from_api_config(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        api_config={"project_id": "proj", "location": "us-central1"}
    )
    client = FakeClient.instances[0]
    assert vectorizer.backend == "vertex"
    assert vectorizer.type == "google_genai"
    assert vectorizer.dims == 3
    assert client.kwargs["vertexai"] is True
    assert client.kwargs["project"] == "proj"
    assert client.kwargs["location"] == "us-central1"


def test_init_gemini_backend_from_api_config(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "secret-key"})
    client = FakeClient.instances[0]
    assert vectorizer.backend == "gemini"
    assert client.kwargs.get("api_key") == "secret-key"
    assert "vertexai" not in client.kwargs


def test_explicit_backend_override_beats_creds(fake_genai):
    # project present, but explicitly force gemini
    vectorizer = GoogleGenAIVectorizer(
        api_config={"backend": "gemini", "project_id": "proj", "api_key": "k"}
    )
    assert vectorizer.backend == "gemini"


def test_explicit_api_key_beats_ambient_project(fake_genai, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "amb-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    assert vectorizer.backend == "gemini"


def test_env_project_selects_vertex(fake_genai, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    vectorizer = GoogleGenAIVectorizer()
    assert vectorizer.backend == "vertex"
    assert FakeClient.instances[0].kwargs["project"] == "p"


def test_env_key_selects_gemini(fake_genai, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    vectorizer = GoogleGenAIVectorizer()
    assert vectorizer.backend == "gemini"


def test_both_env_creds_vertex_wins(fake_genai, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    vectorizer = GoogleGenAIVectorizer()
    assert vectorizer.backend == "vertex"


def test_legacy_gcp_env_vars_supported(fake_genai, monkeypatch):
    monkeypatch.setenv("GCP_PROJECT_ID", "p")
    monkeypatch.setenv("GCP_LOCATION", "us-central1")
    vectorizer = GoogleGenAIVectorizer()
    assert vectorizer.backend == "vertex"
    assert FakeClient.instances[0].kwargs["location"] == "us-central1"


def test_vertex_missing_location_raises(fake_genai):
    with pytest.raises(ValueError, match="location"):
        GoogleGenAIVectorizer(api_config={"project_id": "p"})


def test_no_credentials_raises(fake_genai):
    with pytest.raises(ValueError, match="Could not resolve a Google backend"):
        GoogleGenAIVectorizer()


def test_invalid_backend_value_raises(fake_genai):
    with pytest.raises(ValueError, match="Must be 'vertex' or 'gemini'"):
        GoogleGenAIVectorizer(api_config={"backend": "bogus"})


def test_api_config_not_mutated(fake_genai):
    api_config = {"api_key": "k"}
    GoogleGenAIVectorizer(api_config=api_config)
    assert api_config == {"api_key": "k"}


# --------------------------------------------------------------------------- #
# Embedding                                                                    #
# --------------------------------------------------------------------------- #


def test_embed_forwards_model_and_returns_values(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        model="gemini-embedding-001", api_config={"api_key": "k"}
    )
    result = vectorizer.embed("hello world")
    client = FakeClient.instances[0]
    assert result == _vec("hello world", None)
    assert client.calls[-1]["model"] == "gemini-embedding-001"
    assert client.calls[-1]["contents"] == "hello world"


def test_embed_many_batches_and_preserves_order(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    result = vectorizer.embed_many(["a", "bb", "ccc", "dddd"], batch_size=2)
    assert result == [
        _vec("a", None),
        _vec("bb", None),
        _vec("ccc", None),
        _vec("dddd", None),
    ]
    client = FakeClient.instances[0]
    # calls[0] is the dimension probe; the rest are the batches.
    batches = [c["contents"] for c in client.calls[1:]]
    assert all(isinstance(item, FakeContent) for b in batches for item in b)
    assert [[_text_of(item) for item in b] for b in batches] == [
        ["a", "bb"],
        ["ccc", "dddd"],
    ]


def test_embed_many_empty_makes_no_api_calls(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    client = FakeClient.instances[0]
    calls_after_init = len(client.calls)
    assert vectorizer.embed_many([]) == []
    assert len(client.calls) == calls_after_init


@pytest.mark.asyncio
async def test_aembed_uses_async_client(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    result = await vectorizer.aembed("hello async")
    client = FakeClient.instances[0]
    assert result == _vec("hello async", None)
    assert client.calls[-1]["async"] is True


@pytest.mark.asyncio
async def test_aembed_many_uses_async_client(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    result = await vectorizer.aembed_many(["a", "bb", "ccc"], batch_size=2)
    assert result == [_vec("a", None), _vec("bb", None), _vec("ccc", None)]
    client = FakeClient.instances[0]
    batches = [c["contents"] for c in client.calls if c["async"]]
    assert all(isinstance(item, FakeContent) for b in batches for item in b)
    assert [[_text_of(item) for item in b] for b in batches] == [
        ["a", "bb"],
        ["ccc"],
    ]


def test_embed_many_one_embedding_per_input_on_gemini_embedding_2(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        model="gemini-embedding-2", api_config={"api_key": "k"}
    )
    result = vectorizer.embed_many(["a", "bb", "ccc"], batch_size=3)
    assert result == [_vec("a", None), _vec("bb", None), _vec("ccc", None)]


@pytest.mark.asyncio
async def test_aembed_many_one_embedding_per_input_on_gemini_embedding_2(
    fake_genai,
):
    vectorizer = GoogleGenAIVectorizer(
        model="gemini-embedding-2", api_config={"api_key": "k"}
    )
    result = await vectorizer.aembed_many(["a", "bb", "ccc"], batch_size=3)
    assert result == [_vec("a", None), _vec("bb", None), _vec("ccc", None)]


# --------------------------------------------------------------------------- #
# Image and video input (gemini-embedding-2)                                  #
# --------------------------------------------------------------------------- #

_GEMINI = {"api_key": "k"}
_VERTEX = {"project_id": "proj", "location": "us-central1"}


def _png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _only_part(contents):
    """Return the single Part of a request that must hold one Content."""
    assert isinstance(contents, list) and len(contents) == 1
    assert isinstance(contents[0], FakeContent)
    assert len(contents[0].parts) == 1
    return contents[0].parts[0]


def test_embed_image_sends_one_content_with_png_bytes(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    image = Image.new("RGB", (4, 4), "red")
    vectorizer.embed(image)
    part = _only_part(FakeClient.instances[0].calls[-1]["contents"])
    assert part.inline_data.mime_type == "image/png"
    assert part.inline_data.data == _png_bytes(image)


def test_cmyk_image_is_sent_and_cached_as_the_same_rgb_png(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    image = Image.new("CMYK", (4, 4), "red")
    vectorizer.embed(image)
    sent = _only_part(FakeClient.instances[0].calls[-1]["contents"]).inline_data.data
    assert Image.open(io.BytesIO(sent)).mode == "RGB"
    assert vectorizer._serialize_for_cache(image) == sent


def test_embed_image_and_video_paths_send_file_bytes(fake_genai, tmp_path):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    image_path = tmp_path / "photo.jpg"
    image_path.write_bytes(b"jpeg bytes")
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"mp4 bytes")
    client = FakeClient.instances[0]

    vectorizer.embed_image(str(image_path))
    image_part = _only_part(client.calls[-1]["contents"])
    vectorizer.embed_video(str(video_path))
    video_part = _only_part(client.calls[-1]["contents"])

    assert (image_part.inline_data.mime_type, image_part.inline_data.data) == (
        "image/jpeg",
        b"jpeg bytes",
    )
    assert (video_part.inline_data.mime_type, video_part.inline_data.data) == (
        "video/mp4",
        b"mp4 bytes",
    )


def test_embed_part_is_passed_through(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_VERTEX)
    part = FakePart.from_uri(file_uri="gs://bucket/clip.mp4", mime_type="video/mp4")
    vectorizer.embed(part)
    assert _only_part(FakeClient.instances[0].calls[-1]["contents"]) is part


@pytest.mark.parametrize(
    "method, kind", [("embed_image", "video"), ("embed_video", "image")]
)
def test_embed_media_helpers_check_file_type(fake_genai, tmp_path, method, kind):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    path = tmp_path / ("clip.mp4" if kind == "video" else "photo.png")
    path.write_bytes(b"bytes")
    with pytest.raises(TypeError, match="MIME type"):
        getattr(vectorizer, method)(str(path))


def test_embed_many_rejects_non_media_path_before_any_api_call(fake_genai, tmp_path):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    notes = tmp_path / "notes.txt"
    notes.write_text("not media")
    client = FakeClient.instances[0]
    calls_after_init = len(client.calls)
    with pytest.raises(TypeError, match="MIME type"):
        vectorizer.embed_many(["a", "b", notes], batch_size=1)
    assert len(client.calls) == calls_after_init


def test_embed_many_sends_one_content_per_mixed_input(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    image = Image.new("RGB", (4, 4), "blue")
    part = FakePart.from_bytes(data=b"mp4 bytes", mime_type="video/mp4")
    result = vectorizer.embed_many(["a cat", image, part], batch_size=3)
    assert len(result) == 3
    contents = FakeClient.instances[0].calls[-1]["contents"]
    assert [_text_of(c) for c in contents] == ["a cat", "<image/png>", "<video/mp4>"]


@pytest.mark.parametrize(
    "sdk_version, model, request_sizes",
    [
        ("3.3.0", "gemini-embedding-2", [1, 1, 1]),
        ("3.4.0", "gemini-embedding-2", [3]),
        ("3.4.0", "multilingual-e5-small-maas", [1, 1, 1]),
    ],
    ids=["gemini-before-3.4", "gemini-from-3.4", "maas-from-3.4"],
)
def test_vertex_embed_many_request_sizes_follow_the_sdk(
    fake_genai, sdk_version, model, request_sizes
):
    fake_genai.__version__ = sdk_version
    vectorizer = GoogleGenAIVectorizer(model=model, api_config=_VERTEX)
    result = vectorizer.embed_many(["a", "bb", "ccc"], batch_size=10)
    assert len(result) == 3
    requests_sent = [c["contents"] for c in FakeClient.instances[0].calls[1:]]
    assert [len(r) for r in requests_sent] == request_sizes


@pytest.mark.asyncio
async def test_vertex_aembed_many_sends_one_request_per_input(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_VERTEX)
    image = Image.new("RGB", (4, 4))
    result = await vectorizer.aembed_many(["a", image], batch_size=10)
    assert result[0] == _vec("a", None)
    assert len(result) == 2
    requests_sent = [c["contents"] for c in FakeClient.instances[0].calls if c["async"]]
    assert [len(r) for r in requests_sent] == [1, 1]


def test_vertex_gemini_embedding_001_still_batches(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-001", api_config=_VERTEX)
    vectorizer.embed_many(["a", "bb", "ccc"], batch_size=10)
    requests_sent = [c["contents"] for c in FakeClient.instances[0].calls[1:]]
    assert [len(r) for r in requests_sent] == [3]


@pytest.mark.parametrize(
    "content",
    [
        Image.new("RGB", (4, 4)),
        Path("photo.png"),
        FakePart.from_bytes(data=b"png", mime_type="image/png"),
    ],
    ids=["pil-image", "path", "media-part"],
)
@pytest.mark.parametrize("method", ["embed", "embed_many"])
def test_media_on_text_only_model_raises_before_any_api_call(
    fake_genai, content, method
):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-001", api_config=_GEMINI)
    client = FakeClient.instances[0]
    calls_after_init = len(client.calls)
    arg = content if method == "embed" else ["text", content]
    with pytest.raises(TypeError, match="multimodal model"):
        getattr(vectorizer, method)(arg)
    assert len(client.calls) == calls_after_init


def test_model_given_as_a_resource_path_is_multimodal(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        model="models/gemini-embedding-2", api_config=_GEMINI
    )
    assert vectorizer.is_multimodal


def test_text_part_is_accepted_on_text_only_model(fake_genai):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-001", api_config=_GEMINI)
    assert vectorizer.embed(FakePart(text="hello")) == _vec("hello", None)


@pytest.mark.parametrize("per_call", [False, True], ids=["constructor", "per-call"])
def test_task_type_on_gemini_embedding_2_logs_a_warning(fake_genai, caplog, per_call):
    caplog.set_level(logging.WARNING, logger="redisvl.utils.vectorize.googlegenai")
    if per_call:
        vectorizer = GoogleGenAIVectorizer(
            model="gemini-embedding-2", api_config=_GEMINI
        )
        assert not caplog.records
        vectorizer.embed("hello", task_type="RETRIEVAL_QUERY")
    else:
        GoogleGenAIVectorizer(
            model="gemini-embedding-2", api_config=_GEMINI, task_type="RETRIEVAL_QUERY"
        )
    assert "task_type is not supported on gemini-embedding-2" in caplog.text


def test_task_type_on_gemini_embedding_001_does_not_warn(fake_genai, caplog):
    caplog.set_level(logging.WARNING, logger="redisvl.utils.vectorize.googlegenai")
    vectorizer = GoogleGenAIVectorizer(api_config=_GEMINI, task_type="RETRIEVAL_QUERY")
    vectorizer.embed("hello", task_type="RETRIEVAL_DOCUMENT")
    assert not caplog.records


def test_cache_keys_for_parts(fake_genai):
    # The real Part, so the key sees every field the SDK sends with it.
    fake_genai.types.Part = Part = genai_types.Part
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    png = Part.from_bytes(data=b"same bytes", mime_type="image/png")
    jpeg = Part.from_bytes(data=b"same bytes", mime_type="image/jpeg")
    clip = Part.from_bytes(data=b"same bytes", mime_type="video/mp4")
    later_clip = clip.model_copy(
        update={
            "video_metadata": genai_types.VideoMetadata(
                start_offset="120s", end_offset="240s"
            )
        }
    )
    uri = Part.from_uri(file_uri="gs://bucket/clip.mp4", mime_type="video/mp4")

    keys = [vectorizer._serialize_for_cache(p) for p in (png, jpeg, clip, later_clip)]
    assert len(set(keys)) == 4
    assert "gs://bucket/clip.mp4" in vectorizer._serialize_for_cache(uri)


# --------------------------------------------------------------------------- #
# Dimensions, normalization, config passthrough                               #
# --------------------------------------------------------------------------- #


def test_output_dimensionality_sets_dims(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        api_config={"api_key": "k"}, output_dimensionality=6
    )
    assert vectorizer.dims == 6
    result = vectorizer.embed("hello")
    # Raw provider values are returned as-is (no normalization).
    assert result == _vec("hello", 6)


def test_per_call_output_dimensionality_is_rejected(fake_genai):
    # output_dimensionality determines dims, so it is fixed at construction and must
    # not be overridable per call (that would desync from the index vector width).
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    with pytest.raises(TypeError, match="output_dimensionality"):
        vectorizer.embed("hello", output_dimensionality=5)


def test_task_type_passthrough_per_call(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    vectorizer.embed("hello", task_type="RETRIEVAL_QUERY")
    config = FakeClient.instances[0].calls[-1]["config"]
    assert config.task_type == "RETRIEVAL_QUERY"


def test_task_type_default_applied_to_every_call(fake_genai):
    vectorizer = GoogleGenAIVectorizer(
        api_config={"api_key": "k"}, task_type="RETRIEVAL_DOCUMENT"
    )
    vectorizer.embed("hello")
    config = FakeClient.instances[0].calls[-1]["config"]
    assert config.task_type == "RETRIEVAL_DOCUMENT"


# --------------------------------------------------------------------------- #
# Input validation and errors                                                  #
# --------------------------------------------------------------------------- #


def test_rejects_invalid_single_content(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    with pytest.raises(TypeError):
        vectorizer.embed(42)


def test_rejects_invalid_many_contents(fake_genai):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    with pytest.raises(TypeError):
        vectorizer.embed_many("not a list")
    with pytest.raises(TypeError):
        vectorizer.embed_many(["valid", 42])


def test_invalid_dtype_uses_base_validation(fake_genai):
    with pytest.raises(ValueError, match="Invalid data type"):
        GoogleGenAIVectorizer(api_config={"api_key": "k"}, dtype="float25")


def test_missing_dependency_raises_import_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "google" and "genai" in (fromlist or ()):
            raise ImportError("no genai")
        if name == "google.genai":
            raise ImportError("no genai")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, "google.genai", raising=False)
    monkeypatch.delitem(sys.modules, "google.genai.types", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    with pytest.raises(ImportError, match=r"pip install redisvl\[google-genai\]"):
        GoogleGenAIVectorizer()


def _validation_error() -> ValidationError:
    """The error EmbedContentConfig raises for an invalid per-call option."""
    try:
        TypeAdapter(int).validate_python("not a number")
    except ValidationError as error:
        return error
    raise AssertionError("expected a ValidationError")


@pytest.mark.parametrize(
    "error",
    [
        FakeAPIError(429),
        RefreshError("temporarily_unavailable", retryable=True),
        TransportError("token endpoint unreachable"),
        # google-auth refreshes tokens over `requests`, not httpx.
        requests.exceptions.ReadTimeout("timed out"),
        # A response body cut off in transit. Both are ValueErrors.
        json.JSONDecodeError("Expecting value", '{"embeddings": [', 16),
        UnicodeDecodeError("utf-8", b"\xe2\x82", 0, 2, "unexpected end of data"),
        # An OSError and a ValueError. aiohttp's certificate error subclasses
        # it, where httpx raises ConnectError for the same failure.
        ssl.SSLCertVerificationError("certificate verify failed"),
    ],
    ids=[
        "rate-limited",
        "retryable-refresh",
        "auth-transport",
        "requests-timeout",
        "truncated-json",
        "truncated-utf8",
        "tls-certificate",
    ],
)
def test_transient_error_is_retried(fake_genai, monkeypatch, error):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    monkeypatch.setattr(GoogleGenAIVectorizer._request.retry, "sleep", lambda _: None)
    client = FakeClient.instances[0]
    client.raise_exc = error
    calls_before = len(client.calls)

    with pytest.raises(type(error)):
        vectorizer.embed("hello")

    assert len(client.calls) - calls_before == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["aembed", "aembed_many"])
async def test_async_truncated_response_is_retried(fake_genai, monkeypatch, method):
    async def _no_sleep(_):
        return None

    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    retrying = GoogleGenAIVectorizer._arequest.retry
    monkeypatch.setattr(retrying, "sleep", _no_sleep)
    client = FakeClient.instances[0]
    client.raise_exc = aiohttp.ClientPayloadError("Response payload is not completed")
    calls_before = len(client.calls)

    content = "hello" if method == "aembed" else ["hello"]
    with pytest.raises(aiohttp.ClientPayloadError):
        await getattr(vectorizer, method)(content)

    assert len(client.calls) - calls_before == 6


@pytest.mark.parametrize(
    "error",
    [
        FakeAPIError(403),
        RefreshError("invalid_grant"),
        TypeError("bad input"),
        _validation_error(),
        # google-genai's check, before sending, of an option the backend lacks.
        ValueError("auto_truncate parameter is not supported in Gemini API."),
    ],
    ids=[
        "permission-denied",
        "rejected-credentials",
        "bad-input",
        "bad-config",
        "unsupported-option",
    ],
)
def test_permanent_error_is_not_retried(fake_genai, monkeypatch, error):
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    monkeypatch.setattr(GoogleGenAIVectorizer._request.retry, "sleep", lambda _: None)
    client = FakeClient.instances[0]
    client.raise_exc = error
    calls_before = len(client.calls)

    with pytest.raises(type(error)):
        vectorizer.embed("hello")

    assert len(client.calls) - calls_before == 1


def test_transient_error_resends_only_the_failed_request(fake_genai, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    client = FakeClient.instances[0]
    send = client.models.embed_content
    sent = []

    def fails_once_on_second_request(**kwargs):
        sent.append([_text_of(c) for c in kwargs["contents"]])
        if len(sent) == 2:
            raise FakeAPIError(429)
        return send(**kwargs)

    monkeypatch.setattr(client.models, "embed_content", fails_once_on_second_request)
    result = vectorizer.embed_many(["a", "b", "c"], batch_size=1)

    assert result == [_vec("a", None), _vec("b", None), _vec("c", None)]
    assert sent == [["a"], ["b"], ["b"], ["c"]]


@pytest.mark.asyncio
async def test_async_transient_error_resends_only_the_failed_request(
    fake_genai, monkeypatch
):
    async def _no_sleep(_):
        return None

    # tenacity awaits asyncio.sleep between attempts; patched by name so the
    # test does not depend on which method carries the retry decorator.
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    client = FakeClient.instances[0]
    send = client.aio.models.embed_content
    sent = []

    async def fails_once_on_second_request(**kwargs):
        sent.append([_text_of(c) for c in kwargs["contents"]])
        if len(sent) == 2:
            raise FakeAPIError(429)
        return await send(**kwargs)

    monkeypatch.setattr(
        client.aio.models, "embed_content", fails_once_on_second_request
    )
    result = await vectorizer.aembed_many(["a", "b", "c"], batch_size=1)

    assert result == [_vec("a", None), _vec("b", None), _vec("c", None)]
    assert sent == [["a"], ["b"], ["b"], ["c"]]


def test_short_response_raises_after_one_request(fake_genai, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    vectorizer = GoogleGenAIVectorizer(api_config={"api_key": "k"})
    client = FakeClient.instances[0]
    sent = []

    def returns_one_embedding(**kwargs):
        sent.append(kwargs["contents"])
        return FakeEmbedResponse([FakeContentEmbedding([1.0, 2.0, 3.0])])

    monkeypatch.setattr(client.models, "embed_content", returns_one_embedding)
    with pytest.raises(ValueError, match="returned 1 embedding"):
        vectorizer.embed_many(["a", "b"], batch_size=2)
    assert len(sent) == 1


def test_missing_file_fails_before_any_request(fake_genai, tmp_path):
    vectorizer = GoogleGenAIVectorizer(model="gemini-embedding-2", api_config=_GEMINI)
    client = FakeClient.instances[0]
    calls_after_init = len(client.calls)
    with pytest.raises(FileNotFoundError):
        vectorizer.embed_many(["a", tmp_path / "missing.png"], batch_size=1)
    assert len(client.calls) == calls_after_init


def test_bad_key_fails_once_without_leaking_it(fake_genai, monkeypatch):
    # The dimension probe fails with a permanent error that echoes the api key:
    # it must not be retried, and the key must not reach the raised message.
    secret = "super-secret-key-12345"
    monkeypatch.setattr(GoogleGenAIVectorizer._request.retry, "sleep", lambda _: None)
    monkeypatch.setattr(
        FakeClient, "raise_exc_on_init", FakeAPIError(401, f"key={secret}")
    )
    with pytest.raises(ValueError) as exc_info:
        GoogleGenAIVectorizer(api_config={"api_key": secret})
    assert secret not in str(exc_info.value)
    assert len(FakeClient.instances[0].calls) == 1


# --------------------------------------------------------------------------- #
# Wiring                                                                        #
# --------------------------------------------------------------------------- #


def test_vectorizer_from_dict_supports_google_genai(fake_genai, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    from redisvl.utils.vectorize import vectorizer_from_dict

    vectorizer = vectorizer_from_dict(
        {"type": "google_genai", "model": "gemini-embedding-001", "dtype": "float64"}
    )
    assert isinstance(vectorizer, GoogleGenAIVectorizer)
    assert vectorizer.model == "gemini-embedding-001"
    assert vectorizer.dtype == "float64"
    assert vectorizer.backend == "gemini"


def test_enum_and_public_export():
    from redisvl.utils.vectorize.base import Vectorizers

    assert Vectorizers("google_genai") == Vectorizers.google_genai

    import redisvl.utils.vectorize as vectorize

    assert vectorize.GoogleGenAIVectorizer is GoogleGenAIVectorizer


def test_uses_base_public_batch_embedding_methods():
    assert GoogleGenAIVectorizer.embed_many is BaseVectorizer.embed_many
    assert GoogleGenAIVectorizer.aembed_many is BaseVectorizer.aembed_many
