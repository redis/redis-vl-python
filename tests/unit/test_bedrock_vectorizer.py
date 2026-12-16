import base64
import io
import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from tenacity import wait_none

from redisvl.utils.vectorize.bedrock import BedrockVectorizer


@pytest.fixture
def bedrock_client_mock(monkeypatch):
    for var in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION",
    ):
        monkeypatch.delenv(var, raising=False)
    for method in (BedrockVectorizer._embed, BedrockVectorizer._embed_many):
        monkeypatch.setattr(method.retry, "wait", wait_none())
    boto3 = MagicMock()
    with patch.dict(sys.modules, {"boto3": boto3}):
        yield boto3.session.Session.return_value.client


def _make(**kwargs):
    with patch.object(BedrockVectorizer, "_set_model_dims", return_value=3):
        return BedrockVectorizer(**kwargs)


def test_session_token_is_forwarded(bedrock_client_mock):
    _make(
        api_config={
            "aws_access_key_id": "AKIA",
            "aws_secret_access_key": "secret",
            "aws_session_token": "token",
        }
    )
    kwargs = bedrock_client_mock.call_args.kwargs
    assert kwargs["aws_session_token"] == "token"
    assert kwargs["aws_access_key_id"] == "AKIA"


def test_env_credentials_left_to_boto3(bedrock_client_mock, monkeypatch):
    # Environment credentials (incl. the session token) are resolved by boto3
    # itself so botocore keeps its refresh support; we must not copy them.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIA")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "token")
    _make()
    kwargs = bedrock_client_mock.call_args.kwargs
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs
    assert "aws_session_token" not in kwargs


def test_default_credential_chain_when_no_keys(bedrock_client_mock):
    _make()
    kwargs = bedrock_client_mock.call_args.kwargs
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs
    assert "aws_session_token" not in kwargs
    assert kwargs["region_name"] == "us-east-1"


def test_partial_static_keys_raise(bedrock_client_mock):
    with pytest.raises(ValueError, match="together"):
        _make(api_config={"aws_access_key_id": "AKIA"})


@pytest.mark.parametrize("source", ["api_config", "kwargs"])
def test_empty_explicit_keys_raise(bedrock_client_mock, monkeypatch, source):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "env-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "env-secret")
    empty = {"aws_access_key_id": "", "aws_secret_access_key": ""}
    with pytest.raises(ValueError, match="is empty"):
        _make(**({"api_config": empty} if source == "api_config" else empty))
    bedrock_client_mock.assert_not_called()

    # Omitting the keys still leaves resolution to the default chain.
    _make()
    kwargs = bedrock_client_mock.call_args.kwargs
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


def test_env_session_token_not_mixed_with_explicit_keys(
    bedrock_client_mock, monkeypatch
):
    monkeypatch.setenv("AWS_SESSION_TOKEN", "leftover")
    _make(
        api_config={
            "aws_access_key_id": "AKIA",
            "aws_secret_access_key": "secret",
        }
    )
    kwargs = bedrock_client_mock.call_args.kwargs
    assert kwargs["aws_access_key_id"] == "AKIA"
    assert "aws_session_token" not in kwargs


def test_session_token_without_keys_raises(bedrock_client_mock):
    with pytest.raises(ValueError, match="aws_session_token requires"):
        _make(api_config={"aws_session_token": "token"})
    bedrock_client_mock.assert_not_called()


def test_conflicting_credentials_raise(bedrock_client_mock):
    with pytest.raises(ValueError, match="Conflicting"):
        _make(
            api_config={
                "aws_access_key_id": "AKIA",
                "aws_secret_access_key": "secret",
            },
            aws_access_key_id="OTHER",
        )
    bedrock_client_mock.assert_not_called()


def test_unrelated_boto3_kwargs_forwarded(bedrock_client_mock):
    _make(
        api_config={
            "aws_access_key_id": "AKIA",
            "aws_secret_access_key": "secret",
        },
        endpoint_url="http://localhost:4566",
    )
    kwargs = bedrock_client_mock.call_args.kwargs
    assert kwargs["endpoint_url"] == "http://localhost:4566"
    assert kwargs["aws_access_key_id"] == "AKIA"


_CREDENTIAL_ERRORS = [
    ("NoCredentialsError", {}),
    ("SSOTokenLoadError", {"error_msg": "no token"}),
    (
        "PartialCredentialsError",
        {"provider": "env", "cred_var": "AWS_SECRET_ACCESS_KEY"},
    ),
    ("CredentialRetrievalError", {"provider": "custom-process", "error_msg": "failed"}),
]


@pytest.fixture
def credential_error(request):
    exceptions = pytest.importorskip("botocore.exceptions")
    name, kwargs = request.param
    return getattr(exceptions, name)(**kwargs)


@pytest.mark.parametrize(
    "credential_error", _CREDENTIAL_ERRORS, indirect=True, ids=lambda case: case[0]
)
def test_credential_errors_not_retried(bedrock_client_mock, credential_error):
    vec = _make()
    invoke_model = vec._client.invoke_model
    invoke_model.side_effect = credential_error

    with pytest.raises(type(credential_error)):
        vec._embed("hello")
    assert invoke_model.call_count == 1
    with pytest.raises(type(credential_error)):
        vec._embed_many(["hello"])
    assert invoke_model.call_count == 2


@pytest.mark.parametrize(
    "credential_error", _CREDENTIAL_ERRORS, indirect=True, ids=lambda case: case[0]
)
def test_credential_errors_surface_from_constructor(
    bedrock_client_mock, credential_error
):
    invoke_model = bedrock_client_mock.return_value.invoke_model
    invoke_model.side_effect = credential_error
    with pytest.raises(type(credential_error)):
        BedrockVectorizer()
    invoke_model.assert_called_once()


def test_new_vectorizer_resolves_changed_environment_credentials(tmp_path, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    from botocore.credentials import RefreshableCredentials

    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SECURITY_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "first-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "test-token")
    monkeypatch.setenv("AWS_CREDENTIAL_EXPIRATION", "2099-01-01T00:00:00Z")

    first = _make()
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "second-key")
    second = _make()

    first_credentials = first._client._request_signer._credentials
    second_credentials = second._client._request_signer._credentials
    assert first_credentials.access_key == "first-key"
    assert second_credentials.access_key == "second-key"
    assert isinstance(second_credentials, RefreshableCredentials)


@pytest.mark.parametrize(
    ("session_profile", "error_name"),
    [(True, "TokenRetrievalError"), (False, "UnauthorizedSSOTokenError")],
    ids=["sso-session", "legacy-sso"],
)
def test_expired_sso_login_surfaces_from_constructor(
    tmp_path, monkeypatch, session_profile, error_name
):
    boto3 = pytest.importorskip("boto3")
    exceptions = pytest.importorskip("botocore.exceptions")
    from botocore.credentials import SSOProvider
    from botocore.stub import Stubber
    from botocore.tokens import SSOTokenProvider
    from botocore.utils import JSONFileCache, SSOTokenLoader

    start_url = "https://example.awsapps.com/start"
    sso_config = f"sso_start_url = {start_url}\nsso_region = us-east-1\n"
    profile = (
        "[profile expired]\n"
        "sso_account_id = 123456789012\n"
        "sso_role_name = TestRole\n"
    )
    if session_profile:
        profile += f"sso_session = expired\n\n[sso-session expired]\n{sso_config}"
    else:
        profile += sso_config

    config_file = tmp_path / "config"
    config_file.write_text(profile)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config_file))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    for provider in (SSOProvider, SSOTokenProvider):
        monkeypatch.setattr(provider, "_SSO_TOKEN_CACHE_DIR", str(tmp_path))
    SSOTokenLoader(JSONFileCache(str(tmp_path))).save_token(
        start_url,
        {"accessToken": "expired", "expiresAt": "2000-01-01T00:00:00Z"},
        session_name="expired" if session_profile else None,
    )

    session = boto3.Session(profile_name="expired")
    bedrock = session.client("bedrock-runtime", region_name="us-east-1")
    sso = session.client("sso", region_name="us-east-1")
    # Older botocore versions let the SSO service reject an expired legacy token.
    stubber = Stubber(sso)
    for _ in range(6):
        stubber.add_client_error("get_role_credentials", "UnauthorizedException")

    client_session = MagicMock()
    client_session.client.return_value = bedrock
    with (
        stubber,
        patch.object(session._session, "create_client", return_value=sso),
        patch.object(boto3.session, "Session", return_value=client_session),
        patch.object(bedrock, "invoke_model", wraps=bedrock.invoke_model) as invoke,
        patch.object(BedrockVectorizer._embed.retry, "wait", wait_none()),
        pytest.raises(getattr(exceptions, error_name)),
    ):
        BedrockVectorizer()
    invoke.assert_called_once()


NOVA = "amazon.nova-2-multimodal-embeddings-v1:0"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(8)
PNG_B64 = base64.b64encode(PNG).decode()


def _nova_body(params):
    return {
        "schemaVersion": "nova-multimodal-embed-v1",
        "taskType": "SINGLE_EMBEDDING",
        "singleEmbeddingParams": params,
    }


def _reply(response):
    """An invoke_model side effect returning a fresh response body per call."""
    return lambda **_: {"body": io.BytesIO(json.dumps(response).encode())}


# The Titan rows pin the existing request bodies byte for byte.
@pytest.mark.parametrize(
    ("model", "image", "body", "response"),
    [
        (
            "amazon.titan-embed-text-v2:0",
            False,
            {"inputText": "hello"},
            {"embedding": [0.1, 0.2]},
        ),
        (
            "amazon.titan-embed-image-v1",
            True,
            {"inputImage": PNG_B64},
            {"embedding": [0.1, 0.2]},
        ),
        (
            NOVA,
            False,
            _nova_body(
                {
                    "embeddingPurpose": "GENERIC_INDEX",
                    "text": {"truncationMode": "NONE", "value": "hello"},
                }
            ),
            {"embeddings": [{"embeddingType": "TEXT", "embedding": [0.1, 0.2]}]},
        ),
        (
            NOVA,
            True,
            _nova_body(
                {
                    "embeddingPurpose": "GENERIC_INDEX",
                    "image": {"format": "png", "source": {"bytes": PNG_B64}},
                }
            ),
            {"embeddings": [{"embeddingType": "IMAGE", "embedding": [0.1, 0.2]}]},
        ),
    ],
    ids=["titan-text", "titan-image", "nova-text", "nova-image"],
)
def test_request_and_response_schema(
    bedrock_client_mock, tmp_path, model, image, body, response
):
    pytest.importorskip("botocore.exceptions")
    content = tmp_path / "image.png" if image else "hello"
    if image:
        content.write_bytes(PNG)
    vec = _make(model=model)
    invoke_model = vec._client.invoke_model
    invoke_model.side_effect = _reply(response)

    purpose = {"embedding_purpose": "GENERIC_INDEX"}  # per call; Titan drops it
    assert vec.embed(content, **purpose) == [0.1, 0.2]
    assert vec.embed_many([content, content], **purpose) == [[0.1, 0.2], [0.1, 0.2]]
    for call in invoke_model.call_args_list:
        assert call.kwargs == {"modelId": model, "body": json.dumps(body)}


def test_embedding_purpose_constructor_and_per_call(bedrock_client_mock):
    pytest.importorskip("botocore.exceptions")
    vec = _make(model=NOVA, embedding_purpose="CLASSIFICATION")
    invoke_model = vec._client.invoke_model
    invoke_model.side_effect = _reply({"embeddings": [{"embedding": [0.1]}]})

    vec.embed("query", embedding_purpose="GENERIC_RETRIEVAL")
    vec.embed("document")
    vec.embed_many(["a", "b"], embedding_purpose="GENERIC_RETRIEVAL")

    calls = invoke_model.call_args_list
    assert [
        json.loads(call.kwargs["body"])["singleEmbeddingParams"]["embeddingPurpose"]
        for call in calls
    ] == ["GENERIC_RETRIEVAL", "CLASSIFICATION"] + ["GENERIC_RETRIEVAL"] * 2
    assert all(set(call.kwargs) == {"modelId", "body"} for call in calls)


@pytest.mark.parametrize(("dimension", "dims"), [(None, 3072), (256, 256)])
def test_embedding_dimension_sets_dims(bedrock_client_mock, dimension, dims):
    pytest.importorskip("botocore.exceptions")

    def invoke_model(modelId, body):
        params = json.loads(body)["singleEmbeddingParams"]
        size = params.get("embeddingDimension", 3072)
        return _reply({"embeddings": [{"embedding": [0.0] * size}]})()

    bedrock_client_mock.return_value.invoke_model.side_effect = invoke_model
    assert BedrockVectorizer(model=NOVA, embedding_dimension=dimension).dims == dims


def test_embedding_dimension_requires_nova(bedrock_client_mock):
    with pytest.raises(ValueError, match="only supported for Amazon Nova"):
        _make(embedding_dimension=256)
    bedrock_client_mock.assert_not_called()


@pytest.mark.parametrize(
    ("header", "image_format"),
    [
        (b"\xff\xd8\xff\xe0", "jpeg"),
        (b"GIF89a", "gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
    ],
)
def test_nova_image_format_comes_from_bytes(
    bedrock_client_mock, tmp_path, header, image_format
):
    pytest.importorskip("botocore.exceptions")
    path = tmp_path / "image.png"  # the file name is not used
    path.write_bytes(header)
    vec = _make(model=NOVA)
    vec._client.invoke_model.side_effect = _reply(
        {"embeddings": [{"embedding": [0.1]}]}
    )

    vec.embed(path)
    body = json.loads(vec._client.invoke_model.call_args.kwargs["body"])
    assert body["singleEmbeddingParams"]["image"]["format"] == image_format


def test_nova_rejects_unsupported_image_format(bedrock_client_mock, tmp_path):
    pytest.importorskip("botocore.exceptions")
    path = tmp_path / "image.bmp"
    path.write_bytes(b"BM\x00\x00")
    vec = _make(model=NOVA)

    with pytest.raises(TypeError, match="PNG, JPEG, GIF or WEBP"):
        vec.embed(path)
    with pytest.raises(TypeError, match="PNG, JPEG, GIF or WEBP"):
        vec.embed_many([path])
    vec._client.invoke_model.assert_not_called()


def test_nova_pil_image_is_sent_as_png(bedrock_client_mock):
    pytest.importorskip("botocore.exceptions")
    Image = pytest.importorskip("PIL.Image")
    vec = _make(model=NOVA)
    vec._client.invoke_model.side_effect = _reply(
        {"embeddings": [{"embedding": [0.1]}]}
    )

    vec.embed(Image.new("RGB", (1, 1)))
    body = json.loads(vec._client.invoke_model.call_args.kwargs["body"])
    assert body["singleEmbeddingParams"]["image"]["format"] == "png"
