from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from redisvl.extensions.constants import (
    CACHE_VECTOR_FIELD_NAME,
    INSERTED_AT_FIELD_NAME,
    PROMPT_FIELD_NAME,
    RESPONSE_FIELD_NAME,
    UPDATED_AT_FIELD_NAME,
)
from redisvl.redis.utils import array_to_buffer, hashify
from redisvl.schema import IndexSchema
from redisvl.schema.fields import (
    BaseVectorFieldAttributes,
    FlatVectorFieldAttributes,
    HNSWVectorFieldAttributes,
    SVSVectorFieldAttributes,
)
from redisvl.utils.utils import current_timestamp, deserialize, serialize


class CacheEntry(BaseModel):
    """A single cache entry in Redis"""

    entry_id: str | None = Field(default=None)
    """Cache entry identifier"""
    prompt: str
    """Input prompt or question cached in Redis"""
    response: str
    """Response or answer to the question, cached in Redis"""
    prompt_vector: list[float]
    """Text embedding representation of the prompt"""
    inserted_at: float = Field(default_factory=current_timestamp)
    """Timestamp of when the entry was added to the cache"""
    updated_at: float = Field(default_factory=current_timestamp)
    """Timestamp of when the entry was updated in the cache"""
    metadata: dict[str, Any] | None = Field(default=None)
    """Optional metadata stored on the cache entry"""
    filters: dict[str, Any] | None = Field(default=None)
    """Optional filter data stored on the cache entry for customizing retrieval"""

    @model_validator(mode="before")
    @classmethod
    def generate_id(cls, values):
        # Ensure entry_id is set
        if not values.get("entry_id"):
            values["entry_id"] = hashify(values["prompt"], values.get("filters"))
        return values

    @field_validator("metadata")
    @classmethod
    def non_empty_metadata(cls, v):
        if v is not None and not isinstance(v, dict):
            raise TypeError("Metadata must be a dictionary.")
        return v

    def to_dict(self, dtype: str) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        data["prompt_vector"] = array_to_buffer(self.prompt_vector, dtype)
        if self.metadata is not None:
            data["metadata"] = serialize(self.metadata)
        if self.filters is not None:
            data.update(self.filters)
            del data["filters"]
        return data


class CacheHit(BaseModel):
    """A cache hit based on some input query"""

    entry_id: str
    """Cache entry identifier"""
    prompt: str
    """Input prompt or question cached in Redis"""
    response: str
    """Response or answer to the question, cached in Redis"""
    vector_distance: float
    """The semantic distance between the query vector and the stored prompt vector"""
    inserted_at: float
    """Timestamp of when the entry was added to the cache"""
    updated_at: float
    """Timestamp of when the entry was updated in the cache"""
    metadata: dict[str, Any] | None = Field(default=None)
    """Optional metadata stored on the cache entry"""
    filters: dict[str, Any] | None = Field(default=None)
    """Optional filter data stored on the cache entry for customizing retrieval"""

    # Allow extra fields to simplify handling filters
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="before")
    @classmethod
    def validate_cache_hit(cls, values: dict[str, Any]) -> dict[str, Any]:
        # Deserialize metadata if necessary
        if "metadata" in values and isinstance(values["metadata"], str):
            values["metadata"] = deserialize(values["metadata"])

        # Collect any extra fields and store them as filters
        extra_data = values.pop("__pydantic_extra__", {}) or {}
        if extra_data:
            current_filters = values.get("filters") or {}
            if not isinstance(current_filters, dict):
                current_filters = {}
            current_filters.update(extra_data)
            values["filters"] = current_filters

        return values

    def to_dict(self) -> dict[str, Any]:
        """Convert this model to a dictionary, merging filters into the result."""
        data = self.model_dump(exclude_none=True)
        if data.get("filters"):
            data.update(data["filters"])
            del data["filters"]
        return data


# The cache sets these vector attributes itself: the vectorizer decides dims
# and datatype, and distance thresholds are COSINE distances.
CACHE_OWNED_VECTOR_ATTRS = ("dims", "datatype", "distance_metric")

# The settings each vector index algorithm takes, as in an index schema.
VECTOR_INDEX_SETTINGS: dict[str, type[BaseVectorFieldAttributes]] = {
    "flat": FlatVectorFieldAttributes,
    "hnsw": HNSWVectorFieldAttributes,
    "svs-vamana": SVSVectorFieldAttributes,
}

# FT.INFO does not report these vector settings, and reads SVS-VAMANA
# compression back as LVQ4x4, so a schema read from Redis shows defaults for
# them. The cache cannot check them on an existing index.
UNCHECKED_VECTOR_ATTRS = (
    "block_size",
    "initial_cap",
    "ef_runtime",
    "epsilon",
    "search_window_size",
    "compression",
    "reduce",
)


def validate_vector_index_config(
    vector_index_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check a SemanticCache ``vector_index_config`` and return its attributes.

    ``algorithm`` defaults to ``"flat"``. Every other key must be a setting of
    that algorithm's vector field, with the same name as in an index schema.
    HNSW ``rerank`` is left out: it applies only to disk HNSW in Flex
    databases, and other Redis deployments refuse it at ``FT.CREATE``. Values
    are checked when the schema is built.

    Raises:
        TypeError: If the config is not a dict, or the algorithm is not a string.
        ValueError: If the algorithm is unknown, or a key is set by the cache
            or is not a setting of the algorithm.
    """
    if vector_index_config is None:
        return {"algorithm": "flat"}
    if not isinstance(vector_index_config, dict):
        raise TypeError(
            "vector_index_config must be a dict, such as {'algorithm': 'hnsw'}."
        )

    attrs = dict(vector_index_config)
    algorithm = attrs.pop("algorithm", "flat")
    if not isinstance(algorithm, str):
        raise TypeError("vector_index_config['algorithm'] must be a string.")
    algorithm = algorithm.lower()
    if algorithm not in VECTOR_INDEX_SETTINGS:
        raise ValueError(
            f"Unknown vector_index_config algorithm {algorithm!r}. "
            f"Use one of: {', '.join(VECTOR_INDEX_SETTINGS)}."
        )

    owned = [key for key in attrs if key in CACHE_OWNED_VECTOR_ATTRS]
    if owned:
        raise ValueError(
            f"Remove {', '.join(owned)} from vector_index_config: SemanticCache "
            "sets dims and datatype from the vectorizer and always uses the "
            "cosine distance metric."
        )

    allowed = [
        key
        for key in VECTOR_INDEX_SETTINGS[algorithm].model_fields
        if key not in CACHE_OWNED_VECTOR_ATTRS and key not in ("algorithm", "rerank")
    ]
    unknown = [key for key in attrs if key not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown {algorithm} setting in vector_index_config: "
            f"{', '.join(unknown)}. Valid settings: {', '.join(allowed)}."
        )

    return {"algorithm": algorithm, **attrs}


class SemanticCacheIndexSchema(IndexSchema):

    @classmethod
    def from_params(
        cls,
        name: str,
        prefix: str,
        vector_dims: int,
        dtype: str,
        vector_index_config: dict[str, Any] | None = None,
    ):
        """Build the cache schema.

        ``vector_index_config`` picks the vector index algorithm and its
        settings (see ``validate_vector_index_config``). Without it the
        vector field uses FLAT, which finds the exact nearest entries.
        """
        vector_attrs = validate_vector_index_config(vector_index_config)
        try:
            return cls(
                index={"name": name, "prefix": prefix},  # type: ignore
                fields=[  # type: ignore
                    {"name": PROMPT_FIELD_NAME, "type": "text"},
                    {"name": RESPONSE_FIELD_NAME, "type": "text"},
                    {"name": INSERTED_AT_FIELD_NAME, "type": "numeric"},
                    {"name": UPDATED_AT_FIELD_NAME, "type": "numeric"},
                    {
                        "name": CACHE_VECTOR_FIELD_NAME,
                        "type": "vector",
                        "attrs": {
                            **vector_attrs,
                            "dims": vector_dims,
                            "datatype": dtype,
                            "distance_metric": "cosine",
                        },
                    },
                ],
            )
        except ValidationError as e:
            if vector_index_config is None:
                raise
            problems = "; ".join(_describe_error(err) for err in e.errors())
            raise ValueError(
                f"vector_index_config is not valid for {vector_attrs['algorithm']}: "
                f"{problems}"
            ) from e

    def matches_existing(self, existing: IndexSchema) -> bool:
        """Whether an index read from Redis has this cache schema.

        Vector settings that FT.INFO does not report (``UNCHECKED_VECTOR_ATTRS``)
        are left out: the existing index keeps the values it was created with.
        """
        return _checked_schema(existing.to_dict()) == _checked_schema(self.to_dict())


def _checked_schema(schema: dict[str, Any]) -> dict[str, Any]:
    fields = []
    for field in schema["fields"]:
        if field["name"] == CACHE_VECTOR_FIELD_NAME:
            attrs = {
                key: value
                for key, value in field.get("attrs", {}).items()
                if key not in UNCHECKED_VECTOR_ATTRS
            }
            field = {**field, "attrs": attrs}
        fields.append(field)
    return {**schema, "fields": fields}


def _describe_error(err: Any) -> str:
    message = err["msg"].removeprefix("Value error, ")
    name = err["loc"][-1] if err["loc"] else None
    if isinstance(name, str) and name != "attrs":
        return f"{name}: {message}"
    return message
