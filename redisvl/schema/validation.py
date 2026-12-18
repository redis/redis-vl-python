"""
RedisVL Schema Validation Module

This module provides utilities for validating data against RedisVL schemas
using dynamically generated Pydantic models.
"""

import json
from functools import lru_cache
from typing import Any

from jsonpath_ng import parse as jsonpath_parse
from pydantic import BaseModel, Field, field_validator

from redisvl.schema import IndexSchema
from redisvl.schema.fields import BaseField, FieldTypes, VectorDataType
from redisvl.schema.schema import StorageType
from redisvl.schema.type_utils import TypeInferrer
from redisvl.utils.log import get_logger

logger = get_logger(__name__)


class SchemaModelGenerator:
    """
    Generates and caches Pydantic models based on Redis schema definitions.

    This class handles the conversion of RedisVL IndexSchema objects into
    Pydantic models with appropriate field types and validators.
    """

    _model_cache: dict[str, type[BaseModel]] = {}

    @classmethod
    def get_model_for_schema(cls, schema: IndexSchema) -> type[BaseModel]:
        """
        Get or create a Pydantic model for a schema.

        Args:
            schema: The IndexSchema to convert to a Pydantic model

        Returns:
            A Pydantic model class that can validate data against the schema
        """
        # Use schema identifier as cache key
        cache_key = str(hash(json.dumps(schema.to_dict(), sort_keys=True).encode()))

        if cache_key not in cls._model_cache:
            cls._model_cache[cache_key] = cls._create_model(schema)

        return cls._model_cache[cache_key]

    @classmethod
    def _map_field_to_pydantic_type(
        cls, field: BaseField, storage_type: StorageType
    ) -> Any:
        """
        Map Redis field types to appropriate Pydantic types.

        Args:
            field: The Redis field definition
            storage_type: The storage type (HASH or JSON)

        Returns:
            The Pydantic field type

        Raises:
            ValueError: If the field type is not supported
        """
        if field.type == FieldTypes.TEXT:
            return str
        elif field.type == FieldTypes.TAG:
            return str
        elif field.type == FieldTypes.NUMERIC:
            return int | float
        elif field.type == FieldTypes.GEO:
            return str
        elif field.type == FieldTypes.VECTOR:
            # For JSON storage, vectors are always lists
            if storage_type == StorageType.JSON:
                # For int data types, vectors must be ints, otherwise floats
                if field.attrs.datatype in (  # type: ignore
                    VectorDataType.INT8,
                    VectorDataType.UINT8,
                ):
                    return list[int]
                return list[float]
            else:
                return bytes

        # If we get here, the field type is not supported
        raise ValueError(f"Unsupported field type: {field.type}")

    @classmethod
    def _create_model(cls, schema: IndexSchema) -> type[BaseModel]:
        """
        Create a Pydantic model from schema definition using type() approach.

        Args:
            schema: The IndexSchema to convert

        Returns:
            A Pydantic model class with appropriate fields and validators
        """
        # Get storage type from schema
        storage_type = schema.index.storage_type

        # Create annotations dictionary for the dynamic model
        annotations: dict[str, Any] = {}
        class_dict: dict[str, Any] = {}

        # Build annotations and field metadata
        for field_name, field in schema.fields.items():
            field_type = cls._map_field_to_pydantic_type(field, storage_type)

            # Make all fields optional in the model
            annotations[field_name] = field_type | None

            # Add default=None to make fields truly optional (can be missing from input)
            class_dict[field_name] = Field(default=None)

            # Register validators for GEO fields
            if field.type == FieldTypes.GEO:

                def make_geo_validator(fname: str):
                    @field_validator(fname, mode="after")
                    def _validate_geo(cls, value):
                        # Skip validation for None values
                        if value is not None:
                            # Validate against pattern
                            if not TypeInferrer._is_geographic(value):
                                raise ValueError(
                                    f"Geo field '{fname}' value '{value}' is not a valid 'longitude,latitude' pair, e.g. '-122.4194,37.7749'"
                                )
                        return value

                    return _validate_geo

                class_dict[f"validate_{field_name}"] = make_geo_validator(field_name)

            # Register validators for NUMERIC fields
            elif field.type == FieldTypes.NUMERIC:

                def make_numeric_validator(fname: str):
                    # mode='before' so it catches bools before parsing
                    @field_validator(fname, mode="before")
                    def _disallow_bool(cls, value):
                        if isinstance(value, bool):
                            raise ValueError(f"Field '{fname}' cannot be boolean.")
                        return value

                    return _disallow_bool

                class_dict[f"validate_{field_name}"] = make_numeric_validator(
                    field_name
                )

            # Register validators for VECTOR fields
            elif field.type == FieldTypes.VECTOR:
                dims = field.attrs.dims  # type: ignore
                datatype = field.attrs.datatype  # type: ignore

                def make_vector_validator(
                    fname: str, dims: int, datatype: VectorDataType
                ):
                    @field_validator(fname, mode="after")
                    def _validate_vector(cls, value):
                        # Skip validation for None values
                        if value is not None:
                            # Handle list representation
                            if isinstance(value, list):
                                # Validate dimensions
                                if len(value) != dims:
                                    raise ValueError(
                                        f"Vector field '{fname}' must have {dims} dimensions, got {len(value)}"
                                    )
                                # Check range for INT8
                                if datatype == VectorDataType.INT8:
                                    if any(v < -128 or v > 127 for v in value):
                                        raise ValueError(
                                            f"Vector field '{fname}' contains values outside the INT8 range (-128 to 127)"
                                        )
                                # Check range for UINT8
                                elif datatype == VectorDataType.UINT8:
                                    if any(v < 0 or v > 255 for v in value):
                                        raise ValueError(
                                            f"Vector field '{fname}' contains values outside the UINT8 range (0 to 255)"
                                        )
                        return value

                    return _validate_vector

                class_dict[f"validate_{field_name}"] = make_vector_validator(
                    field_name, dims, datatype
                )

        # Create class dictionary with annotations and field metadata
        class_dict.update(
            **{
                "__annotations__": annotations,
                "model_config": {"arbitrary_types_allowed": True, "extra": "allow"},
            }
        )

        # Create the model class using type()
        model_name = f"{schema.index.name}__PydanticModel"
        return type(model_name, (BaseModel,), class_dict)


@lru_cache(maxsize=512)
def _compile_json_path(path: str) -> Any:
    """
    Parse a JSONPath expression, reusing the result for repeated paths.

    Schema field paths are fixed, and parsing costs ~1ms against microseconds to
    evaluate, so validating per field re-did the expensive half every time.
    Sharing one expression is safe: it holds no per-evaluation state.

    Args:
        path: JSONPath expression, with or without the leading ``$``

    Returns:
        The parsed jsonpath-ng expression
    """
    # If path doesn't start with $, add it as per JSONPath spec
    if not path.startswith("$"):
        path = f"$.{path}"

    return jsonpath_parse(path)


def extract_from_json_path(obj: dict[str, Any], path: str) -> Any:
    """
    Extract a value from a nested JSON object using a JSONPath expression.

    Args:
        obj: The object to extract values from
        path: JSONPath expression (e.g., $.field.subfield, $.[*].name)

    Returns:
        The extracted value or None if not found

    Notes:
        This function uses the jsonpath-ng library for proper JSONPath parsing
        and supports the full JSONPath specification including filters, wildcards,
        and array indexing.
    """
    matches = _compile_json_path(path).find(obj)

    # Return the first match value, or None if no matches
    if matches:
        return matches[0].value
    return None


def update_at_json_path(obj: dict[str, Any], path: str, value: Any) -> None:
    """
    Replace, in place, the value that ``extract_from_json_path`` returns.

    Args:
        obj: The object to update
        path: JSONPath expression (e.g., $.field.subfield, $.[*].name)
        value: The new value for the first match. Other matches are unchanged,
            and nothing is written if the path matches nothing.
    """
    matches = _compile_json_path(path).find(obj)
    if matches:
        matches[0].full_path.update(obj, value)


def validate_object(schema: IndexSchema, obj: dict[str, Any]) -> dict[str, Any]:
    """
    Validate an object against a schema.

    Args:
        schema: The IndexSchema to validate against
        obj: The object to validate

    Returns:
        Validated object with any type coercions applied

    Raises:
        ValueError: If validation fails with enhanced error message
    """
    # Get Pydantic model for this schema
    model_class = SchemaModelGenerator.get_model_for_schema(schema)

    # Prepare object for validation
    # Handle nested JSON if needed
    if schema.index.storage_type == StorageType.JSON:
        # Extract values from nested paths
        flat_obj = {}
        for field_name, field in schema.fields.items():
            if field.path:
                value = extract_from_json_path(obj, field.path)
                if value is not None:
                    flat_obj[field_name] = value
            elif field_name in obj:
                flat_obj[field_name] = obj[field_name]
        aliased: dict[str, str] = {}
    else:
        # A hash field indexed under another name (``path AS name``) is
        # validated as that name, from its hash field, so one hash field
        # indexed twice is checked against both definitions.
        aliased = {
            field_name: field.path
            for field_name, field in schema.fields.items()
            if field.path and field.path in obj and field_name not in obj
        }
        flat_obj = {**obj, **{name: obj[path] for name, path in aliased.items()}}

    # Validate against model
    validated = model_class.model_validate(flat_obj).model_dump(exclude_none=True)
    # Write an aliased value back to its hash field, unless that hash field is
    # also a field of its own, which validated it directly.
    for name, path in aliased.items():
        value = validated.pop(name, None)
        if value is not None and path not in schema.fields:
            validated[path] = value
    return validated
