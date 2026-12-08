"""Dtype helpers for vector re-encoding during index migration."""

from typing import Dict

# Byte-width family of each vector dtype.
_DTYPE_FAMILY: Dict[str, str] = {
    "float64": "8byte",
    "float32": "4byte",
    "float16": "2byte",
    "bfloat16": "2byte",
    "int8": "1byte",
    "uint8": "1byte",
}


def is_same_width_dtype_conversion(source_dtype: str, target_dtype: str) -> bool:
    """Return True when two dtypes share byte width but differ in encoding."""
    if source_dtype == target_dtype:
        return False
    source_family = _DTYPE_FAMILY.get(source_dtype)
    target_family = _DTYPE_FAMILY.get(target_dtype)
    if source_family is None or target_family is None:
        return False
    return source_family == target_family
