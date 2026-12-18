import re
from typing import Any

# The coordinates Redis indexes, both ends included. Latitude stops short of the
# poles because Redis encodes GEO values in the EPSG:900913 projection; a
# document beyond it is silently left out of the index, and a query centre
# beyond it matches nothing at any radius.
GEO_LONGITUDE_RANGE = (-180.0, 180.0)
GEO_LATITUDE_RANGE = (-85.05112878, 85.05112878)


class TypeInferrer:
    """Infers the type of a field based on its value."""

    # Structure only: `_is_geographic` checks the ranges. Measured on Redis 8.4
    # and 8.12, hash and JSON alike, every string this matches is indexed when
    # its coordinates are in range. Outer whitespace is refused because 8.4
    # drops a value with a leading space or any trailing whitespace; whitespace
    # after the comma is indexed by both. A leading zero before another digit
    # is refused, though Redis reads it, so that `infer` does not take a
    # thousands-formatted number such as "1,050" for a coordinate pair. A match
    # is required before `float()` because Python also reads non-ASCII digits,
    # underscores, `nan` and `inf`.
    GEO_PATTERN = re.compile(
        r"\A(?P<lon>[-+]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?),"
        r"[ \t\n\r\f\v]*"
        r"(?P<lat>[-+]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)\Z"
    )

    TYPE_METHOD_MAP = {
        "numeric": "_is_numeric",
        "geo": "_is_geographic",
        "tag": "_is_tag",
        "text": "_is_text",
    }

    @classmethod
    def infer(cls, value: Any) -> str:
        """Infers the field type for a given value.

        Args:
            value: The value to infer the type of.

        Returns:
            The inferred field type as a string.

        Raises:
            ValueError: If the type cannot be inferred.
        """
        for type_name, method_name in cls.TYPE_METHOD_MAP.items():
            if getattr(cls, method_name)(value):
                return type_name
        raise ValueError(f"Unable to infer type for value: {value}")

    @classmethod
    def _is_numeric(cls, value: Any) -> bool:
        """Check if the value is numeric."""
        if not isinstance(value, (int, float, str)):
            return False
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False

    @classmethod
    def _is_tag(cls, value: Any) -> bool:
        """Check if the value is a tag."""
        return isinstance(value, (list, set, tuple)) and all(
            isinstance(v, str) for v in value
        )

    @classmethod
    def _is_text(cls, value: Any) -> bool:
        """Check if the value is text."""
        return isinstance(value, str)

    @classmethod
    def _is_geographic(cls, value: Any) -> bool:
        """Check if the value is a "longitude,latitude" string Redis indexes."""
        if not isinstance(value, str):
            return False
        match = cls.GEO_PATTERN.match(value)
        if match is None:
            return False
        longitude, latitude = float(match["lon"]), float(match["lat"])
        return (
            GEO_LONGITUDE_RANGE[0] <= longitude <= GEO_LONGITUDE_RANGE[1]
            and GEO_LATITUDE_RANGE[0] <= latitude <= GEO_LATITUDE_RANGE[1]
        )
