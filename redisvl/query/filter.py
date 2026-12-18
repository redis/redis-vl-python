import datetime
import math
import numbers
import re
from enum import Enum, StrEnum
from functools import wraps
from typing import Any, Callable

from redisvl.schema.type_utils import GEO_LATITUDE_RANGE, GEO_LONGITUDE_RANGE
from redisvl.utils.token_escaper import TokenEscaper

# disable mypy error for dunder method overrides
# mypy: disable-error-code="override"


class Inclusive(StrEnum):
    """Enum for valid inclusive options"""

    BOTH = "both"
    """Inclusive of both sides of range (default)"""
    NEITHER = "neither"
    """Inclusive of neither side of range"""
    LEFT = "left"
    """Inclusive of only left"""
    RIGHT = "right"
    """Inclusive of only right"""


class FilterOperator(Enum):
    EQ = 1
    NE = 2
    LT = 3
    GT = 4
    LE = 5
    GE = 6
    OR = 7
    AND = 8
    LIKE = 9
    IN = 10
    BETWEEN = 11


class FilterField:
    escaper: TokenEscaper = TokenEscaper()
    OPERATORS: dict[FilterOperator, str] = {}

    def __init__(self, field: str):
        self._field = field
        self._value: Any = None
        self._operator: FilterOperator = FilterOperator.EQ

    def equals(self, other: "FilterField") -> bool:
        if not isinstance(other, type(self)):
            return False
        return (self._field == other._field) and (self._value == other._value)

    def _set_value(
        self,
        val: Any,
        val_type: type | tuple[type, ...],
        operator: FilterOperator,
    ):
        # check that the operator is supported by this class
        if operator not in self.OPERATORS:
            raise ValueError(
                f"Operator {operator} not supported by {self.__class__.__name__}. "
                + f"Supported operators are {self.OPERATORS.values()}"
            )
        # check that the value is of the proper type
        if not isinstance(val, val_type):
            raise TypeError(
                f"Right side argument passed to operator {self.OPERATORS[operator]} "
                f"with left side "
                f"argument {self.__class__.__name__} must be of type {val_type}"
            )
        self._value = val
        self._operator = operator

    def is_missing(self) -> "FilterExpression":
        """Create a filter expression for documents missing this field.

        Returns:
            FilterExpression: A filter expression that matches documents where the field is missing.

        .. code-block:: python

            from redisvl.query.filter import Tag, Text, Num, Geo, Timestamp

            f = Tag("brand").is_missing()
            f = Text("title").is_missing()
            f = Num("price").is_missing()
            f = Geo("location").is_missing()
            f = Timestamp("created_at").is_missing()
        """
        return FilterExpression(f"ismissing(@{self._field})")


def check_operator_misuse(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(instance: Any, *args: list[Any], **kwargs: dict[str, Any]) -> Any:
        # Extracting 'other' from positional arguments or keyword arguments
        other = kwargs.get("other") if "other" in kwargs else None
        if not other:
            for arg in args:
                if isinstance(arg, type(instance)):
                    other = arg
                    break

        if isinstance(other, type(instance)):
            raise ValueError(
                "Equality operators are overridden for FilterExpression creation. Use "
                ".equals() for equality checks"
            )
        return func(instance, *args, **kwargs)

    return wrapper


class Tag(FilterField):
    """A Tag filter can be applied to Tag fields

    Note:
        Empty values follow Redis, which has no syntax for an empty set of
        tags. ``None`` means no constraint and renders ``*``. An empty
        collection (``[]``, ``()``, ``set()``, or one holding only ``None``)
        selects no tag, so ``==`` and ``%`` match no document: ``&`` with it
        matches nothing, and ``|`` leaves the other side's matches unchanged.
        ``!=`` an empty collection excludes nothing and renders ``*``. ``""`` is
        a tag of its own, rendered ``@field:{""}``. That needs DIALECT 2 or
        later and ``INDEXEMPTY`` on the field; without ``INDEXEMPTY`` the
        server rejects it in some query positions and silently returns results
        in others, so do not use it on such a field. ``Text`` refuses ``""``
        because its server-side failure happens even on a correctly indexed
        field; this one only on a field indexed without ``INDEXEMPTY``.

    .. code-block:: python

        from redisvl.query.filter import Tag

        allowed = (Tag("tenant") == "acme") & (Tag("groups") == user_groups)
        # user_groups == []  ->  matches no document
    """

    OPERATORS: dict[FilterOperator, str] = {
        FilterOperator.EQ: "==",
        FilterOperator.NE: "!=",
        FilterOperator.IN: "==",
        FilterOperator.LIKE: "%",
    }
    OPERATOR_MAP: dict[FilterOperator, str] = {
        FilterOperator.EQ: "@%s:{%s}",
        FilterOperator.NE: "(-@%s:{%s})",
        FilterOperator.IN: "@%s:{%s}",
        FilterOperator.LIKE: "@%s:{%s}",
    }
    SUPPORTED_VAL_TYPES = (list, set, tuple, str, type(None))

    # `==` and `!=` escape each value with `TAG_VALUE_ESCAPED_CHARS`, so a `|`
    # inside one value is literal. Values are escaped individually before being
    # joined, so the list form that renders a union deliberately still works.
    # `%` uses `TAG_PATTERN_ESCAPED_CHARS`, which keeps `*`, `?` and `|` live.
    escaper: TokenEscaper = TokenEscaper.for_tags()

    # RediSearch has no empty tag set: `@f:{}` is a syntax error, and an empty
    # collection of tags selects no tag at all. So it is rendered as a
    # contradiction over this value, which no document can satisfy. The value
    # is arbitrary; only the contradiction matters.
    _NO_MATCH_TAG = "redisvl_no_match"

    def _set_tag_value(
        self, other: list[str] | set[str] | str | None, operator: FilterOperator
    ):
        if isinstance(other, (list, set, tuple)):
            try:
                other = [str(val) for val in other if val is not None]
            except ValueError:
                raise ValueError("All tags within collection must be strings")
        elif isinstance(other, str):
            other = [other]

        self._set_value(other, self.SUPPORTED_VAL_TYPES, operator)

    @check_operator_misuse
    def __eq__(self, other: list[str] | str) -> "FilterExpression":
        """Create a Tag equality filter expression.

        Args:
            other (Union[List[str], str]): The tag(s) to filter on.

        .. code-block:: python

            from redisvl.query.filter import Tag

            f = Tag("brand") == "nike"
        """
        self._set_tag_value(other, FilterOperator.EQ)
        return FilterExpression(str(self))

    @check_operator_misuse
    def __ne__(self, other: list[str] | str) -> "FilterExpression":
        """Create a Tag inequality filter expression.

        Args:
            other (Union[List[str], str]): The tag(s) to filter on.

        .. code-block:: python

            from redisvl.query.filter import Tag
            f = Tag("brand") != "nike"

        """
        self._set_tag_value(other, FilterOperator.NE)
        return FilterExpression(str(self))

    def __mod__(self, other: list[str] | str) -> "FilterExpression":
        """Create a Tag wildcard filter expression for pattern matching.

        This enables wildcard pattern matching on tag fields using the ``*``
        character. Unlike the equality operator, wildcards are not escaped,
        allowing patterns with wildcards in any position, such as prefix
        (``"tech*"``), suffix (``"*tech"``), or middle (``"*tech*"``)
        matches.

        Args:
            other (Union[List[str], str]): The tag pattern(s) to filter on.
                Use ``*`` for wildcard matching (e.g., ``"tech*"``, ``"*tech"``,
                or ``"*tech*"``).

        .. code-block:: python

            from redisvl.query.filter import Tag

            f = Tag("category") % "tech*"               # Prefix match
            f = Tag("category") % "*tech"               # Suffix match
            f = Tag("category") % "*tech*"              # Contains match
            f = Tag("category") % "elec*|*soft"         # Multiple wildcard patterns
            f = Tag("category") % ["tech*", "*science"] # List of patterns

        """
        self._set_tag_value(other, FilterOperator.LIKE)
        return FilterExpression(str(self))

    @property
    def _formatted_tag_value(self) -> str:
        # For LIKE operator, preserve wildcards (*) in the pattern
        preserve_wildcards = self._operator == FilterOperator.LIKE
        # An empty tag has no characters to escape, and RediSearch spells it
        # as a quoted empty string.
        return "|".join(
            [
                self.escaper.escape(tag, preserve_wildcards) if tag else '""'
                for tag in self._value
            ]
        )

    def __str__(self) -> str:
        """Return the Redis Query string for the Tag filter"""
        if self._value is None:
            return "*"

        if not self._value:
            if self._operator == FilterOperator.NE:
                return "*"
            return _NO_MATCH_TEMPLATE.format(field=self._field, tag=self._NO_MATCH_TAG)

        return self.OPERATOR_MAP[self._operator] % (
            self._field,
            self._formatted_tag_value,
        )


_NO_MATCH_TEMPLATE = "(@{field}:{{{tag}}} -@{field}:{{{tag}}})"
# The same field on both sides, or it is not a contradiction.
_NO_MATCH = re.compile(
    r"\(@(?P<field>[^:\s]+):\{%(tag)s\} -@(?P=field):\{%(tag)s\}\)"
    % {"tag": re.escape(Tag._NO_MATCH_TAG)}
)


def _matches_nothing(rendered: str) -> bool:
    """Report whether a rendered filter is exactly the no-match clause."""
    return _NO_MATCH.fullmatch(rendered) is not None


def _coerce_to_number(value: Any, owner: str, name: str) -> int | float:
    """Return a numeric filter value as a plain int or float.

    Coercion rather than the type check is the guard: every numeric value is
    formatted into the query string, so a subclass overriding __str__ would
    satisfy isinstance and inject syntax. int() and float() return builtins
    regardless, which strips the override.

    A non-`numbers.Real` is rejected rather than converted, which is why
    `Decimal` does not pass despite `float(Decimal("1.5"))` working: its exact
    decimal arithmetic is different semantics, not a different spelling.

    ``owner`` and ``name`` only label the error -- pass the class that took the
    value and the parameter it arrived as.
    """
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        try:
            coerced = float(value)
        except OverflowError:
            # A `Real` too large to convert, such as `Fraction(10**400, 1)`.
            # Finite, but unrepresentable, so it leaves by the documented door
            # rather than as an `OverflowError` from the conversion.
            raise ValueError(
                f"{owner} {name} is too large to represent as a float"
            ) from None
        if math.isnan(coerced):
            # Renders `@field:[nan ...]`, which RediSearch rejects outright.
            raise ValueError(f"{owner} {name} cannot be NaN")
        return coerced
    raise TypeError(
        f"{owner} {name} must be an int, a float, or another "
        f"numbers.Real; got {type(value).__name__}"
    )


def _coerce_to_number_within(
    value: Any, owner: str, name: str, bounds: tuple[float, float]
) -> int | float:
    """Coerce, then require a finite value inside ``bounds``, both ends included.

    Separate from _coerce_to_number because `Num` renders `-inf` and `+inf` by
    design -- they are literal text in its own operator templates -- while a
    coordinate has a domain and does not.

    `isfinite` is checked separately rather than left to the range, so an
    infinite bound could not admit an infinite value. It is checked *second*
    because `isfinite` itself raises `OverflowError` on an int too large to
    convert, while the comparison handles one fine -- so the range rejects
    `10**400` before finiteness is ever asked.
    """
    minimum, maximum = bounds
    coerced = _coerce_to_number(value, owner, name)
    if not minimum <= coerced <= maximum or not math.isfinite(coerced):
        raise ValueError(
            f"{owner} {name} must be a finite number in "
            f"[{minimum}, {maximum}]; got {coerced!r}"
        )
    return coerced


class GeoSpec:
    """The operand for a FilterExpression on a Geo field.

    Every argument is formatted into the query string, so each is coerced and
    checked at the constructor -- the coordinates and unit here, the radius in
    `GeoRadius` -- so the caller's own value selects or scopes, and never itself
    renders. Unchecked, a value carrying `]` would close the geo clause and
    have its remainder parsed as query syntax, and an injected `|` binds looser
    than the implicit space-AND, so it would lift to the root of the parse tree
    and any surrounding filter would stop constraining the query.
    """

    # Immutable because it is public, shared, and interpolated into the error
    # message, so a mutable default is state any caller could corrupt for every
    # other. Annotated loosely so a subclass can still widen it.
    GEO_UNITS: tuple[str, ...] = ("m", "km", "mi", "ft")
    # The index bounds, not the wider ones Redis accepts in a query: measured on
    # Redis 8, a centre with latitude past +/-85.05112878 but within +/-90 is
    # accepted and matches nothing at any radius, so it fails here instead.
    LONGITUDE_RANGE = GEO_LONGITUDE_RANGE
    LATITUDE_RANGE = GEO_LATITUDE_RANGE

    def __init__(self, longitude: float, latitude: float, unit: str = "km"):
        # Unit first, so which error a caller sees when more than one argument
        # is bad is fixed rather than incidental.
        self._unit = self._canonical_unit(unit)
        owner = type(self).__name__
        self._longitude = _coerce_to_number_within(
            longitude, owner, "longitude", self.LONGITUDE_RANGE
        )
        self._latitude = _coerce_to_number_within(
            latitude, owner, "latitude", self.LATITUDE_RANGE
        )

    @classmethod
    def _canonical_unit(cls, unit: str) -> str:
        """Return the library's own spelling of ``unit``.

        `str.lower` already returns a builtin `str`, so a `str` subclass
        overriding `__str__` cannot reach the query string. An object whose
        `lower()` and `__eq__` merely *match* a known unit still could, and
        returning the matched element of GEO_UNITS closes that -- without an
        isinstance check, which would reject a legitimate `str` subclass.
        """
        # Looked up rather than caught, so an `AttributeError` raised from
        # inside a caller's own `lower()` is not misreported as a bad unit.
        # Still no isinstance check: anything that spells itself lowercase is
        # welcome, and one that cannot is a bad value rather than an internal
        # error, so it leaves by the documented door.
        lower = getattr(unit, "lower", None)
        if lower is None:
            raise ValueError(f"Unit must be one of {cls.GEO_UNITS}")
        requested = lower()
        for known in cls.GEO_UNITS:
            if known == requested:
                return known
        raise ValueError(f"Unit must be one of {cls.GEO_UNITS}")


class GeoRadius(GeoSpec):
    """A GeoRadius is a GeoSpec representing a geographic radius."""

    def __init__(
        self,
        longitude: float,
        latitude: float,
        radius: float = 1,
        unit: str = "km",
    ):
        """Create a GeoRadius specification (GeoSpec)

        Args:
            longitude (float): The longitude of the center of the radius, in
                degrees, from -180 to 180.
            latitude (float): The latitude of the center of the radius, in
                degrees, from -85.05112878 to 85.05112878, the range Redis
                indexes.
            radius (float, optional): The radius of the circle, in ``unit``,
                greater than 0. Fractional radii are sent as given, so 0.5 with
                a unit of "km" is half a kilometre. Defaults to 1.
            unit (str, optional): The unit of the radius. Defaults to "km".

        Raises:
            TypeError: If a coordinate or the radius is not an ``int``, a
                ``float``, or another ``numbers.Real``. numpy scalars qualify;
                ``Decimal`` and ``str`` do not.
            ValueError: If a coordinate is NaN, infinite, or outside its range,
                if the radius is NaN, infinite, or not greater than 0, or if
                the unit is not a string spelling one of "m", "km", "mi", or
                "ft".
        """
        super().__init__(longitude, latitude, unit)
        owner = type(self).__name__
        radius = _coerce_to_number(radius, owner, "radius")
        # Not `_coerce_to_number_within`: a radius is a positive magnitude
        # rather than a bounded coordinate, so its lower bound is exclusive.
        # Measured on 8.4.5, `@loc:[-122.4 37.7 0 km]` and the same with `-5`
        # both answer `Invalid GeoFilter radius`.
        # A comparison rather than `math.isfinite`, which raises `OverflowError`
        # on an int too large to convert to a float. Chaining rejects zero, a
        # negative, an infinity and a NaN, and admits a huge int, which is
        # finite and renders exactly.
        if not 0 < radius < math.inf:
            raise ValueError(
                f"{owner} radius must be a finite number greater than 0; "
                f"got {radius!r}"
            )
        if isinstance(radius, float) and radius.is_integer():
            # `repr` switches to exponent form at 1e16, and `@loc:[... 1e+20 km]`
            # is a syntax error at DIALECT 1 -- the Redis 8 server default, which
            # is what a rendered filter meets if it is run outside a RedisVL
            # query class. Every float that large is integral, so an int renders
            # the same value without an exponent. Only a positive exponent is a
            # problem; `1e-05` parses at both dialects, so a small radius needs
            # no treatment.
            radius = int(radius)
        self._radius = radius

    def get_args(self) -> list[float | int | str]:
        return [self._longitude, self._latitude, self._radius, self._unit]


class Geo(FilterField):
    """A Geo is a FilterField representing a geographic (longitude, latitude)
    field in a Redis index.

    Note:
        Redis indexes latitudes only within +/-85.05112878 degrees (EPSG:900913).
        A document nearer a pole than that is silently left out of the index,
        and `GeoRadius` refuses a centre nearer a pole than that, which Redis
        would accept and match nothing with at any radius.
    """

    OPERATORS: dict[FilterOperator, str] = {
        FilterOperator.EQ: "==",
        FilterOperator.NE: "!=",
    }
    OPERATOR_MAP: dict[FilterOperator, str] = {
        # The third `%s` is the radius, and a string conversion is deliberate:
        # an integer one truncates a fractional radius toward zero, and a
        # sub-unit radius then renders `0`, which the server rejects. Nothing
        # here guards the type -- `GeoRadius` coerces every argument to a
        # builtin, and that coercion is the guard.
        FilterOperator.EQ: "@%s:[%s %s %s %s]",
        FilterOperator.NE: "(-@%s:[%s %s %s %s])",
    }
    SUPPORTED_VAL_TYPES = (GeoSpec, type(None))

    @check_operator_misuse
    def __eq__(self, other) -> "FilterExpression":
        """Create a geographic filter within a specified GeoRadius.

        Args:
            other (GeoRadius): The geographic spec to filter on.

        .. code-block:: python

            from redisvl.query.filter import Geo, GeoRadius

            f = Geo("location") == GeoRadius(-122.4194, 37.7749, 1, unit="m")

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.EQ)  # type: ignore
        return FilterExpression(str(self))

    @check_operator_misuse
    def __ne__(self, other: GeoRadius) -> "FilterExpression":
        """Create a geographic filter outside of a specified GeoRadius.

        Args:
            other (GeoRadius): The geographic spec to filter on.

        .. code-block:: python

            from redisvl.query.filter import Geo, GeoRadius

            f = Geo("location") != GeoRadius(-122.4194, 37.7749, 1, unit="m")

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.NE)  # type: ignore
        return FilterExpression(str(self))

    def __str__(self) -> str:
        """Return the Redis Query string for the Geo filter"""
        if not self._value:
            return "*"

        return self.OPERATOR_MAP[self._operator] % (
            self._field,
            *self._value.get_args(),
        )


class Num(FilterField):
    """A Num is a FilterField representing a numeric field in a Redis index."""

    OPERATORS: dict[FilterOperator, str] = {
        FilterOperator.EQ: "==",
        FilterOperator.NE: "!=",
        FilterOperator.LT: "<",
        FilterOperator.GT: ">",
        FilterOperator.LE: "<=",
        FilterOperator.GE: ">=",
        FilterOperator.BETWEEN: "between",
    }
    OPERATOR_MAP: dict[FilterOperator, str] = {
        FilterOperator.EQ: "@%s:[%s %s]",
        FilterOperator.NE: "(-@%s:[%s %s])",
        FilterOperator.GT: "@%s:[(%s +inf]",
        FilterOperator.LT: "@%s:[-inf (%s]",
        FilterOperator.GE: "@%s:[%s +inf]",
        FilterOperator.LE: "@%s:[-inf %s]",
    }

    SUPPORTED_VAL_TYPES = (int, float, type(None))

    def __eq__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric equality filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num
            f = Num("zipcode") == 90210

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.EQ)
        return FilterExpression(str(self))

    def __ne__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric inequality filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("zipcode") != 90210

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.NE)
        return FilterExpression(str(self))

    def __gt__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric greater than filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("age") > 18

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.GT)
        return FilterExpression(str(self))

    def __lt__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric less than filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("age") < 18

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.LT)
        return FilterExpression(str(self))

    def __ge__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric greater than or equal to filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("age") >= 18

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.GE)
        return FilterExpression(str(self))

    def __le__(self, other: int | float) -> "FilterExpression":
        """Create a Numeric less than or equal to filter expression.

        Args:
            other (Union[int, float]): The value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("age") <= 18

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.LE)
        return FilterExpression(str(self))

    @staticmethod
    def _validate_inclusive_string(inclusive: str) -> Inclusive:
        try:
            return Inclusive(inclusive)
        except:
            raise ValueError(
                f"Invalid inclusive value must be: {[i.value for i in Inclusive]}"
            )

    @classmethod
    def _coerce_numeric(cls, value: Any, name: str = "value") -> int | float:
        """Bind this class's name to the shared numeric coercion.

        The seam a subclass would widen, and what lets ``Timestamp`` report its
        own name through ``cls``. See ``_coerce_to_number`` for why coercion,
        rather than the type check, is the guard.
        """
        return _coerce_to_number(value, cls.__name__, name)

    def _set_value(
        self,
        val: Any,
        val_type: type | tuple[type, ...],
        operator: FilterOperator,
    ):
        """Type-check as usual, then coerce, so no operator formats a subclass."""
        super()._set_value(val, val_type, operator)
        if self._value is not None:
            self._value = self._coerce_numeric(self._value)

    def _format_inclusive_between(
        self, inclusive: Inclusive, start: int | float, end: int | float
    ) -> str:
        if inclusive.value == Inclusive.BOTH.value:
            return f"@{self._field}:[{start} {end}]"

        if inclusive.value == Inclusive.NEITHER.value:
            return f"@{self._field}:[({start} ({end}]"

        if inclusive.value == Inclusive.LEFT.value:
            return f"@{self._field}:[{start} ({end}]"

        if inclusive.value == Inclusive.RIGHT.value:
            return f"@{self._field}:[({start} {end}]"

        raise ValueError(f"Inclusive value not found")

    def between(
        self, start: int | float, end: int | float, inclusive: str = "both"
    ) -> "FilterExpression":
        """Operator for searching values between two numeric values.

        Args:
            start (Union[int, float]): The lower bound of the range.
            end (Union[int, float]): The upper bound of the range.
            inclusive (str, optional): Which bounds to include: "both",
                "neither", "left" or "right". Defaults to "both".

        Raises:
            TypeError: If either bound is not an ``int``, a ``float``, or
                another ``numbers.Real``. numpy scalars qualify; ``Decimal``
                and ``str`` do not.
            ValueError: If either bound is NaN, or if ``inclusive`` is not one
                of the four accepted values.

        .. code-block:: python

            from redisvl.query.filter import Num

            f = Num("age").between(18, 65)
            f = Num("age").between(18, 65, inclusive="neither")

        """
        # between() is the one operator that never reaches _set_value.
        checked_start = self._coerce_numeric(start, "start")
        checked_end = self._coerce_numeric(end, "end")
        inclusive_value = self._validate_inclusive_string(inclusive)

        return FilterExpression(
            self._format_inclusive_between(inclusive_value, checked_start, checked_end)
        )

    def __str__(self) -> str:
        """Return the Redis Query string for the Numeric filter"""
        if self._value is None:
            return "*"
        if self._operator == FilterOperator.EQ or self._operator == FilterOperator.NE:
            return self.OPERATOR_MAP[self._operator] % (
                self._field,
                self._value,
                self._value,
            )
        else:
            return self.OPERATOR_MAP[self._operator] % (self._field, self._value)


# The characters a backslash may escape inside a quoted phrase: the term
# separators, whose escape the query parser and the indexer both read as joining
# the character into the term, and the backslash itself. The underscore is not
# a separator, but its escape stays too: the indexer keeps it in the term, and
# under DIALECT 1 the parser drops a `_` that stands alone as a term of a
# phrase. The quote is left out because escaping one is what moves a phrase's
# end, and the tab because the indexer drops an escaped tab. The MCP filter
# backstop accepts a phrase only if its escapes come from this set, and reads
# it from here.
_PHRASE_ESCAPABLE = frozenset(" !#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")

# Control characters, which the indexer drops from a term. The tab separates
# terms instead, so it is left alone unless escaped, and NUL ends the indexed
# text altogether, so a value holding one is refused rather than rendered.
_PHRASE_DROPPED = frozenset(map(chr, [*range(0x01, 0x09), *range(0x0A, 0x20), 0x7F]))

# What the indexer drops together with the backslash escaping it.
_PHRASE_UNESCAPED = _PHRASE_DROPPED | {"\t"}

# What the indexer splits terms at, among the characters a rendered phrase body
# can still hold unescaped.
_TERM_SEPARATORS = (_PHRASE_ESCAPABLE - {"\\", "_"}) | {"\t"}


def _phrase_value(value: str) -> str:
    """Return `value` as the body of a quoted phrase that ends where it appears to.

    Each character goes the way the indexer took it, so the phrase asks for the
    terms the document stored:

    - A backslash before a character in `_PHRASE_ESCAPABLE` stays, since the
      parser joins that pair into the term as the indexer did (`foo\\-bar`
      indexes `foo-bar`).
    - A control character goes, with any backslash before it, and so does an
      escaped tab.
    - Any other backslash goes, as the indexer dropped it where the parser
      would keep it (`C:\\Users\\bob` indexes `usersbob`).
    - A `"` or any other bare term separator becomes a space. The indexer
      split terms at each, so the phrase asks for the same terms, while the
      parser would misread some: it ends the phrase at a quote, keeps a `$`
      inside the term, and under DIALECT 1 rejects `:`, `@`, `-` and a dozen
      more as syntax.
    - A bare `_` is escaped, since DIALECT 1 drops one that stands alone as a
      term of the phrase, while the indexer kept it.

    Some stored text stays out of reach. An escaped quote cannot be carried,
    and the parser reads an escaped backslash differently from the indexer:
    before `_` it drops it, and it reads a run of them as one.

    A body ending in a backslash makes the parser pair the closing quote with a
    later one, so a space follows it. (The membership tests rely on an empty
    slice being in neither set.)

    Raises:
        ValueError: If `value` leaves no term, such as one of nothing but
            separators, since the phrase would then match no document with
            `==` and every document with `!=`. Also if it holds a NUL, since
            the indexer stops reading a document's text there, so no phrase
            matches what a document holding that value stored.
    """
    if "\x00" in value:
        raise ValueError(f"Text value {value!r} holds a NUL, which cannot be matched")

    body = []
    position = 0
    while position < len(value):
        character = value[position]
        if character == "\\":
            following = value[position + 1 : position + 2]
            if following in _PHRASE_ESCAPABLE:
                body.append(character + following)
            if following in _PHRASE_ESCAPABLE or following in _PHRASE_UNESCAPED:
                position += 2
                continue
        elif character == '"' or character in _TERM_SEPARATORS:
            body.append(" ")
        elif character == "_":
            body.append("\\_")
        elif character not in _PHRASE_DROPPED:
            body.append(character)
        position += 1

    rendered = "".join(body)
    # A kept escape pair is a term of its own; otherwise a term needs a
    # character the indexer does not separate at.
    if "\\" not in rendered and all(c in _TERM_SEPARATORS for c in rendered):
        raise ValueError(
            f"Text value {value!r} leaves no searchable term to match as a phrase"
        )
    if rendered.endswith("\\"):
        rendered += " "
    return rendered


class Text(FilterField):
    """A Text is a FilterField representing a text field in a Redis index.

    Note:
        ``==`` and ``!=`` match the value as a literal phrase, read the way
        the document's own text was indexed: punctuation separates terms, and
        a ``\\`` joins what follows it into the term, so ``user@x.com``,
        ``C:\\Users\\bob`` and ``foo\\-bar`` each match a document holding
        that text, under any query dialect. Stored text with an escaped quote
        (``\\"``), or with an escaped backslash before ``_`` or before
        another escaped backslash, cannot be matched this way, and an index
        with a ``LANGUAGE`` that tokenizes differently, such as Chinese, may
        miss text the default tokenizer would split. A value that leaves no
        term, such as one of nothing but punctuation or whitespace, raises
        ``ValueError``, since it could match no document with ``==`` and
        would match every document with ``!=``. So does a value holding a
        NUL, because the indexer stops reading text there. Stopwords are not
        checked, as they depend on the index: under DIALECT 1 a phrase that
        starts with one is a syntax error, and under later dialects a phrase
        of nothing but stopwords matches no document with ``==`` and every
        document with ``!=``. ``%`` is the pattern operator and interpolates
        its value untouched.

        An empty string raises ``ValueError``; pass ``None`` for no constraint.
    """

    OPERATORS: dict[FilterOperator, str] = {
        FilterOperator.EQ: "==",
        FilterOperator.NE: "!=",
        FilterOperator.LIKE: "%",
    }
    OPERATOR_MAP: dict[FilterOperator, str] = {
        FilterOperator.EQ: '@%s:("%s")',
        FilterOperator.NE: '(-@%s:"%s")',
        FilterOperator.LIKE: "@%s:(%s)",
    }
    SUPPORTED_VAL_TYPES = (str, type(None))

    # `%` is the pattern operator: its value is raw by design, which is what
    # makes `*`, `%%` and `|` work. Listing the exception rather than the rule
    # means a new operator -- or a subclass adding one -- is contained unless it
    # opts out here.
    _RAW_VALUE_OPERATORS = frozenset({FilterOperator.LIKE})

    def _set_value(
        self,
        val: Any,
        val_type: type | tuple[type, ...],
        operator: FilterOperator,
    ):
        """Refuse a value no filter can ask for before storing it, so that
        rendering a stored value never raises."""
        if isinstance(val, str) and not val:
            # `@f:("")` is how RediSearch asks for an empty string, but after a
            # TAG clause the server checks it against that tag field's
            # `INDEXEMPTY` instead of this field's (measured on 8.4: `@t:{a}
            # @x:("")` fails with `x` indexed empty, `@x:("") @t:{a}` does not).
            # Rendering it would make a filter's meaning depend on operand
            # order, so it is refused. `None` is how to ask for no constraint,
            # and `is_missing()` finds an absent field.
            raise ValueError(
                f"{self.__class__.__name__} value must be a non-empty string; "
                "pass None for no constraint"
            )
        if isinstance(val, str) and operator not in self._RAW_VALUE_OPERATORS:
            _phrase_value(val)
        super()._set_value(val, val_type, operator)

    @check_operator_misuse
    def __eq__(self, other: str) -> "FilterExpression":
        """Create a Text equality filter expression. These expressions yield
        filters that enforce an exact match on the supplied term(s).

        Args:
            other (str): The text value to filter on.

        Raises:
            ValueError: If the value is empty, holds a NUL, or leaves no
                searchable term.

        .. code-block:: python

            from redisvl.query.filter import Text

            f = Text("job") == "engineer"

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.EQ)
        return FilterExpression(str(self))

    @check_operator_misuse
    def __ne__(self, other: str) -> "FilterExpression":
        """Create a Text inequality filter expression. These expressions yield
        negated filters on exact matches on the supplied term(s). Opposite of an
        equality filter expression.

        Args:
            other (str): The text value to filter on.

        Raises:
            ValueError: If the value is empty, holds a NUL, or leaves no
                searchable term.

        .. code-block:: python

            from redisvl.query.filter import Text

            f = Text("job") != "engineer"

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.NE)
        return FilterExpression(str(self))

    def __mod__(self, other: str) -> "FilterExpression":
        """Create a Text "LIKE" filter expression. A flexible expression that
        yields filters that can use a variety of additional operators like
        wildcards (*), fuzzy matches (%%), or combinatorics (|) of the supplied
        term(s).

        Args:
            other (str): The text value to filter on.

        .. code-block:: python

            from redisvl.query.filter import Text

            f = Text("job") % "engine*"         # suffix wild card match
            f = Text("job") % "%%engine%%"      # fuzzy match w/ Levenshtein Distance
            f = Text("job") % "engineer|doctor" # contains either term in field
            f = Text("job") % "engineer doctor" # contains both terms in field

        Note:
            The value is interpolated raw, which is what makes ``*``, ``%%`` and
            ``|`` work. A value carrying a ``)`` therefore closes this clause and
            has its remainder parsed as query syntax, past any surrounding
            filter. Pass only patterns your own code composes; for a value you
            did not construct, use ``==``, which matches it as a literal phrase.

        """
        self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.LIKE)
        return FilterExpression(str(self))

    def __str__(self) -> str:
        """Return the Redis Query string for the Text filter"""
        if self._value is None:
            return "*"

        value = self._value
        if self._operator not in self._RAW_VALUE_OPERATORS:
            value = _phrase_value(value)

        return self.OPERATOR_MAP[self._operator] % (
            self._field,
            value,
        )


class FilterExpression:
    """A FilterExpression is a logical combination of filters in RedisVL.

    FilterExpressions can be combined using the & and | operators to create
    complex expressions that evaluate to the Redis Query language.

    This presents an interface by which users can create complex queries
    without having to know the Redis Query language.

    .. code-block:: python

        from redisvl.query.filter import Tag, Num

        brand_is_nike = Tag("brand") == "nike"
        price_is_over_100 = Num("price") < 100
        f = brand_is_nike & price_is_over_100

        print(str(f))

        >>> (@brand:{nike} @price:[-inf (100)])

    This can be combined with the VectorQuery class to create a query:

    .. code-block:: python

        from redisvl.query import VectorQuery

        v = VectorQuery(
            vector=[0.1, 0.1, 0.5, ...],
            vector_field_name="product_embedding",
            return_fields=["product_id", "brand", "price"],
            filter_expression=f,
        )

    Note:
        A filter that can match no document, such as ``Tag("g") == []``, is
        rendered as a clause that matches nothing. It is kept in an ``&``,
        where it narrows the result to nothing, and dropped from a ``|``, where
        the other operand already is the result. ``*`` (from ``None``, or
        ``!=`` an empty collection) constrains nothing and is elided from both
        operators, so ``(Tag("f") == None) | (Tag("g") == [])`` still matches
        nothing.

    Note:
        Filter expressions are typically not called directly. Instead they are
        built by combining filter statements using the & and | operators.

    """

    def __init__(
        self,
        _filter: str | None = None,
        operator: FilterOperator | None = None,
        left: "FilterExpression | None" = None,
        right: "FilterExpression | None" = None,
    ):
        self._filter = _filter
        self._operator = operator
        self._left = left
        self._right = right

    def __and__(self, other) -> "FilterExpression":
        return FilterExpression(operator=FilterOperator.AND, left=self, right=other)

    def __or__(self, other) -> "FilterExpression":
        return FilterExpression(operator=FilterOperator.OR, left=self, right=other)

    @staticmethod
    def format_expression(left, right, operator_str) -> str:
        _left, _right = str(left), str(right)
        if _left == _right == "*":
            return _left
        if _left == "*" != _right:
            return _right
        if _right == "*" != _left:
            return _left
        # A union with nothing is the other operand, so the no-match clause is
        # dropped from `|`. It also has to be: at DIALECT 1 a `|` straight after
        # a tag clause's closing brace is a syntax error, so `(@a:{x} | <no
        # match>)` would fail where `@a:{x}` alone, as `main` rendered it,
        # succeeds. It is kept in `&`, where it is what narrows the result.
        if operator_str.strip() == "|":
            if _matches_nothing(_right):
                return _left
            if _matches_nothing(_left):
                return _right
        elif _matches_nothing(_left) and _matches_nothing(_right):
            # Nothing and nothing is nothing. Reducing it to one clause lets an
            # enclosing `|` drop it too, so `x | ([] & [])` renders `x`.
            return _left
        return f"({_left}{operator_str}{_right})"

    def __str__(self) -> str:
        # top level check that allows recursive calls to __str__
        if not self._filter and not self._operator:
            raise ValueError("Improperly initialized FilterExpression")

        # if there's an operator, combine expressions accordingly
        if self._operator:
            if not isinstance(self._left, FilterExpression) or not isinstance(
                self._right, FilterExpression
            ):
                raise TypeError(
                    "Improper combination of filters. Both left and right should be type FilterExpression"
                )

            operator_str = " | " if self._operator == FilterOperator.OR else " "
            return self.format_expression(self._left, self._right, operator_str)

        # check that base case, the filter is set
        if not self._filter:
            raise ValueError("Improperly initialized FilterExpression")
        return self._filter


def is_match_all_filter(filter_expression: str | FilterExpression | None) -> bool:
    """Return True if the filter would match every document in the index.

    ``None`` counts as match-all because it defaults to ``FilterExpression("*")``
    downstream, and a default/empty ``FilterExpression`` -- whose ``str()``
    raises -- is treated the same way rather than surfacing an opaque error.
    That raising case is the reason this exists rather than a bare
    ``str(expr) != "*"`` at each call site.

    Two callers depend on it. The bulk ``*_by_filter`` methods use it to refuse
    an accidental full-index wipe, and the MCP claim-injection path uses it to
    reject an injected clause that renders as the wildcard -- which an
    intersection would otherwise elide, deleting the clause instead of
    narrowing by it.
    """
    if filter_expression is None:
        return True
    try:
        rendered = str(filter_expression).strip()
    except ValueError:
        # Improperly initialized FilterExpression() - treat as the match-all sentinel
        return True
    return rendered in ("", "*")


def render_filter(filter_expression: str | FilterExpression | None) -> str | None:
    """Render a filter expression, or None when it selects every document.

    A ``None``, empty-string, or wildcard (``*``) filter contributes no clause to a
    query: ``*`` is only valid as an entire query, never as one operand of an
    intersection.

    A string filter is returned verbatim and is never escaped, so an untrusted
    value must be built through ``Tag``/``Text``/``Num`` rather than
    interpolated into a filter string by the caller.

    Internal helper; not part of the public API.
    """
    if filter_expression is None:
        return None

    # Coerce before comparing: `FilterField.__eq__` is overloaded to build a
    # filter, so comparing an un-narrowed value against "*" would return a
    # truthy FilterExpression and silently drop the filter.
    if not isinstance(filter_expression, str):
        filter_expression = str(filter_expression)

    filter_expression = filter_expression.strip()
    if not filter_expression or filter_expression == "*":
        return None

    return filter_expression


def intersect_with_filter(
    query: str, filter_expression: str | FilterExpression | None
) -> str:
    """Intersect a query clause with a filter expression.

    Redis Search has no ``AND`` keyword -- intersection is expressed by
    whitespace between clauses, and a literal ``AND`` would be parsed as an
    ordinary search term. The filter is parenthesized so that a ``|`` union
    inside it cannot bind across the intersection.

    ``query`` is inserted unparenthesized, so it must not itself contain a
    top-level ``|``; callers that build a union clause parenthesize it
    themselves. The result is likewise ungrouped -- parenthesize it before
    embedding it as an operand, as a KNN pre-filter does. A wildcard or absent
    filter adds no clause and leaves ``query`` unchanged.

    Internal helper; not part of the public API.
    """
    rendered = render_filter(filter_expression)
    if rendered is None:
        return query

    return f"{query} ({rendered})"


class Timestamp(Num):
    """
    A timestamp filter for querying date/time fields in Redis.

    This filter can handle various date and time formats, including:
    - datetime objects (with or without timezone)
    - date objects
    - ISO-8601 formatted strings
    - Unix timestamps (as integers or floats)

    All timestamps are converted to Unix timestamps in UTC for consistency.
    Bare date values and date-only ISO strings are anchored to the UTC calendar
    day, not the host's local day, and naive datetimes are read as UTC.
    """

    SUPPORTED_TYPES = (
        datetime.datetime,
        datetime.date,
        tuple,  # Date range
        str,  # ISO format
        int,  # Unix timestamp
        float,  # Unix timestamp with fractional seconds
        type(None),
    )

    @staticmethod
    def _is_date(value: Any) -> bool:
        """Check if the value is a date object. Either ISO string or datetime.date."""
        return (
            isinstance(value, datetime.date)
            and not isinstance(value, datetime.datetime)
        ) or (isinstance(value, str) and Timestamp._is_date_only(value))

    @staticmethod
    def _is_date_only(iso_string: str) -> bool:
        """Check if an ISO formatted string only includes date information using regex."""
        # Match YYYY-MM-DD format exactly
        date_pattern = r"^\d{4}-\d{2}-\d{2}$"
        return bool(re.match(date_pattern, iso_string))

    @staticmethod
    def _as_date(value: Any) -> Any:
        """Normalize a date-only ISO string to a date, leaving anything else alone.

        Returns a datetime.date for a "YYYY-MM-DD" string, and the value
        unchanged for every other input, including a date-shaped string that is
        not a real calendar date.
        """
        if isinstance(value, str) and Timestamp._is_date_only(value):
            try:
                return datetime.datetime.strptime(value, "%Y-%m-%d").date()
            except ValueError:
                # Date-shaped but not a real date, e.g. "2023-02-30": _is_date_only
                # only checks the digit pattern. Hand it back so the caller below
                # rejects it with one consistent message.
                return value
        return value

    def _convert_to_timestamp(self, value, end_date=False):
        """
        Convert various inputs to a Unix timestamp (seconds since epoch in UTC).

        Naive datetimes are interpreted as UTC rather than local time.

        Args:
            value: A datetime, date, string, int, or float
            end_date: For a bare date, anchor to the end of that UTC day
                (23:59:59.999999) instead of the start (00:00:00).

        Returns:
            float: Unix timestamp
        """
        if value is None:
            return None

        if isinstance(value, (int, float)):
            # Already a Unix timestamp
            return float(value)

        # Coerce before the fromisoformat call below, which would otherwise turn a
        # date-only string into a midnight datetime and skip the end_date branch.
        value = self._as_date(value)

        if isinstance(value, str):
            # Parse ISO format
            try:
                value = datetime.datetime.fromisoformat(value)
            except ValueError:
                raise ValueError(f"String timestamp must be in ISO format: {value}")

        if isinstance(value, datetime.date) and not isinstance(
            value, datetime.datetime
        ):
            # Convert to max or min if for dates based on end or not
            if end_date:
                value = datetime.datetime.combine(value, datetime.time.max)
            else:
                value = datetime.datetime.combine(value, datetime.time.min)

        # Ensure the datetime is timezone-aware (UTC)
        if isinstance(value, datetime.datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=datetime.timezone.utc)
            else:
                value = value.astimezone(datetime.timezone.utc)

            # Convert to Unix timestamp
            return value.timestamp()

        raise TypeError(f"Unsupported type for timestamp conversion: {type(value)}")

    def __eq__(
        self, other: datetime.datetime | datetime.date | str | int | float
    ) -> FilterExpression:
        """
        Filter for timestamps equal to the specified value.
        For date objects (without time), this matches the entire UTC calendar
        day, from 00:00:00 to 23:59:59.999999 UTC.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        if self._is_date(other):
            # For date objects, match the entire day. Passing the date itself
            # lets _convert_to_timestamp derive the UTC day bounds.
            if isinstance(other, str):
                other = datetime.datetime.strptime(other, "%Y-%m-%d").date()
            assert isinstance(other, datetime.date)  # validate for mypy
            return self.between(other, other)

        timestamp = self._convert_to_timestamp(other)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.EQ)
        return FilterExpression(str(self))

    def __ne__(
        self, other: datetime.datetime | datetime.date | str | int | float
    ) -> FilterExpression:
        """
        Filter for timestamps not equal to the specified value.
        For date objects (without time), this excludes the entire UTC calendar
        day, from 00:00:00 to 23:59:59.999999 UTC.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        if self._is_date(other):
            # For date objects, exclude the entire day by negating exactly the
            # range that __eq__ matches.
            if isinstance(other, str):
                other = datetime.datetime.strptime(other, "%Y-%m-%d").date()
            assert isinstance(other, datetime.date)  # validate for mypy
            start_ts = self._convert_to_timestamp(other)
            end_ts = self._convert_to_timestamp(other, end_date=True)
            return FilterExpression(
                self.OPERATOR_MAP[FilterOperator.NE] % (self._field, start_ts, end_ts)
            )

        timestamp = self._convert_to_timestamp(other)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.NE)
        return FilterExpression(str(self))

    def __gt__(self, other):
        """
        Filter for timestamps greater than the specified value.

        For a bare date (or date-only ISO string), this means after the *end* of
        that UTC day, so the day itself is excluded.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        # end_date anchors a bare date to 23:59:59.999999 so the exclusive lower
        # bound skips the whole day rather than just its first instant.
        timestamp = self._convert_to_timestamp(other, end_date=True)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.GT)
        return FilterExpression(str(self))

    def __lt__(self, other):
        """
        Filter for timestamps less than the specified value.

        For a bare date (or date-only ISO string), this means before the *start*
        of that UTC day, so the day itself is excluded.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        timestamp = self._convert_to_timestamp(other)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.LT)
        return FilterExpression(str(self))

    def __ge__(self, other):
        """
        Filter for timestamps greater than or equal to the specified value.

        For a bare date (or date-only ISO string), this means from the *start* of
        that UTC day, so the day itself is included.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        timestamp = self._convert_to_timestamp(other)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.GE)
        return FilterExpression(str(self))

    def __le__(self, other):
        """
        Filter for timestamps less than or equal to the specified value.

        For a bare date (or date-only ISO string), this means through the *end* of
        that UTC day, so the day itself is included.

        Args:
            other: A datetime, date, ISO string, or Unix timestamp

        Returns:
            self: The filter object for method chaining
        """
        # end_date anchors a bare date to 23:59:59.999999 so the inclusive upper
        # bound covers the whole day rather than just its first instant.
        timestamp = self._convert_to_timestamp(other, end_date=True)
        self._set_value(timestamp, self.SUPPORTED_TYPES, FilterOperator.LE)
        return FilterExpression(str(self))

    def between(self, start, end, inclusive: str = "both"):
        """
        Filter for timestamps between start and end (inclusive).

        Bare dates (and date-only ISO strings) span whole UTC calendar days:
        start anchors to 00:00:00 of its day and end to 23:59:59.999999 of its
        day, so both endpoint days are covered in full.

        Args:
            start: A datetime, date, ISO string, or Unix timestamp
            end: A datetime, date, ISO string, or Unix timestamp
            inclusive: Which endpoints to include -- "both" (default), "left",
                "right", or "neither".

        Returns:
            self: The filter object for method chaining
        """
        inclusive = self._validate_inclusive_string(inclusive)

        start_ts = self._convert_to_timestamp(start)
        end_ts = self._convert_to_timestamp(end, end_date=True)

        expression = self._format_inclusive_between(inclusive, start_ts, end_ts)

        return FilterExpression(expression)
