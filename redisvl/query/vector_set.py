"""Queries and filters for Redis vector sets.

:class:`VectorSetQuery` carries what ``VSIM`` supports, and
:func:`to_vector_set_filter` translates RedisVL filter expressions into the
vector set filter language.

The two filter languages differ in ways that change results, so the
translation is strict and raises on anything it cannot carry over:

- Vector set filters compare JSON attribute values exactly: ``Tag`` and
  ``Text`` equality become case-sensitive string equality, not tag or phrase
  matching. There is no wildcard, fuzzy, geo or missing-field test.
- An element that lacks an attribute the expression mentions never matches,
  even under a negation. ``Tag("t") != "a"`` excludes elements without ``t``,
  where a Query Engine index would include them.
- String literals have no escape syntax. A value is quoted with ``"`` or ``'``,
  whichever it does not contain, and a value containing both cannot be
  expressed.
- Only top-level attributes can be referenced, by names made of ASCII
  letters, digits, underscores and hyphens.

A plain string is passed through unchanged as a native vector set expression,
for constructs the DSL does not cover, such as ``'"a" in .tags'`` on an array
attribute.
"""

import math
import re
from typing import Any

from redisvl.query.filter import FilterClause, FilterExpression, FilterOperator
from redisvl.utils.utils import lazy_import

np = lazy_import("numpy")

# Measured on Redis 8.0 and 8.10: names may hold ASCII letters, digits, "_" and
# "-" (".my-f" is one name, not a subtraction); other characters are a syntax
# error.
_FIELD_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")

_NUM_OPERATORS = {
    FilterOperator.EQ: "==",
    FilterOperator.NE: "!=",
    FilterOperator.GT: ">",
    FilterOperator.LT: "<",
    FilterOperator.GE: ">=",
    FilterOperator.LE: "<=",
}

# Bounds per `inclusive` value of Num.between / Timestamp.between.
_BETWEEN_OPERATORS = {
    "both": (">=", "<="),
    "neither": (">", "<"),
    "left": (">=", "<"),
    "right": (">", "<="),
}


def _field(name: str) -> str:
    if not _FIELD_NAME.fullmatch(name):
        raise ValueError(
            f"Vector set filters can only reference top-level attributes named "
            f"with ASCII letters, digits, '_' and '-'; {name!r} is not one."
        )
    return f".{name}"


def _string(value: str) -> str:
    if '"' not in value:
        return f'"{value}"'
    if "'" not in value:
        return f"'{value}'"
    raise ValueError(
        f"The value {value!r} contains both quote characters, which a vector set "
        "filter cannot express: its string literals have no escape syntax."
    )


def _number(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Vector set filters cannot compare with {value!r}")
    # Positional notation: the filter grammar rejects a negative exponent such
    # as 1.5e-3 (measured on Redis 8.10).
    return np.format_float_positional(number, trim="-")


def _unsupported(clause: FilterClause | None, rendered: str) -> ValueError:
    construct = (
        f"{clause.kind} {getattr(clause.operator, 'name', clause.operator)}"
        if clause is not None
        else rendered
    )
    return ValueError(
        f"The filter {rendered!r} ({construct}) has no vector set equivalent. "
        "Vector set filters support Tag and Text equality, Num and Timestamp "
        "comparisons and ranges, combined with & and |. Pass a native vector "
        "set expression string for anything else."
    )


def _strings_clause(field: str, values: tuple[str, ...], negate: bool) -> str:
    if len(values) == 1:
        expr = f"{field} == {_string(values[0])}"
    else:
        expr = f"{field} in [{', '.join(_string(v) for v in values)}]"
    return f"not ({expr})" if negate else f"({expr})"


def _leaf(expr: FilterExpression) -> str | None:
    rendered = expr._filter or ""
    clause = expr._clause
    if rendered == "*":
        # Match-all leaves, such as Tag("t") == [] or Num("n") == None.
        return None
    if clause is None:
        raise _unsupported(None, rendered)

    if clause.kind in ("Tag", "Text"):
        values = clause.value if isinstance(clause.value, tuple) else (clause.value,)
        if clause.operator in (FilterOperator.EQ, FilterOperator.IN):
            return _strings_clause(_field(clause.field), values, negate=False)
        if clause.operator == FilterOperator.NE:
            return _strings_clause(_field(clause.field), values, negate=True)
        raise _unsupported(clause, rendered)

    if clause.kind in ("Num", "Timestamp"):
        field = _field(clause.field)
        if clause.operator in ("BETWEEN", "NOT_BETWEEN"):
            start, end, inclusive = clause.value
            low, high = _BETWEEN_OPERATORS[inclusive]
            expr_str = (
                f"{field} {low} {_number(start)} and {field} {high} {_number(end)}"
            )
            if clause.operator == "NOT_BETWEEN":
                return f"not ({expr_str})"
            return f"({expr_str})"
        op = (
            _NUM_OPERATORS.get(clause.operator)
            if isinstance(clause.operator, FilterOperator)
            else None
        )
        if op is None:
            raise _unsupported(clause, rendered)
        return f"({field} {op} {_number(clause.value)})"

    raise _unsupported(clause, rendered)


def to_vector_set_filter(
    filter_expression: str | FilterExpression | None,
) -> str | None:
    """Translate a RedisVL filter into a vector set ``FILTER`` expression.

    Args:
        filter_expression: A ``FilterExpression``, a native vector set
            expression string (passed through unchanged), or None.

    Returns:
        The expression to send with ``VSIM ... FILTER``, or None when the
        filter matches everything.

    Raises:
        ValueError: If the filter uses a construct vector sets cannot express.
        TypeError: If the filter is neither a string nor a FilterExpression.

    .. code-block:: python

        from redisvl.query.filter import Num, Tag
        from redisvl.query.vector_set import to_vector_set_filter

        to_vector_set_filter((Tag("genre") == "jazz") & (Num("year") >= 1960))
        # '((.genre == "jazz") and (.year >= 1960))'
    """
    if filter_expression is None:
        return None
    if isinstance(filter_expression, str):
        stripped = filter_expression.strip()
        return stripped or None
    if not isinstance(filter_expression, FilterExpression):
        raise TypeError(
            "filter_expression must be a FilterExpression, a string or None"
        )
    return _translate(filter_expression)


def _translate(expr: FilterExpression) -> str | None:
    if expr._operator is None:
        return _leaf(expr)
    if not isinstance(expr._left, FilterExpression) or not isinstance(
        expr._right, FilterExpression
    ):
        raise TypeError("Improperly combined FilterExpression")
    left, right = _translate(expr._left), _translate(expr._right)
    if expr._operator == FilterOperator.AND:
        if left is None or right is None:
            return left if right is None else right
        return f"({left} and {right})"
    # OR: a match-all side makes the whole disjunction match all.
    if left is None or right is None:
        return None
    return f"({left} or {right})"


class VectorSetQuery:
    """A similarity query against a :class:`~redisvl.index.VectorSet`.

    Exactly one of ``vector``, ``element`` or ``text`` names what to search
    near. ``text`` needs a vector set built with a vectorizer.

    .. code-block:: python

        from redisvl.query import VectorSetQuery
        from redisvl.query.filter import Num

        query = VectorSetQuery(
            vector=[0.1, 0.2, 0.3],
            num_results=5,
            filter_expression=Num("year") >= 2000,
        )
        results = vector_set.query(query)

    Args:
        vector: The query vector.
        element: The id of an element already in the set, whose vector is the
            query (``VSIM ... ELE``).
        text: Text to embed with the vector set's vectorizer.
        num_results: How many results to return. Defaults to 10.
        filter_expression: A ``FilterExpression`` or a native vector set filter
            string. See :func:`to_vector_set_filter` for what translates.
        distance_threshold: Keep only results whose ``vector_distance`` is at
            most this, between 0 and 2. Sent as ``EPSILON``, which is half the
            threshold because vector set scores are ``1 - distance / 2``.
        ef: Search exploration factor; higher improves recall, costs time.
        filter_ef: How many candidates a filtered search may inspect, at least
            1 (server default ``num_results * 100``). Raise it for rare
            filters. The Redis docs describe 0 as unlimited, but Redis 8.0
            to 8.10 reject it, so it is rejected here too.
        return_attributes: Whether to return each element's attributes.
            Defaults to True.
        exact: Run an exact linear scan instead of the graph search
            (``TRUTH``), useful for measuring recall. O(N).
        no_thread: Run in the main thread (``NOTHREAD``). Can block the server.
    """

    def __init__(
        self,
        vector: list[float] | bytes | None = None,
        element: str | None = None,
        text: str | None = None,
        num_results: int = 10,
        filter_expression: str | FilterExpression | None = None,
        distance_threshold: float | None = None,
        ef: int | None = None,
        filter_ef: int | None = None,
        return_attributes: bool = True,
        exact: bool = False,
        no_thread: bool = False,
    ):
        given = [v is not None for v in (vector, element, text)]
        if sum(given) != 1:
            raise ValueError("Pass exactly one of vector, element or text")
        if isinstance(num_results, bool) or not isinstance(num_results, int):
            raise TypeError("num_results must be an integer")
        if num_results <= 0:
            raise ValueError("num_results must be positive")
        if distance_threshold is not None:
            if isinstance(distance_threshold, bool) or not isinstance(
                distance_threshold, (int, float)
            ):
                raise TypeError("distance_threshold must be a number")
            if not 0 <= distance_threshold <= 2:
                raise ValueError("distance_threshold must be between 0 and 2")
        for name, value, minimum in (("ef", ef, 1), ("filter_ef", filter_ef, 1)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if element is not None and not isinstance(element, str):
            raise TypeError("element must be a string")
        if text is not None and not isinstance(text, str):
            raise TypeError("text must be a string")

        self.vector = vector
        self.element = element
        self.text = text
        self.num_results = num_results
        self.filter_expression = filter_expression
        # Translate now, so an unsupported filter fails where it is written.
        self._filter = to_vector_set_filter(filter_expression)
        self.distance_threshold = distance_threshold
        self.ef = ef
        self.filter_ef = filter_ef
        self.return_attributes = return_attributes
        self.exact = exact
        self.no_thread = no_thread

    @property
    def filter(self) -> str | None:
        """The translated vector set filter expression, or None."""
        return self._filter

    def options(self) -> list[Any]:
        """The ``VSIM`` arguments that follow the query vector or element."""
        args: list[Any] = ["WITHSCORES"]
        if self.return_attributes:
            args.append("WITHATTRIBS")
        args += ["COUNT", self.num_results]
        if self.distance_threshold is not None:
            args += ["EPSILON", self.distance_threshold / 2]
        if self.ef is not None:
            args += ["EF", self.ef]
        if self._filter is not None:
            args += ["FILTER", self._filter]
        if self.filter_ef is not None:
            args += ["FILTER-EF", self.filter_ef]
        if self.exact:
            args.append("TRUTH")
        if self.no_thread:
            args.append("NOTHREAD")
        return args

    def __repr__(self) -> str:
        target = (
            f"element={self.element!r}"
            if self.element is not None
            else f"text={self.text!r}" if self.text is not None else "vector=..."
        )
        return (
            f"VectorSetQuery({target}, num_results={self.num_results}, "
            f"filter={self._filter!r})"
        )
