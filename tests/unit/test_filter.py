import calendar
import math
import operator
import time as time_module
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from redisvl.query.filter import (
    FilterExpression,
    FilterOperator,
    Geo,
    GeoRadius,
    GeoSpec,
    Num,
    Tag,
    Text,
    Timestamp,
    intersect_with_filter,
    is_match_all_filter,
    render_filter,
)


# Test cases for various scenarios of tag usage, combinations, and their string representations.
@pytest.mark.parametrize(
    "operation,tags,expected",
    [
        # Testing single tags
        ("==", "simpletag", "@tag_field:{simpletag}"),
        (
            "==",
            "tag with space",
            "@tag_field:{tag\\ with\\ space}",
        ),  # Escaping spaces within quotes
        (
            "==",
            "special$char",
            "@tag_field:{special\\$char}",
        ),  # Escaping a special character
        ("!=", "negated", "(-@tag_field:{negated})"),
        # Testing multiple tags
        ("==", ["tag1", "tag2"], "@tag_field:{tag1|tag2}"),
        (
            "==",
            ["alpha", "beta with space", "gamma$special"],
            "@tag_field:{alpha|beta\\ with\\ space|gamma\\$special}",
        ),  # Multiple tags with spaces and special chars
        ("!=", ["tagA", "tagB"], "(-@tag_field:{tagA|tagB})"),
        # Complex tag scenarios with special characters
        ("==", "weird:tag", "@tag_field:{weird\\:tag}"),  # Tags with colon
        ("==", "tag&another", "@tag_field:{tag\\&another}"),  # Tags with ampersand
        # Escaping various special characters within tags
        ("==", "tag/with/slashes", "@tag_field:{tag\\/with\\/slashes}"),
        (
            "==",
            ["hyphen-tag", "under_score", "dot.tag"],
            "@tag_field:{hyphen\\-tag|under_score|dot\\.tag}",
        ),
        # ...additional unique cases as desired...
    ],
)
def test_tag_filter_varied(operation, tags, expected):
    if operation == "==":
        tf = Tag("tag_field") == tags
    elif operation == "!=":
        tf = Tag("tag_field") != tags
    else:
        raise ValueError(f"Unsupported operation: {operation}")

    # Verify the string representation matches the expected Redis Search query part
    assert str(tf) == expected


NO_MATCH = "(@tag_field:{redisvl_no_match} -@tag_field:{redisvl_no_match})"


@pytest.mark.parametrize(
    "pattern,expected",
    [
        # Basic prefix wildcard
        ("tech*", "@tag_field:{tech*}"),
        # Multiple patterns via list
        (["tech*", "soft*"], "@tag_field:{tech*|soft*}"),
        # Wildcard with special chars that still get escaped
        ("tech*-pro", "@tag_field:{tech*\\-pro}"),
        # Prefix with space (space escaped, wildcard preserved)
        ("hello w*", "@tag_field:{hello\\ w*}"),
        # Multiple wildcards in same pattern
        ("*test*", "@tag_field:{*test*}"),
        # `None` is no constraint; an empty collection selects no tag, so it
        # matches nothing; `""` is the empty tag RediSearch stores.
        ("", '@tag_field:{""}'),
        ([], NO_MATCH),
        (None, "*"),
        # Pattern with special characters
        ("cat$*", "@tag_field:{cat\\$*}"),
    ],
    ids=[
        "prefix_wildcard",
        "multiple_patterns",
        "wildcard_with_special_char",
        "prefix_with_space",
        "multiple_wildcards",
        "empty_string",
        "empty_list",
        "none",
        "special_char_with_wildcard",
    ],
)
def test_tag_wildcard_filter(pattern, expected):
    """Test Tag % operator for wildcard/prefix matching."""
    tf = Tag("tag_field") % pattern
    assert str(tf) == expected


def test_tag_wildcard_preserves_asterisk():
    """Verify that * is not escaped when using % operator."""
    # With == operator, * should be escaped
    tf_eq = Tag("tag_field") == "tech*"
    assert str(tf_eq) == "@tag_field:{tech\\*}"

    # With % operator, * should NOT be escaped
    tf_like = Tag("tag_field") % "tech*"
    assert str(tf_like) == "@tag_field:{tech*}"


def test_tag_equality_escapes_pipe_but_list_still_unions():
    """A `|` inside one tag value is literal; a list of values is still a union."""
    # Unescaped, this value would widen its clause into a union across tenants.
    assert str(Tag("tenant_id") == "acme|victim") == "@tenant_id:{acme\\|victim}"
    assert str(Tag("tenant_id") != "acme|victim") == "(-@tenant_id:{acme\\|victim})"

    # Values are escaped before being joined, so the list form is unaffected.
    assert str(Tag("tenant_id") == ["acme", "victim"]) == "@tenant_id:{acme|victim}"

    # The % operator documents `|` as a union between wildcard patterns.
    assert str(Tag("category") % "elec*|*soft") == "@category:{elec*|*soft}"


def test_tag_pattern_escapes_backtick_and_keeps_wildcards_live():
    """`%` escapes a backtick, while `*`, `?` and the `|` union stay live."""
    assert str(Tag("tag") % "a`*|b?") == "@tag:{a\\`*|b?}"


def test_text_query_pipe_is_still_a_union():
    """Escaping `|` is scoped to tags; a text query joins its own terms with it."""
    from redisvl.query import TextQuery

    query = TextQuery(text="engineer|doctor", text_field_name="job")
    assert "@job:(engineer|doctor)" in str(query)


def test_tag_wildcard_combined_with_exact_match():
    """Test combining wildcard and exact match Tag filters in the same query."""
    # Create filters with different operators
    exact_match = Tag("brand") == "nike"
    wildcard_match = Tag("category") % "tech*"

    # Verify individual filters work correctly
    assert str(exact_match) == "@brand:{nike}"
    assert str(wildcard_match) == "@category:{tech*}"

    # Combine with AND - wildcard should be preserved, exact match should not have *
    combined_and = exact_match & wildcard_match
    assert str(combined_and) == "(@brand:{nike} @category:{tech*})"

    # Combine with OR
    combined_or = exact_match | wildcard_match
    assert str(combined_or) == "(@brand:{nike} | @category:{tech*})"

    # More complex: mix of exact, wildcard, and exact with * in value
    exact_with_asterisk = Tag("status") == "active*"  # * should be escaped
    complex_filter = exact_match & wildcard_match & exact_with_asterisk
    assert "@brand:{nike}" in str(complex_filter)
    assert "@category:{tech*}" in str(complex_filter)  # wildcard preserved
    assert "@status:{active\\*}" in str(complex_filter)  # asterisk escaped


@pytest.mark.parametrize("compare", [operator.eq, operator.ne])
@pytest.mark.parametrize("field_type", [Tag, Text, Geo])
def test_comparing_a_field_to_a_field_raises(field_type, compare):
    # `==` and `!=` build filters, so a field compared to a field is a mistaken
    # equality check and must fail rather than return a filter.
    with pytest.raises(ValueError, match="Use .equals"):
        compare(field_type("a"), field_type("b"))


@pytest.mark.parametrize(
    "operation, value, expected",
    [
        ("__eq__", None, "*"),
        ("__eq__", [], NO_MATCH),
        ("__eq__", "", '@tag_field:{""}'),
        ("__eq__", [""], '@tag_field:{""}'),
        ("__eq__", ["", "tag"], '@tag_field:{""|tag}'),
        ("__eq__", [None], NO_MATCH),
        ("__eq__", [0], "@tag_field:{0}"),
        ("__mod__", [], NO_MATCH),
        ("__eq__", [None, "tag"], "@tag_field:{tag}"),
        # Not in the empty set is every document, so `!=` an empty collection
        # constrains nothing, while `!= ""` excludes the empty tag.
        ("__ne__", None, "*"),
        ("__ne__", [], "*"),
        ("__ne__", [None], "*"),
        ("__ne__", "", '(-@tag_field:{""})'),
        ("__ne__", [None, "tag"], "(-@tag_field:{tag})"),
    ],
    ids=[
        "none",
        "empty_list",
        "empty_string",
        "list_with_empty_string",
        "empty_string_and_tag",
        "list_with_none",
        "list_with_zero",
        "like_empty_list",
        "list_with_none_and_tag",
        "ne_none",
        "ne_empty_list",
        "ne_list_with_none",
        "ne_empty_string",
        "ne_list_with_none_and_tag",
    ],
)
def test_nullable(operation, value, expected):
    tag = Tag("tag_field")
    assert str(getattr(tag, operation)(value)) == expected


@pytest.mark.parametrize(
    "operation, value, expected",
    [
        ("__eq__", 5, "@numeric_field:[5 5]"),
        ("__ne__", 5, "(-@numeric_field:[5 5])"),
        ("__gt__", 5, "@numeric_field:[(5 +inf]"),
        ("__ge__", 5, "@numeric_field:[5 +inf]"),
        ("__lt__", 5, "@numeric_field:[-inf (5]"),
        ("__le__", 5, "@numeric_field:[-inf 5]"),
        ("__le__", None, "*"),
        ("__eq__", None, "*"),
        ("__ne__", None, "*"),
    ],
    ids=["eq", "ne", "gt", "ge", "lt", "le", "le_none", "eq_none", "ne_none"],
)
def test_numeric_filter(operation, value, expected):
    nf = Num("numeric_field")
    assert str(getattr(nf, operation)(value)) == expected


@pytest.mark.parametrize(
    "inclusive, expected",
    [
        ("both", "@numeric_field:[2 5]"),
        ("neither", "@numeric_field:[(2 (5]"),
        ("left", "@numeric_field:[2 (5]"),
        ("right", "@numeric_field:[(2 5]"),
    ],
)
def test_numeric_between(inclusive, expected):
    assert str(Num("numeric_field").between(2, 5, inclusive=inclusive)) == expected


class _StrOverridingInt(int):
    """A numeric type that satisfies isinstance and injects when formatted."""

    def __str__(self) -> str:
        return "5] | @secret:{leaked} @numeric_field:[-inf +inf"


class _StrOverridingFloat(float):
    """The same, on the float branch of the coercion."""

    def __str__(self) -> str:
        return "5.5] | @secret:{leaked} @numeric_field:[-inf +inf"


@pytest.mark.parametrize(
    "endpoint, expected",
    [
        (np.int64(5), "@numeric_field:[2 5]"),
        (_StrOverridingInt(5), "@numeric_field:[2 5]"),
        (_StrOverridingFloat(5.5), "@numeric_field:[2 5.5]"),
    ],
    ids=["numpy_scalar_is_real_but_not_int", "subclass_int_str", "subclass_float_str"],
)
def test_numeric_between_coerces_a_real_endpoint(endpoint, expected):
    """The first row proves `numbers.Real` is wide enough, the rest why it is not enough.

    numpy integers are not `int` subclasses, so a concrete `(int, float)` check
    would reject them. And the type check alone lets a subclass through, since
    the endpoint is formatted into the query string -- coercion is the guard, on
    both the Integral and the Real branch.
    """
    assert str(Num("numeric_field").between(2, endpoint)) == expected


def test_numeric_comparison_coerces_a_formattable_value():
    """Coercion covers every operator, not only between()."""
    assert (
        str(Num("numeric_field") <= _StrOverridingInt(5)) == "@numeric_field:[-inf 5]"
    )


@pytest.mark.parametrize(
    "call, expected_error",
    [
        (
            lambda: Num("numeric_field").between(
                4, "5] | @secret:{leaked} @r:[-inf +inf"
            ),
            TypeError,
        ),
        # `@field:[nan ...]` is a query RediSearch refuses.
        (lambda: Num("numeric_field") == float("nan"), ValueError),
        # `tuple` outlived the BETWEEN branch that unpacked it, and nothing ever
        # validated the elements.
        (lambda: Num("numeric_field") == ("5] | @secret:{leaked}", 1), TypeError),
    ],
    ids=["between_string_endpoint", "nan", "tuple"],
)
def test_numeric_refuses_an_unrenderable_value(call, expected_error):
    with pytest.raises(expected_error):
        call()


@pytest.mark.parametrize(
    "operation, value, expected",
    [
        ("__eq__", "text", '@text_field:("text")'),
        ("__ne__", "text", '(-@text_field:"text")'),
        ("__eq__", None, "*"),
        ("__ne__", None, "*"),
        ("__mod__", "text", "@text_field:(text)"),
        ("__mod__", "tex*", "@text_field:(tex*)"),
        ("__mod__", "%text%", "@text_field:(%text%)"),
        ("__mod__", None, "*"),
        # The quote and every other separator become spaces, so nothing the
        # value carried can act as query syntax.
        (
            "__eq__",
            'hello") | (@secret:{leaked} @v:"nothing',
            '@text_field:("hello       secret  leaked   v  nothing")',
        ),
        (
            "__ne__",
            'hello") | (@secret:{leaked} @v:"nothing',
            '(-@text_field:"hello       secret  leaked   v  nothing")',
        ),
        # Each character goes the way the indexer took it. A backslash is
        # dropped before a letter or the end and kept before an escapable
        # separator or another backslash; it never escapes a quote, and never
        # sits right before the closing one.
        ("__eq__", "trailing\\", '@text_field:("trailing")'),
        ("__ne__", "C:\\Users\\bob", '(-@text_field:"C Usersbob")'),
        ("__eq__", "foo\\-bar", '@text_field:("foo\\-bar")'),
        ("__eq__", "\\-", '@text_field:("\\-")'),
        ("__eq__", 'say \\"hi', '@text_field:("say  hi")'),
        ("__eq__", "back\\\\", '@text_field:("back\\\\ ")'),
        # Control characters go, escaped or not, and so does an escaped tab.
        ("__eq__", "a\nb\\\x01c\\\td\x7f", '@text_field:("abcd")'),
        # A bare separator, the tab included, becomes a space: the indexer split
        # terms there, and DIALECT 1 reads many of them as query syntax. A bare
        # `_` is escaped, as DIALECT 1 would drop it. Letters, digits and escape
        # pairs survive, so this asks for the stored terms.
        (
            "__eq__",
            "e-mail, 50% off (C++) @ user@x.com O'Brien 3.5\t$1 \\$2 a_b",
            '@text_field:("e mail  50  off  C      user x com O Brien 3 5  1 \\$2 a\\_b")',
        ),
        # `%` is the raw pattern operator by design, so its value is untouched.
        (
            "__mod__",
            'hello") | (@secret:{leaked}',
            '@text_field:(hello") | (@secret:{leaked})',
        ),
    ],
    ids=[
        "eq",
        "ne",
        "eq-none",
        "ne-none",
        "like",
        "like_wildcard",
        "like_full",
        "like_none",
        "eq_separators_spaced",
        "ne_separators_spaced",
        "eq_backslash_dropped_at_end",
        "ne_backslash_dropped_before_letter",
        "eq_backslash_kept_before_separator",
        "eq_kept_pair_alone_is_a_term",
        "eq_escaped_quote_split",
        "eq_trailing_backslash_padded",
        "eq_control_characters_dropped",
        "eq_punctuation_spaced",
        "like_raw_by_design",
    ],
)
def test_text_filter(operation, value, expected):
    txt_f = getattr(Text("text_field"), operation)(value)
    assert str(txt_f) == expected


@pytest.mark.parametrize("value", ['""', "   ", "\\", "$ -", "\t\x01"])
def test_text_phrase_value_without_a_term_is_refused(value):
    # Rendered, each would ask for no term, so `!=` would match every document.
    field = Text("text_field")
    with pytest.raises(ValueError, match="no searchable term"):
        field != value

    # Refused before it is stored, so the field still renders.
    assert str(field) == "*"


@pytest.mark.parametrize("operation", ["__eq__", "__ne__"])
@pytest.mark.parametrize("value", ["hello\x00world", "hello\\\x00world"])
def test_text_phrase_value_with_a_nul_is_refused(operation, value):
    # The indexer stops reading a document's text at a NUL, so dropping it
    # would match an unrelated `helloworld` with `==`, and keep the document
    # holding this value with `!=`.
    with pytest.raises(ValueError, match="NUL"):
        getattr(Text("text_field"), operation)(value)


def test_text_subclass_inherits_containment_for_a_new_quoted_operator():
    """Listing only the raw operator means a new one is contained by default.

    A subclass adding a quoted template is the case a set of *quoted* operators
    would miss, because it would be computed from the base class's own map.
    """

    class Phrase(Text):
        OPERATOR_MAP = {
            **Text.OPERATOR_MAP,
            FilterOperator.IN: '@%s:("%s")=>{$slop: 2}',
        }
        OPERATORS = {**Text.OPERATORS, FilterOperator.IN: "within"}

        def within(self, other):
            self._set_value(other, self.SUPPORTED_VAL_TYPES, FilterOperator.IN)
            return FilterExpression(str(self))

    rendered = str(Phrase("t").within('a") | (@secret:{leaked}'))

    assert rendered == '@t:("a       secret  leaked ")=>{$slop: 2}'


@pytest.mark.parametrize(
    "operation, expected",
    [
        ("__eq__", "@geo_field:[1.0 2.0 0.5 km]"),
        ("__ne__", "(-@geo_field:[1.0 2.0 0.5 km])"),
    ],
    ids=["eq", "ne"],
)
def test_geo_filter(operation, expected):
    """A fractional radius, so both templates pin the radius specifier.

    An integer conversion would truncate it, and only `__eq__` is asserted
    anywhere else, so a whole radius here would let the `__ne__` template
    regress unnoticed.
    """
    geo_radius = GeoRadius(1.0, 2.0, 0.5, "km")
    geo_f = Geo("geo_field")
    assert str(getattr(geo_f, operation)(geo_radius)) == expected


def _geo_radius(**overrides) -> GeoRadius:
    """A valid GeoRadius with arguments replaced, so a row names only what it changes."""
    return GeoRadius(**{"longitude": 1.0, "latitude": 2.0, "radius": 3, **overrides})


@pytest.mark.parametrize(
    "overrides, expected",
    [
        # The unit that renders is GEO_UNITS' own spelling, not the caller's.
        ({"unit": "KM"}, "@geo_field:[1.0 2.0 3 km]"),
        # numpy integers are not `int` subclasses, so a concrete (int, float)
        # check would reject them: `numbers.Real` is what keeps them working.
        (
            {
                "longitude": np.float64(1.0),
                "latitude": np.int64(2),
                "radius": np.int64(3),
            },
            "@geo_field:[1.0 2 3 km]",
        ),
        # And why `numbers.Real` alone is not enough: every argument is
        # formatted into the query string, so the type check admits a subclass
        # that injects when rendered. Coercion is the guard on all three, the
        # radius included, since the template converts it with `%s`.
        (
            {"longitude": _StrOverridingFloat(1.0), "radius": _StrOverridingInt(3)},
            "@geo_field:[1.0 2.0 3 km]",
        ),
        # An integral float renders as an int. `repr` switches to exponent form
        # at 1e16, and `1e+16` is a syntax error at DIALECT 1, the server
        # default.
        ({"radius": 1e16}, "@geo_field:[1.0 2.0 10000000000000000 km]"),
        # The antimeridian and the poles are real places: the ranges include
        # their endpoints.
        ({"longitude": -180, "latitude": 90}, "@geo_field:[-180 90 3 km]"),
        ({"longitude": 180, "latitude": -90}, "@geo_field:[180 -90 3 km]"),
    ],
    ids=[
        "uppercase_unit",
        "numpy_scalars_are_real_but_not_int",
        "str_overriding_subclasses",
        "integral_float_radius",
        "range_minimums",
        "range_maximums",
    ],
)
def test_geo_radius_renders_a_coerced_spec(overrides, expected):
    """Asserted through `Geo`, because the rendering template is Geo's."""
    assert str(Geo("geo_field") == _geo_radius(**overrides)) == expected


@pytest.mark.parametrize(
    "overrides, expected_error",
    [
        # The bug. A `str` coordinate interpolated raw, so a value carrying `]`
        # closed the geo clause and had its remainder parsed as syntax -- and an
        # injected `|` lifts to the root of the parse tree, so a tenant filter
        # sharing the query stops constraining it.
        ({"longitude": "-122.4194 37.7749 10 km] | @secret:{leaked}"}, TypeError),
        ({"latitude": "37.7749] | @secret:{leaked}"}, TypeError),
        # The radius renders through `%s`, so the coercion is the only thing
        # standing between a `str` and the query string. Nothing in the
        # template refuses one.
        ({"radius": "1 km] | @secret:{leaked}"}, TypeError),
        ({"longitude": None}, TypeError),
        # Registered as a `numbers.Number` but not a `numbers.Real`, which is
        # what makes it the boundary case for the type the coercion accepts.
        ({"longitude": Decimal("1.5")}, TypeError),
        ({"longitude": 180.1}, ValueError),
        ({"longitude": -180.1}, ValueError),
        ({"latitude": 90.1}, ValueError),
        ({"latitude": -90.1}, ValueError),
        ({"longitude": float("nan")}, ValueError),
        ({"radius": float("nan")}, ValueError),
        # `Num` renders `-inf` and `+inf` by design -- they are literals in its
        # own templates -- so this is the one rejection geo does not inherit.
        ({"longitude": float("inf")}, ValueError),
        # An int too large to convert to a float. The range is compared first
        # because `isfinite` raises `OverflowError` on this value.
        ({"longitude": 10**400}, ValueError),
        # A `Real` that is finite but unrepresentable, so `float()` itself
        # raises. The int path above never reaches the conversion.
        ({"longitude": Fraction(10**400, 1)}, ValueError),
        # Measured on 8.4.5: the server answers `Invalid GeoFilter radius` to a
        # zero or negative radius, so both fail at the caller's line instead.
        ({"radius": 0}, ValueError),
        ({"radius": -5}, ValueError),
        # An infinite radius the server would accept, but it is rejected for the
        # same reason a coordinate is: the argument has to render as a number.
        ({"radius": float("inf")}, ValueError),
        ({"unit": "parsec"}, ValueError),
        # Nothing to lowercase is a bad value, not an internal error, so it
        # leaves as the documented ValueError rather than an AttributeError.
        ({"unit": None}, ValueError),
    ],
    ids=[
        "longitude_injects",
        "latitude_injects",
        "radius_injects",
        "longitude_none",
        "longitude_decimal",
        "longitude_above_range",
        "longitude_below_range",
        "latitude_above_range",
        "latitude_below_range",
        "longitude_nan",
        "radius_nan",
        "longitude_infinite",
        "longitude_unconvertible_int",
        "longitude_unconvertible_real",
        "radius_zero",
        "radius_negative",
        "radius_infinite",
        "unknown_unit",
        "unit_not_a_string",
    ],
)
def test_geo_radius_refuses_an_unrenderable_argument(overrides, expected_error):
    with pytest.raises(expected_error):
        _geo_radius(**overrides)


def test_geo_radius_subclass_with_an_infinite_range_still_refuses_infinity():
    """`isfinite` is checked separately from the range, not implied by it.

    Unreachable through GeoSpec's own finite ranges -- `inf` already fails
    `-180 <= v <= 180` -- so a subclass that widens a bound is the only way to
    exercise the check, and the reason it is not left to the comparison.
    """

    class UnboundedGeoRadius(GeoRadius):
        LONGITUDE_RANGE = (-math.inf, math.inf)

    with pytest.raises(ValueError, match="must be a finite number"):
        UnboundedGeoRadius(float("inf"), 2.0, 3, "km")


def test_geo_radius_accepts_an_int_too_large_to_convert_to_a_float():
    """The radius guard compares rather than calling `math.isfinite`.

    `math.isfinite(10**400)` raises `OverflowError`, and there is no upper
    bound to reject the value first, as there is for a coordinate. A huge int
    is finite, so the documented contract admits it.
    """
    rendered = str(Geo("geo_field") == _geo_radius(radius=10**400))

    assert rendered == f"@geo_field:[1.0 2.0 {10**400} km]"


def test_geo_radius_reports_the_unit_error_before_a_bad_coordinate():
    """Unit is validated first, so a caller sees the error they saw before."""
    with pytest.raises(ValueError, match="Unit must be one of"):
        _geo_radius(longitude=9999, unit="parsec")


def test_geo_radius_renders_its_own_spelling_of_a_unit():
    """`GEO_UNITS`' literal renders, not the value that matched it.

    `str.lower` returns a builtin `str`, so a `str` subclass overriding
    `__str__` never reaches the query string. An object that only *compares*
    equal to a known unit does, since the membership test is that comparison --
    and returning the matched element closes it without an isinstance check
    that would reject a legitimate `str` subclass.
    """

    class Kilometres:
        def lower(self):
            return self

        def __eq__(self, other):
            return other == "km"

        def __hash__(self):
            return hash("km")

        def __str__(self):
            return "km] | @secret:{leaked}"

    rendered = str(Geo("geo_field") == _geo_radius(unit=Kilometres()))

    assert rendered == "@geo_field:[1.0 2.0 3 km]"


def test_geo_units_cannot_be_mutated():
    """The allowlist is public and shared, so it must not be a mutable default."""
    with pytest.raises(AttributeError):
        GeoSpec.GEO_UNITS.append("parsec")  # type: ignore[attr-defined]


def test_filters_combination():
    tf1 = Tag("tag_field") == ["tag1", "tag2"]
    tf2 = Tag("tag_field") == "tag3"
    combined = tf1 & tf2
    assert str(combined) == "(@tag_field:{tag1|tag2} @tag_field:{tag3})"

    combined = tf1 | tf2
    assert str(combined) == "(@tag_field:{tag1|tag2} | @tag_field:{tag3})"

    # An empty collection is a clause that matches nothing, so it stays in an
    # AND, where it narrows to nothing. Eliding it from the AND, as `*` is,
    # would widen the query. A union with nothing is the other operand, so it
    # is dropped from an OR, which also keeps `x | []` valid at DIALECT 1.
    tf1 = Tag("tag_field") == []
    assert str(tf1) == NO_MATCH
    assert str(tf1 & tf2) == f"({NO_MATCH} @tag_field:{{tag3}})"
    assert str(tf2 & tf1) == f"(@tag_field:{{tag3}} {NO_MATCH})"
    assert str(tf1 | tf2) == str(tf2)
    assert str(tf2 | tf1) == str(tf2)
    assert str(tf1 | tf1) == NO_MATCH
    # Only the bare clause is dropped; an AND that holds it is kept.
    assert NO_MATCH in str((tf2 & tf1) | (Tag("other") == "x"))
    # An AND of two empty lists is itself the clause, so an OR drops it too.
    assert str(tf1 & (Tag("tag_field") == [])) == NO_MATCH
    assert str(tf2 | (tf1 & (Tag("tag_field") == []))) == str(tf2)
    # A contradiction needs the same field on both sides; otherwise it can
    # match documents and must stay in the OR.
    lookalike = FilterExpression("(@a:{redisvl_no_match} -@b:{redisvl_no_match})")
    assert str(lookalike | tf2) == f"({lookalike} | {tf2})"

    # Nesting does not lose it.
    other = Tag("other") == "x"
    assert NO_MATCH in str((tf2 & other) & tf1)
    assert NO_MATCH in str((tf2 | other) & tf1)

    # `None` is no constraint and is elided from either operator, so beside a
    # match-nothing filter it leaves that filter, in either order.
    assert str(tf1 & (Tag("tag_field") == None)) == NO_MATCH
    assert str((Tag("tag_field") == None) & tf1) == NO_MATCH
    assert str(tf1 | (Tag("tag_field") == None)) == NO_MATCH
    assert str((Tag("tag_field") == None) | tf1) == NO_MATCH

    # `!=` an empty collection excludes nothing, so it is elided like `None`.
    assert str((Tag("tag_field") != []) & tf2) == str(tf2)

    # `""` is a tag of its own and is kept inside an AND.
    assert str((Tag("tag_field") == "") & tf2) == '(@tag_field:{""} @tag_field:{tag3})'

    # test combining filters with None values
    tf1 = Tag("tag_field") == None
    tf2 = Tag("tag_field") == None
    assert str(tf1 & tf2) == "*"

    tf1 = Tag("tag_field") == None
    tf2 = Tag("tag_field") == "tag"
    assert str(tf1 & tf2) == str(tf2)

    tf1 = Tag("tag_field") == None
    tf2 = Tag("tag_field") == ["tag1", "tag2"]
    assert str(tf1 & tf2) == str(tf2)

    tf1 = Tag("tag_field") == None
    tf2 = Tag("tag_field") != None
    assert str(tf1 & tf2) == "*"

    tf1 = Tag("tag_field") == None
    tf2 = Tag("tag_field") == "tag"
    tf3 = Tag("tag_field") == ["tag1", "tag2"]
    assert str(tf1 & tf2 & tf3) == str(tf2 & tf3)

    # test none filters for Tag Num Text and Geo
    tf1 = Tag("tag_field") == None
    tf2 = Num("num_field") == None
    tf3 = Text("text_field") == None
    tf4 = Geo("geo_field") == None
    assert str(tf1 & tf2 & tf3 & tf4) == "*"

    tf1 = Tag("tag_field") != None
    tf2 = Num("num_field") != None
    tf3 = Text("text_field") != None
    tf4 = Geo("geo_field") != None
    assert str(tf1 & tf2 & tf3 & tf4) == "*"

    # test combinations of real and None filters across tag
    # text and geo filters
    tf1 = Tag("tag_field") == "tag"
    tf2 = Num("num_field") == None
    tf3 = Text("text_field") == None
    tf4 = Geo("geo_field") == GeoRadius(1.0, 2.0, 3, "km")
    assert str(tf1 & tf2 & tf3 & tf4) == str(tf1 & tf4)


def test_num_filter_zero():
    num_filter = Num("chunk_number") == 0
    assert (
        str(num_filter) == "@chunk_number:[0 0]"
    ), "Num filter should handle zero correctly"


def test_timestamp_datetime():
    """Test Timestamp filter with datetime objects."""
    # Test with timezone-aware datetime
    dt = datetime(2023, 3, 17, 14, 30, 0, tzinfo=timezone.utc)
    ts = Timestamp("created_at") == dt
    # Expected timestamp would be the Unix timestamp for the datetime
    expected_ts = dt.timestamp()
    assert str(ts) == f"@created_at:[{expected_ts} {expected_ts}]"

    # Test with timezone-naive datetime (should convert to UTC)
    dt = datetime(2023, 3, 17, 14, 30, 0)
    ts = Timestamp("created_at") == dt
    expected_ts = dt.replace(tzinfo=timezone.utc).timestamp()
    assert str(ts) == f"@created_at:[{expected_ts} {expected_ts}]"


def test_timestamp_date():
    """Test Timestamp filter with date objects (should match full day in UTC)."""
    d = date(2023, 3, 17)
    ts = Timestamp("created_at") == d

    expected_ts_start = datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp()
    expected_ts_end = datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp()

    assert str(ts) == f"@created_at:[{expected_ts_start} {expected_ts_end}]"

    # Independent ground truth: 2023-03-17T00:00:00Z / T23:59:59.999999Z.
    # Hard-coded so this test cannot drift along with the implementation.
    assert str(ts) == "@created_at:[1679011200.0 1679097599.999999]"


def test_timestamp_not_equal_date():
    """Test Timestamp != with date objects (should exclude the full day in UTC)."""
    d = date(2023, 3, 17)
    ts = Timestamp("created_at") != d

    expected_ts_start = datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp()
    expected_ts_end = datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp()

    assert str(ts) == f"(-@created_at:[{expected_ts_start} {expected_ts_end}])"

    # != must be the exact negation of == for the same date
    eq = Timestamp("created_at") == d
    assert str(ts) == f"(-{eq!s})"

    # A date-only ISO string takes the same path as a date object
    assert str(Timestamp("created_at") != "2023-03-17") == str(ts)


@pytest.mark.skipif(not hasattr(time_module, "tzset"), reason="tzset() is POSIX-only")
@pytest.mark.parametrize(
    "d",
    [
        date(2023, 3, 17),  # ordinary date
        date(2023, 3, 12),  # US DST spring-forward
        date(2023, 11, 5),  # US DST fall-back
        date(1970, 1, 1),  # Unix epoch
        date(2038, 1, 20),  # past the signed 32-bit rollover
    ],
)
def test_timestamp_date_bounds_are_utc_regardless_of_local_timezone(d, monkeypatch):
    """Date filters resolve to the UTC day, not the host's local day.

    CI runs in UTC, where the correct and the local-time conversions agree, so
    this is the only test that would catch a regression to local-day bounds.
    """
    # calendar.timegm is a timezone-independent oracle that shares no code with
    # the conversion path under test.
    start = float(calendar.timegm(datetime.combine(d, time.min).timetuple()))
    end = float(calendar.timegm(datetime.combine(d, time.max).timetuple())) + 0.999999
    expected_eq = f"@created_at:[{start} {end}]"

    try:
        # Includes zones with non-hour offsets (+05:45, +12:45/+13:45), which an
        # hour-granularity mistake would pass.
        for tz in (
            "UTC",
            "America/New_York",
            "Asia/Tokyo",
            "Asia/Kathmandu",
            "Pacific/Chatham",
        ):
            monkeypatch.setenv("TZ", tz)
            time_module.tzset()

            assert str(Timestamp("created_at") == d) == expected_eq
            assert str(Timestamp("created_at") != d) == f"(-{expected_eq})"
            # Date-only ISO strings take the same branch
            assert str(Timestamp("created_at") == d.isoformat()) == expected_eq
    finally:
        # Restore TZ and re-read it, so later tests see the original zone
        monkeypatch.undo()
        time_module.tzset()


def test_timestamp_iso_string():
    """Test Timestamp filter with ISO format strings."""
    # Date-only ISO string
    ts = Timestamp("created_at") == "2023-03-17"
    d = date(2023, 3, 17)
    expected_ts_start = datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp()
    expected_ts_end = datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp()
    assert str(ts) == f"@created_at:[{expected_ts_start} {expected_ts_end}]"

    # Full ISO datetime string
    dt_str = "2023-03-17T14:30:00+00:00"
    ts = Timestamp("created_at") == dt_str
    dt = datetime.fromisoformat(dt_str)
    expected_ts = dt.timestamp()
    assert str(ts) == f"@created_at:[{expected_ts} {expected_ts}]"


def test_timestamp_unix():
    """Test Timestamp filter with Unix timestamps."""
    # Integer timestamp
    ts = Timestamp("created_at") == 1679062200  # 2023-03-17T14:30:00+00:00
    assert str(ts) == "@created_at:[1679062200.0 1679062200.0]"

    # Float timestamp
    ts = Timestamp("created_at") == 1679062200.5
    assert str(ts) == "@created_at:[1679062200.5 1679062200.5]"


def test_timestamp_operators():
    """Test all comparison operators for Timestamp filter."""
    dt = datetime(2023, 3, 17, 14, 30, 0, tzinfo=timezone.utc)
    ts_value = dt.timestamp()

    # Equal
    ts = Timestamp("created_at") == dt
    assert str(ts) == f"@created_at:[{ts_value} {ts_value}]"

    # Not equal
    ts = Timestamp("created_at") != dt
    assert str(ts) == f"(-@created_at:[{ts_value} {ts_value}])"

    # Greater than
    ts = Timestamp("created_at") > dt
    assert str(ts) == f"@created_at:[({ts_value} +inf]"

    # Less than
    ts = Timestamp("created_at") < dt
    assert str(ts) == f"@created_at:[-inf ({ts_value}]"

    # Greater than or equal
    ts = Timestamp("created_at") >= dt
    assert str(ts) == f"@created_at:[{ts_value} +inf]"

    # Less than or equal
    ts = Timestamp("created_at") <= dt
    assert str(ts) == f"@created_at:[-inf {ts_value}]"

    td = timedelta(days=5)
    dt2 = dt + td
    ts_value2 = dt2.timestamp()

    ts = Timestamp("created_at").between(dt, dt2)
    assert str(ts) == f"@created_at:[{ts_value} {ts_value2}]"

    ts = Timestamp("created_at").between(dt, dt2, inclusive="neither")
    assert str(ts) == f"@created_at:[({ts_value} ({ts_value2}]"

    ts = Timestamp("created_at").between(dt, dt2, inclusive="left")
    assert str(ts) == f"@created_at:[{ts_value} ({ts_value2}]"

    ts = Timestamp("created_at").between(dt, dt2, inclusive="right")
    assert str(ts) == f"@created_at:[({ts_value} {ts_value2}]"


# The four comparison operators, keyed by the symbol used in failure messages.
TIMESTAMP_COMPARISONS = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


def test_timestamp_comparison_operators_with_date():
    """A bare date bounds the whole UTC day, so > and <= sit at its end.

    Hard-coded against 2023-03-17T00:00:00Z / T23:59:59.999999Z so the test
    cannot drift along with the implementation.
    """
    expected = {
        ">": "@created_at:[(1679097599.999999 +inf]",
        "<": "@created_at:[-inf (1679011200.0]",
        ">=": "@created_at:[1679011200.0 +inf]",
        "<=": "@created_at:[-inf 1679097599.999999]",
    }

    for symbol, op in TIMESTAMP_COMPARISONS.items():
        # Bare dates and date-only ISO strings take the same branch
        for value in (date(2023, 3, 17), "2023-03-17"):
            assert (
                str(op(Timestamp("created_at"), value)) == expected[symbol]
            ), f"{symbol} {value!r}"


def test_timestamp_between_date_only_string_matches_date_object():
    """A date-only string endpoint spans the same whole day a date object does.

    `end` is the interesting one: it goes through `end_date=True`, which only
    reaches the end of the day if the string was coerced to a date first.
    """
    by_date = str(Timestamp("created_at").between(date(2023, 3, 1), date(2023, 3, 17)))
    by_string = str(Timestamp("created_at").between("2023-03-01", "2023-03-17"))

    assert by_string == by_date
    assert by_date == "@created_at:[1677628800.0 1679097599.999999]"


@pytest.mark.parametrize("symbol", list(TIMESTAMP_COMPARISONS))
@pytest.mark.parametrize("value", ["2023-02-30", "2023-13-45", "0000-00-00"])
def test_timestamp_date_shaped_but_invalid_string(symbol, value):
    """Every operator rejects a date-shaped non-date the same way.

    `_is_date_only` matches on the digit pattern alone, so these reach the
    coercion and have to fall through to one shared error message.
    """
    with pytest.raises(ValueError, match=f"must be in ISO format: {value}"):
        TIMESTAMP_COMPARISONS[symbol](Timestamp("created_at"), value)


@pytest.mark.skipif(not hasattr(time_module, "tzset"), reason="tzset() is POSIX-only")
@pytest.mark.parametrize(
    "d",
    [
        date(2023, 3, 17),  # ordinary date
        date(2023, 3, 12),  # US DST spring-forward
        date(2023, 11, 5),  # US DST fall-back
        date(1970, 1, 1),  # Unix epoch
        date(2038, 1, 20),  # past the signed 32-bit rollover
    ],
)
def test_timestamp_comparison_date_bounds_are_utc_days(d, monkeypatch):
    """Comparison operators bound the UTC day, whatever the host's local zone.

    CI runs in UTC, where the correct and the local-time conversions agree, so
    this is the only test that would catch a regression to local-day bounds.
    """
    # calendar.timegm is a timezone-independent oracle that shares no code with
    # the conversion path under test. Caveat for anyone extending the list above:
    # adding the microseconds back on is float-exact only for non-negative
    # timestamps, so a pre-epoch date such as 1969-12-31 fails here spuriously
    # (oracle -1.0000000000287557e-06 vs. a correct -1e-06). Assert those against
    # datetime.combine(d, time.max, tzinfo=timezone.utc).timestamp() instead.
    start = float(calendar.timegm(datetime.combine(d, time.min).timetuple()))
    end = float(calendar.timegm(datetime.combine(d, time.max).timetuple())) + 0.999999

    # > and <= exclude/include the whole day, so they anchor to its end; >= and <
    # anchor to its start.
    expected = {
        ">": f"@created_at:[({end} +inf]",
        "<": f"@created_at:[-inf ({start}]",
        ">=": f"@created_at:[{start} +inf]",
        "<=": f"@created_at:[-inf {end}]",
    }

    try:
        # Includes zones with non-hour offsets (+05:45, +12:45/+13:45), which an
        # hour-granularity mistake would pass.
        for tz in (
            "UTC",
            "America/New_York",
            "Asia/Tokyo",
            "Asia/Kathmandu",
            "Pacific/Chatham",
        ):
            monkeypatch.setenv("TZ", tz)
            time_module.tzset()

            for symbol, op in TIMESTAMP_COMPARISONS.items():
                for value in (d, d.isoformat()):
                    assert (
                        str(op(Timestamp("created_at"), value)) == expected[symbol]
                    ), f"{symbol} {value!r} in TZ={tz}"
    finally:
        # Restore TZ and re-read it, so later tests see the original zone
        monkeypatch.undo()
        time_module.tzset()


def test_timestamp_between():
    """Test the between method for date ranges."""
    start = datetime(2023, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2023, 3, 31, 23, 59, 59, tzinfo=timezone.utc)

    ts = Timestamp("created_at").between(start, end)

    start_ts = start.timestamp()
    end_ts = end.timestamp()

    assert str(ts) == f"@created_at:[{start_ts} {end_ts}]"

    # Test with dates (should expand to full days)
    start_date = date(2023, 3, 1)
    end_date = date(2023, 3, 31)

    ts = Timestamp("created_at").between(start_date, end_date)

    # Start should be beginning of day
    expected_start = datetime.combine(start_date, datetime.min.time())
    expected_start = expected_start.replace(tzinfo=timezone.utc)

    # End should be end of day
    expected_end = datetime.combine(end_date, datetime.max.time())
    expected_end = expected_end.replace(tzinfo=timezone.utc)

    expected_start_ts = expected_start.timestamp()
    expected_end_ts = expected_end.timestamp()

    assert str(ts) == f"@created_at:[{expected_start_ts} {expected_end_ts}]"


def test_timestamp_none():
    """Test handling of None values."""
    ts = Timestamp("created_at") == None
    assert str(ts) == "*"

    ts = Timestamp("created_at") != None
    assert str(ts) == "*"

    ts = Timestamp("created_at") > None
    assert str(ts) == "*"


def test_timestamp_invalid_input():
    """Test error handling for invalid inputs."""
    # Invalid ISO format
    with pytest.raises(ValueError):
        Timestamp("created_at") == "not-a-date"

    # Unsupported type
    with pytest.raises(TypeError):
        Timestamp("created_at") == object()


def test_timestamp_filter_combination():
    """Test combining timestamp filters with other filters."""
    ts = Timestamp("created_at") > datetime(2023, 3, 1)
    num = Num("age") > 30
    tag = Tag("status") == "active"

    combined = ts & num & tag

    # The exact string depends on the timestamp value, but we can check structure
    assert str(combined).startswith("((@created_at:")
    assert "@age:[(30 +inf]" in str(combined)
    assert "@status:{active}" in str(combined)


def test_is_missing_filter_methods():
    """Test the new is_missing() method for all filter types."""
    # Test all filter types
    tag_missing = Tag("brand").is_missing()
    text_missing = Text("title").is_missing()
    num_missing = Num("price").is_missing()
    geo_missing = Geo("location").is_missing()
    timestamp_missing = Timestamp("created_at").is_missing()

    # Check that they generate the correct query strings
    assert str(tag_missing) == "ismissing(@brand)"
    assert str(text_missing) == "ismissing(@title)"
    assert str(num_missing) == "ismissing(@price)"
    assert str(geo_missing) == "ismissing(@location)"
    assert str(timestamp_missing) == "ismissing(@created_at)"


def test_is_missing_filter_combinations():
    """Test combining is_missing filters with other filters."""
    # Test combining is_missing with regular filters
    missing_brand = Tag("brand").is_missing()
    has_price = Num("price") > 100
    has_tag = Tag("category") == "electronics"

    # Test AND combinations
    combined_and = missing_brand & has_price
    combined_str = str(combined_and)
    assert "ismissing(@brand)" in combined_str
    assert "@price:[(100 +inf]" in combined_str

    # Test OR combinations
    combined_or = missing_brand | has_tag
    combined_str = str(combined_or)
    assert "ismissing(@brand)" in combined_str
    assert "@category:{electronics}" in combined_str
    assert " | " in combined_str

    # Test complex combinations
    complex_filter = (missing_brand & has_price) | has_tag
    complex_str = str(complex_filter)
    assert "ismissing(@brand)" in complex_str
    assert "@price:[(100 +inf]" in complex_str
    assert "@category:{electronics}" in complex_str


# Regression coverage for issue #708. These two helpers are the single place
# that decides how a filter is joined to a query, so their edge cases are
# asserted directly rather than only through the six query classes that use them.
@pytest.mark.parametrize(
    "filter_expression,expected",
    [
        (None, None),
        ("", None),
        ("*", None),
        # Whitespace is stripped before the wildcard test: emitting "( * )" or
        # "(  )" as an intersection operand is a Redis syntax error.
        ("  ", None),
        (" * ", None),
        ("\t*\n", None),
        ("@a:{x}", "@a:{x}"),
        (" @a:{x} ", "@a:{x}"),
        ("@a:{x} | @b:{y}", "@a:{x} | @b:{y}"),
    ],
)
def test_render_filter(filter_expression, expected):
    assert render_filter(filter_expression) == expected


def test_render_filter_with_filter_expression_inputs():
    """A FilterExpression is rendered via `str()`, and the input is left alone.

    The coercion is not incidental: `FilterField.__eq__` is overloaded to build
    a filter and mutates the receiver in place, so comparing an un-narrowed
    field against "*" would both return a truthy FilterExpression -- silently
    dropping the filter -- and corrupt the caller's object.
    """
    assert render_filter(Tag("category") == "tech") == "@category:{tech}"

    # `None` renders as "*", which means "no filtering"; an empty collection
    # is a filter that matches nothing, and is kept.
    assert render_filter(Tag("category") == None) is None
    assert render_filter(Tag("category") == []) == (
        "(@category:{redisvl_no_match} -@category:{redisvl_no_match})"
    )

    field = Tag("category")
    before = str(field)
    assert render_filter(field) is None
    assert str(field) == before


@pytest.mark.parametrize(
    "filter_expression,expected",
    [
        # A filter that selects everything contributes no clause at all.
        (None, "@text:(fox)"),
        ("", "@text:(fox)"),
        ("*", "@text:(fox)"),
        (" * ", "@text:(fox)"),
        # Redis has no AND keyword, and the filter is parenthesized so that a
        # union inside it cannot bind across the intersection.
        ("@a:{x}", "@text:(fox) (@a:{x})"),
        ("@a:{x} | @b:{y}", "@text:(fox) (@a:{x} | @b:{y})"),
    ],
)
def test_intersect_with_filter(filter_expression, expected):
    assert intersect_with_filter("@text:(fox)", filter_expression) == expected


@pytest.mark.parametrize(
    "filter_expression, expected",
    [
        pytest.param(None, True, id="none"),
        pytest.param("*", True, id="wildcard-string"),
        pytest.param("  *  ", True, id="padded-wildcard"),
        pytest.param("", True, id="empty-string"),
        pytest.param(FilterExpression("*"), True, id="wildcard-expression"),
        # The reason this helper exists rather than a bare `str(expr) != "*"` at
        # each call site: an un-initialized FilterExpression raises on render.
        pytest.param(FilterExpression(), True, id="uninitialized-raises"),
        pytest.param(Tag("t") == None, True, id="none-tag-renders-wildcard"),
        pytest.param(Tag("t") == [], False, id="empty-list-is-not-match-all"),
        pytest.param(Tag("t") == "acme", False, id="tag-equality"),
        pytest.param("@t:{acme}", False, id="rendered-string"),
    ],
)
def test_is_match_all_filter(filter_expression, expected):
    assert is_match_all_filter(filter_expression) is expected


@pytest.mark.parametrize("operation", ["__eq__", "__ne__", "__mod__"])
def test_text_refuses_an_empty_string(operation):
    # `@f:("")` beside another clause is read against that clause's field and
    # rejected by the server, so an empty string would give a filter whose
    # meaning depends on operand order. `None` is how to ask for no constraint.
    with pytest.raises(ValueError, match="non-empty"):
        getattr(Text("text_field"), operation)("")


def test_text_still_refuses_a_collection():
    with pytest.raises(TypeError, match="must be of type"):
        Text("t") == []
