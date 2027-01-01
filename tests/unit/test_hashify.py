"""Regression tests for redisvl.redis.utils.hashify."""

from redisvl.redis.utils import hashify


def test_hashify_without_extras_matches_content_only():
    assert hashify("prompt") == hashify("prompt", None)
    assert hashify("prompt", {}) == hashify("prompt")


def test_hashify_distinct_filters_do_not_collide():
    """Issue #952: join-without-delimiter must not map different filters to one key."""
    extras_a = {"org": "acme", "team": "sales"}
    extras_b = {"org": "acme teamsales"}

    assert hashify("query", extras_a) != hashify("query", extras_b)


def test_hashify_filter_key_order_independent():
    extras_a = {"org": "acme", "team": "sales"}
    extras_b = {"team": "sales", "org": "acme"}

    assert hashify("query", extras_a) == hashify("query", extras_b)
