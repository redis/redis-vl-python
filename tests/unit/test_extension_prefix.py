import logging

import pytest

from redisvl.extensions._namespace import matches_existing_schema
from redisvl.extensions.cache.llm.schema import SemanticCacheIndexSchema
from redisvl.extensions.message_history.schema import (
    MessageHistorySchema,
    SemanticMessageHistorySchema,
)
from redisvl.extensions.router.schema import SemanticRouterIndexSchema

SCHEMAS = {
    "router": lambda name: SemanticRouterIndexSchema.from_params(name, 3, "float32"),
    "cache": lambda name: SemanticCacheIndexSchema.from_params(
        name, name, 3, "float32"
    ),
    "history": lambda name: MessageHistorySchema.from_params(name, name),
    "semantic_history": lambda name: SemanticMessageHistorySchema.from_params(
        name, name, 3, "float32"
    ),
}


@pytest.mark.parametrize("make_schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_extension_index_prefix_ends_with_the_separator(make_schema):
    # A bare "sup" prefix also covers every key of an instance named "sup_v2".
    assert make_schema("sup").index.prefix == "sup:"


@pytest.mark.parametrize("make_schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_legacy_prefix_matches_with_warning(make_schema, caplog):
    expected = make_schema("sup")
    legacy = make_schema("sup")
    legacy.index.prefix = "sup"

    with caplog.at_level(logging.WARNING):
        assert matches_existing_schema(legacy, expected)
    assert "'sup'" in caplog.text and "'sup:'" in caplog.text


@pytest.mark.parametrize("make_schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_other_prefix_or_field_difference_does_not_match(make_schema):
    expected = make_schema("sup")

    other_prefix = make_schema("sup")
    other_prefix.index.prefix = "elsewhere"
    assert not matches_existing_schema(other_prefix, expected)

    legacy_with_other_fields = make_schema("sup")
    legacy_with_other_fields.index.prefix = "sup"
    legacy_with_other_fields.add_field({"name": "extra", "type": "tag"})
    assert not matches_existing_schema(legacy_with_other_fields, expected)
