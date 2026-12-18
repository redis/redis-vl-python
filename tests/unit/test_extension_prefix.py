import pytest

from redisvl.extensions._namespace import matches_existing_schema
from redisvl.extensions.cache.llm.schema import SemanticCacheIndexSchema
from redisvl.extensions.message_history.schema import (
    MessageHistorySchema,
    SemanticMessageHistorySchema,
)
from redisvl.extensions.router.schema import SemanticRouterIndexSchema

# Each builds the schema of an instance named "idx" over the given prefix; the
# router has no separate prefix and uses its name.
SCHEMAS = {
    "router": lambda prefix: SemanticRouterIndexSchema.from_params(
        prefix, 3, "float32"
    ),
    "cache": lambda prefix: SemanticCacheIndexSchema.from_params(
        "idx", prefix, 3, "float32"
    ),
    "history": lambda prefix: MessageHistorySchema.from_params("idx", prefix),
    "semantic_history": lambda prefix: SemanticMessageHistorySchema.from_params(
        "idx", prefix, 3, "float32"
    ),
}


@pytest.mark.parametrize("make_schema", SCHEMAS.values(), ids=SCHEMAS.keys())
@pytest.mark.parametrize("prefix", ["sup", "sup:"])
def test_extension_index_prefix_ends_with_one_separator(make_schema, prefix):
    # A bare "sup" prefix also covers every key of an instance named "sup_v2",
    # and "sup::" would cover none of the "sup:<id>" keys storage writes.
    assert make_schema(prefix).index.prefix == "sup:"


def test_legacy_prefix_with_other_differences_does_not_match():
    expected = MessageHistorySchema.from_params("idx", "sup")

    other_prefix = MessageHistorySchema.from_params("idx", "sup")
    other_prefix.index.prefix = "elsewhere"
    assert not matches_existing_schema(other_prefix, expected)

    legacy_with_other_fields = MessageHistorySchema.from_params("idx", "sup")
    legacy_with_other_fields.index.prefix = "sup"
    legacy_with_other_fields.add_field({"name": "extra", "type": "tag"})
    assert not matches_existing_schema(legacy_with_other_fields, expected)
