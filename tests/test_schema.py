import pytest
from black.schema import get_schema


def test_get_schema_returns_dict():
    schema = get_schema()
    assert isinstance(schema, dict)


def test_get_schema_has_expected_keys():
    schema = get_schema()
    assert "$schema" in schema or "properties" in schema or "title" in schema


def test_get_schema_default_tool_name():
    schema = get_schema("black")
    assert schema is not None


def test_get_schema_invalid_tool_name_raises():
    with pytest.raises(AssertionError):
        get_schema("not_black")
