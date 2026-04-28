"""Tests for black.parsing module."""
import ast
from unittest.mock import patch

import pytest

from black.mode import Feature, TargetVersion
from black.parsing import (
    InvalidInput,
    _normalize,
    _parse_single_version,
    _stringify_ast,
    _stringify_ast_with_new_parent,
    _unwrap_tuples,
    get_grammars,
    lib2to3_parse,
    parse_ast,
    stringify_ast,
)
from blib2to3 import pygram


class TestGetGrammars:
    def test_empty_target_versions_returns_all_grammars(self) -> None:
        grammars = get_grammars(set())
        assert len(grammars) == 3
        assert pygram.python_grammar_async_keywords in grammars
        assert pygram.python_grammar in grammars
        assert pygram.python_grammar_soft_keywords in grammars

    def test_py37_returns_async_keywords_grammar(self) -> None:
        # PY37 has ASYNC_KEYWORDS but not ASYNC_IDENTIFIERS or PATTERN_MATCHING
        grammars = get_grammars({TargetVersion.PY37})
        assert grammars == [pygram.python_grammar_async_keywords]

    def test_py36_returns_python_grammar(self) -> None:
        # PY36 has ASYNC_IDENTIFIERS (not ASYNC_KEYWORDS), no PATTERN_MATCHING
        grammars = get_grammars({TargetVersion.PY36})
        assert grammars == [pygram.python_grammar]

    def test_py310_returns_soft_keywords_grammar(self) -> None:
        # PY310 has PATTERN_MATCHING and ASYNC_KEYWORDS
        grammars = get_grammars({TargetVersion.PY310})
        assert grammars == [pygram.python_grammar_soft_keywords]

    def test_py38_returns_async_keywords_grammar(self) -> None:
        # PY38 has ASYNC_KEYWORDS, no PATTERN_MATCHING
        grammars = get_grammars({TargetVersion.PY38})
        assert grammars == [pygram.python_grammar_async_keywords]

    def test_py33_returns_python_grammar(self) -> None:
        # PY33 has ASYNC_IDENTIFIERS only
        grammars = get_grammars({TargetVersion.PY33})
        assert grammars == [pygram.python_grammar]


class TestLib2to3Parse:
    def test_simple_statement(self) -> None:
        result = lib2to3_parse("x = 1\n")
        assert result is not None

    def test_adds_trailing_newline(self) -> None:
        # Code without newline should still parse
        result = lib2to3_parse("x = 1")
        assert result is not None

    def test_parse_with_target_version(self) -> None:
        result = lib2to3_parse("x = 1\n", {TargetVersion.PY38})
        assert result is not None

    def test_invalid_syntax_raises_invalid_input(self) -> None:
        with pytest.raises(InvalidInput):
            lib2to3_parse("def (\n")

    def test_parse_multiline_code(self) -> None:
        code = "def foo():\n    return 1\n"
        result = lib2to3_parse(code)
        assert result is not None

    def test_parse_with_py310_target(self) -> None:
        result = lib2to3_parse("x = 1\n", {TargetVersion.PY310})
        assert result is not None

    def test_empty_string_parses(self) -> None:
        result = lib2to3_parse("")
        assert result is not None

    def test_token_error_raises_invalid_input(self) -> None:
        # Unclosed triple-quoted string triggers TokenError (EOF in multi-line statement)
        # covering lines 92-105 in parsing.py
        with pytest.raises(InvalidInput):
            lib2to3_parse('x = """hello')

    def test_token_error_with_out_of_bounds_lineno_raises_invalid_input(self) -> None:
        # When TokenError lineno exceeds source lines, faulty_line falls back to sentinel
        # covering lines 97-98 in parsing.py
        from blib2to3.pgen2.tokenize import TokenError

        te = TokenError("Unexpected EOF", (99, 0))
        with patch("black.parsing.driver.Driver") as MockDriver:
            instance = MockDriver.return_value
            instance.parse_string.side_effect = te
            with pytest.raises(InvalidInput) as exc_info:
                lib2to3_parse("x = 1", {TargetVersion.PY38})
        assert "<line number missing in source>" in str(exc_info.value)

    def test_parse_error_with_out_of_bounds_lineno_raises_invalid_input(self) -> None:
        # When ParseError lineno exceeds source lines, faulty_line falls back to sentinel
        # covering lines 81-82 in parsing.py
        from blib2to3.pgen2.parse import ParseError

        pe = ParseError("bad input", None, None, ("", (99, 0)))
        with patch("black.parsing.driver.Driver") as MockDriver:
            instance = MockDriver.return_value
            instance.parse_string.side_effect = pe
            with pytest.raises(InvalidInput) as exc_info:
                lib2to3_parse("x = 1", {TargetVersion.PY38})
        assert "<line number missing in source>" in str(exc_info.value)


class TestParseSingleVersion:
    def test_valid_code(self) -> None:
        result = _parse_single_version("x = 1\n", (3, 8), type_comments=True)
        assert isinstance(result, ast.AST)

    def test_invalid_code_raises_syntax_error(self) -> None:
        with pytest.raises(SyntaxError):
            _parse_single_version("def (:\n", (3, 8), type_comments=True)

    def test_with_type_comments_false(self) -> None:
        result = _parse_single_version("x = 1\n", (3, 8), type_comments=False)
        assert isinstance(result, ast.AST)

    def test_suppresses_syntax_warnings(self) -> None:
        # Should not raise even if there are syntax warnings
        result = _parse_single_version("x = 1\n", (3, 10), type_comments=False)
        assert isinstance(result, ast.AST)


class TestParseAst:
    def test_valid_simple_code(self) -> None:
        result = parse_ast("x = 1\n")
        assert isinstance(result, ast.AST)

    def test_valid_function_code(self) -> None:
        code = "def foo():\n    return 42\n"
        result = parse_ast(code)
        assert isinstance(result, ast.Module)

    def test_invalid_code_raises_syntax_error(self) -> None:
        with pytest.raises(SyntaxError):
            parse_ast("def (:\n")

    def test_code_with_type_comment(self) -> None:
        code = "x = []  # type: List[int]\n"
        result = parse_ast(code)
        assert isinstance(result, ast.AST)


class TestNormalize:
    def test_simple_string(self) -> None:
        result = _normalize("\n", "hello")
        assert result == "hello"

    def test_strips_leading_trailing_spaces(self) -> None:
        result = _normalize("\n", "  hello  ")
        assert result == "hello"

    def test_multiline_strips_each_line(self) -> None:
        result = _normalize("\n", "  hello  \n  world  ")
        assert result == "hello\nworld"

    def test_removes_blank_lines_at_boundaries(self) -> None:
        result = _normalize("\n", "\nhello\n")
        assert result == "hello"

    def test_empty_string(self) -> None:
        result = _normalize("\n", "")
        assert result == ""

    def test_uses_provided_lineend(self) -> None:
        result = _normalize("\r\n", "hello\nworld")
        assert result == "hello\r\nworld"


class TestStringifyAst:
    def test_returns_iterator(self) -> None:
        node = ast.parse("x = 1")
        result = stringify_ast(node)
        lines = list(result)
        assert len(lines) > 0

    def test_yields_class_name(self) -> None:
        node = ast.parse("x = 1")
        result = list(stringify_ast(node))
        assert any("Module(" in line for line in result)


class TestStringifyAstWithNewParent:
    def test_yields_output_for_simple_node(self) -> None:
        node = ast.parse("x = 1")
        parent_stack: list[ast.AST] = []
        parent = ast.parse("y = 2")
        result = list(_stringify_ast_with_new_parent(node, parent_stack, parent))
        assert len(result) > 0

    def test_parent_stack_restored_after_call(self) -> None:
        node = ast.parse("x = 1")
        parent_stack: list[ast.AST] = []
        parent = ast.parse("y = 2")
        list(_stringify_ast_with_new_parent(node, parent_stack, parent))
        # parent_stack should be empty after the call completes
        assert len(parent_stack) == 0


class TestStringifyAstInternal:
    def test_simple_constant(self) -> None:
        node = ast.parse("42")
        result = list(_stringify_ast(node, []))
        assert any("Module(" in line for line in result)

    def test_u_string_kind_normalized(self) -> None:
        # u-prefix constants should have kind set to None
        node = ast.Constant(value="hello", kind="u")
        result = list(_stringify_ast(node, []))
        assert node.kind is None

    def test_indentation_matches_parent_stack_depth(self) -> None:
        node = ast.parse("x = 1")
        parent_stack: list[ast.AST] = [ast.parse(""), ast.parse("")]
        result = list(_stringify_ast(node, parent_stack))
        # First line should be indented 2 levels
        assert result[0].startswith("        ")  # 8 spaces = 2 * 4

    def test_type_ignore_node_breaks_early(self) -> None:
        node = ast.TypeIgnore(lineno=1, tag="")
        result = list(_stringify_ast(node, []))
        # Should yield class name open and close, but no fields
        assert any("TypeIgnore(" in line for line in result)

    def test_delete_statement_unwraps_tuples(self) -> None:
        # del a, b should process through unwrap_tuples path
        node = ast.parse("del a, b")
        result = list(_stringify_ast(node, []))
        assert len(result) > 0

    def test_delete_parenthesized_tuple_target_uses_unwrap_path(self) -> None:
        # del (a, b) produces Delete(targets=[Tuple(...)]), which triggers the
        # tuple-unwrapping branch (lines 222-223 in parsing.py)
        node = ast.parse("del (a, b)")
        result = list(_stringify_ast(node, []))
        # Both variable names should appear in the stringified output
        assert any("'a'" in line for line in result)
        assert any("'b'" in line for line in result)

    def test_missing_optional_field_skips_via_attribute_error(self) -> None:
        # Create an AST node without populating all fields; getattr will raise
        # AttributeError for the missing field, which should be caught and skipped
        # (lines 208-209 in parsing.py)
        node = ast.Name()  # 'ctx' and 'id' fields are not set
        # Should not raise; the AttributeError is caught internally
        result = list(_stringify_ast(node, []))
        assert any("Name(" in line for line in result)

    def test_docstring_normalization(self) -> None:
        # Docstrings (strings in Expr with 2+ parent levels) should be normalized
        code = 'def foo():\n    """  hello  \n  world  """\n    pass\n'
        node = ast.parse(code)
        result = list(stringify_ast(node))
        assert any("hello" in line for line in result)

    def test_type_comment_rstripped(self) -> None:
        code = "x = []  # type: List[int]   \n"
        node = parse_ast(code)
        result = list(stringify_ast(node))
        # type comments should have trailing whitespace stripped
        assert not any(line.endswith("   ") for line in result)


class TestUnwrapTuples:
    def test_flat_elements_yielded_directly(self) -> None:
        elt1 = ast.Name(id="a", ctx=ast.Del())
        elt2 = ast.Name(id="b", ctx=ast.Del())
        node = ast.Tuple(elts=[elt1, elt2], ctx=ast.Del())
        result = list(_unwrap_tuples(node))
        assert result == [elt1, elt2]

    def test_nested_tuples_unwrapped(self) -> None:
        inner_elt = ast.Name(id="a", ctx=ast.Del())
        inner_tuple = ast.Tuple(elts=[inner_elt], ctx=ast.Del())
        outer_elt = ast.Name(id="b", ctx=ast.Del())
        node = ast.Tuple(elts=[inner_tuple, outer_elt], ctx=ast.Del())
        result = list(_unwrap_tuples(node))
        assert result == [inner_elt, outer_elt]

    def test_empty_tuple(self) -> None:
        node = ast.Tuple(elts=[], ctx=ast.Del())
        result = list(_unwrap_tuples(node))
        assert result == []

    def test_deeply_nested_tuples(self) -> None:
        leaf = ast.Name(id="x", ctx=ast.Del())
        level1 = ast.Tuple(elts=[leaf], ctx=ast.Del())
        level2 = ast.Tuple(elts=[level1], ctx=ast.Del())
        result = list(_unwrap_tuples(level2))
        assert result == [leaf]
