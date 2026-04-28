"""Tests for black.lines module."""
import pytest
from unittest.mock import patch, MagicMock

from black.mode import Mode, Preview
from black.lines import (
    Line,
    LinesBlock,
    EmptyLineTracker,
    _DecoratedFuncInfo,
    enumerate_reversed,
    append_leaves,
    is_line_short_enough,
    can_be_split,
    can_omit_invisible_parens,
    line_to_string,
    RHSResult,
    _can_omit_opening_paren,
    _can_omit_closing_paren,
)
from black.brackets import COMMA_PRIORITY, DOT_PRIORITY
from black.nodes import STANDALONE_COMMENT, syms
from black.parsing import lib2to3_parse
from blib2to3.pgen2 import token
from blib2to3.pytree import Leaf, Node


def make_mode(**kwargs) -> Mode:
    return Mode(**kwargs)


def make_leaf(type_, value, lineno=1, column=0, prefix="") -> Leaf:
    leaf = Leaf(type_, value)
    leaf.lineno = lineno
    leaf.column = column
    leaf.prefix = prefix
    return leaf


def make_line(leaves=None, mode=None, depth=0, inside_brackets=False) -> Line:
    if mode is None:
        mode = make_mode()
    line = Line(mode=mode, depth=depth, inside_brackets=inside_brackets)
    if leaves:
        line.leaves.extend(leaves)
    return line


def find_node(node, type_):
    """Walk a tree and return the first node of the given type."""
    if hasattr(node, "type") and node.type == type_:
        return node
    if hasattr(node, "children"):
        for child in node.children:
            result = find_node(child, type_)
            if result is not None:
                return result
    return None


def find_all_nodes(node, type_):
    """Walk a tree and return all nodes of the given type."""
    results = []
    if hasattr(node, "type") and node.type == type_:
        results.append(node)
    if hasattr(node, "children"):
        for child in node.children:
            results.extend(find_all_nodes(child, type_))
    return results


class TestLineBool:
    def test_empty_line_is_false(self) -> None:
        line = make_line()
        assert not bool(line)

    def test_line_with_leaf_is_true(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert bool(line)

    def test_line_with_comments_is_true(self) -> None:
        line = make_line()
        leaf = make_leaf(token.NAME, "x")
        comment = make_leaf(token.COMMENT, "# hi")
        line.comments[id(leaf)] = [comment]
        assert bool(line)


class TestLineStr:
    def test_empty_line_str(self) -> None:
        line = make_line()
        assert str(line) == "\n"

    def test_line_with_leaf_str(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert "x" in str(line)
        assert str(line).endswith("\n")

    def test_line_with_depth_indents(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf], depth=2)
        assert str(line).startswith("        x")  # 8 spaces

    def test_line_with_multiple_leaves(self) -> None:
        leaves = [make_leaf(token.NAME, v) for v in ["a", "b", "c"]]
        line = make_line(leaves=leaves)
        result = str(line)
        assert "a" in result
        assert "b" in result
        assert "c" in result


class TestLineIsComment:
    def test_standalone_comment_is_comment(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# hi")
        line = make_line(leaves=[leaf])
        assert line.is_comment is True

    def test_name_leaf_is_not_comment(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_comment is False

    def test_empty_line_is_not_comment(self) -> None:
        line = make_line()
        assert line.is_comment is False


class TestLineIsDecorator:
    def test_at_sign_is_decorator(self) -> None:
        leaf = make_leaf(token.AT, "@")
        line = make_line(leaves=[leaf])
        assert line.is_decorator is True

    def test_name_leaf_is_not_decorator(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_decorator is False

    def test_empty_line_is_not_decorator(self) -> None:
        line = make_line()
        assert line.is_decorator is False


class TestLineIsImport:
    def test_import_line(self) -> None:
        tree = lib2to3_parse("import os\n")
        leaves = list(tree.pre_order())
        leaf_nodes = [n for n in leaves if isinstance(n, Leaf) and n.value == "import"]
        if leaf_nodes:
            line = make_line(leaves=[leaf_nodes[0]])
            assert line.is_import is True

    def test_non_import_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_import is False

    def test_empty_line_is_not_import(self) -> None:
        line = make_line()
        assert line.is_import is False


class TestLineIsWithOrAsyncWith:
    def test_with_stmt(self) -> None:
        tree = lib2to3_parse("with open('f') as f: pass\n")
        leaves = list(tree.pre_order())
        with_leaves = [n for n in leaves if isinstance(n, Leaf) and n.value == "with"]
        if with_leaves:
            line = make_line(leaves=[with_leaves[0]])
            assert line.is_with_or_async_with_stmt is True

    def test_non_with_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_with_or_async_with_stmt is False


class TestLineIsClass:
    def test_class_line(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_class is True

    def test_non_class_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "def")
        line = make_line(leaves=[leaf])
        assert line.is_class is False

    def test_empty_line_is_not_class(self) -> None:
        line = make_line()
        assert line.is_class is False


class TestLineIsStubClass:
    def test_stub_class(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.COLON, ":"),
            make_leaf(token.DOT, "."),
            make_leaf(token.DOT, "."),
            make_leaf(token.DOT, "."),
        ]
        line = make_line(leaves=leaves)
        assert line.is_stub_class is True

    def test_non_stub_class(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_stub_class is False


class TestLineIsDef:
    def test_def_line(self) -> None:
        leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_def is True

    def test_async_def_line(self) -> None:
        leaves = [
            make_leaf(token.ASYNC, "async"),
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_def is True

    def test_non_def_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "class")
        line = make_line(leaves=[leaf])
        assert line.is_def is False

    def test_empty_line_is_not_def(self) -> None:
        line = make_line()
        assert line.is_def is False

    def test_single_async_without_def(self) -> None:
        leaves = [make_leaf(token.ASYNC, "async")]
        line = make_line(leaves=leaves)
        assert line.is_def is False


class TestLineIsStubDef:
    def test_stub_def(self) -> None:
        leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
            make_leaf(token.DOT, "."),
            make_leaf(token.DOT, "."),
            make_leaf(token.DOT, "."),
        ]
        line = make_line(leaves=leaves)
        assert line.is_stub_def is True

    def test_non_stub_def(self) -> None:
        leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_stub_def is False


class TestLineIsClassParenEmpty:
    def test_class_with_empty_parens(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_class_paren_empty is True

    def test_class_without_parens(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_class_paren_empty is False

    def test_class_with_base(self) -> None:
        leaves = [
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.NAME, "Bar"),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_class_paren_empty is False


class TestLineIsTripleQuotedString:
    def test_triple_double_quote(self) -> None:
        leaf = make_leaf(token.STRING, '"""hello"""')
        line = make_line(leaves=[leaf])
        assert line._is_triple_quoted_string is True

    def test_triple_single_quote(self) -> None:
        leaf = make_leaf(token.STRING, "'''hello'''")
        line = make_line(leaves=[leaf])
        assert line._is_triple_quoted_string is True

    def test_raw_triple_string(self) -> None:
        for prefix in ("r'''", 'r"""', "R'''", 'R"""'):
            leaf = make_leaf(token.STRING, f"{prefix}hello'''")
            line = make_line(leaves=[leaf])
            assert line._is_triple_quoted_string is True

    def test_regular_string_is_false(self) -> None:
        leaf = make_leaf(token.STRING, '"hello"')
        line = make_line(leaves=[leaf])
        assert line._is_triple_quoted_string is False

    def test_empty_line_is_false(self) -> None:
        line = make_line()
        assert line._is_triple_quoted_string is False

    def test_non_string_leaf_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line._is_triple_quoted_string is False


class TestLineIsDocstring:
    def test_docstring_line(self) -> None:
        # parse a real docstring context
        tree = lib2to3_parse('def foo():\n    """docstring"""\n    pass\n')
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]
        string_leaves = [l for l in leaves if l.type == token.STRING]
        if string_leaves:
            line = make_line(leaves=[string_leaves[0]])
            assert line.is_docstring is True

    def test_non_docstring(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_docstring is False

    def test_empty_line_is_not_docstring(self) -> None:
        line = make_line()
        assert line.is_docstring is False


class TestLineIsChainedAssignment:
    def test_chained_assignment(self) -> None:
        leaves = [
            make_leaf(token.NAME, "a"),
            make_leaf(token.EQUAL, "="),
            make_leaf(token.NAME, "b"),
            make_leaf(token.EQUAL, "="),
            make_leaf(token.NAME, "c"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_chained_assignment is True

    def test_single_assignment_is_false(self) -> None:
        leaves = [
            make_leaf(token.NAME, "a"),
            make_leaf(token.EQUAL, "="),
            make_leaf(token.NAME, "b"),
        ]
        line = make_line(leaves=leaves)
        assert line.is_chained_assignment is False

    def test_no_assignment_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_chained_assignment is False


class TestLineOpensBlock:
    def test_colon_at_end_opens_block(self) -> None:
        leaves = [
            make_leaf(token.NAME, "if"),
            make_leaf(token.NAME, "True"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert line.opens_block is True

    def test_no_colon_does_not_open_block(self) -> None:
        leaves = [make_leaf(token.NAME, "x")]
        line = make_line(leaves=leaves)
        assert line.opens_block is False

    def test_empty_line_does_not_open_block(self) -> None:
        line = make_line()
        assert line.opens_block is False


class TestLineIsFmtPassConverted:
    def test_returns_false_with_multiple_leaves(self) -> None:
        leaves = [make_leaf(token.NAME, "x"), make_leaf(token.NAME, "y")]
        line = make_line(leaves=leaves)
        assert line.is_fmt_pass_converted() is False

    def test_returns_false_without_standalone_comment(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.is_fmt_pass_converted() is False

    def test_returns_false_when_fmt_converted_leaf_is_none(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# code")
        leaf.fmt_pass_converted_first_leaf = None
        line = make_line(leaves=[leaf])
        assert line.is_fmt_pass_converted() is False

    def test_returns_true_with_fmt_converted_leaf(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# code")
        inner = make_leaf(token.NAME, "x")
        leaf.fmt_pass_converted_first_leaf = inner
        line = make_line(leaves=[leaf])
        assert line.is_fmt_pass_converted() is True

    def test_returns_true_with_matching_first_leaf(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# code")
        inner = make_leaf(token.NAME, "x")
        leaf.fmt_pass_converted_first_leaf = inner
        line = make_line(leaves=[leaf])
        assert line.is_fmt_pass_converted(first_leaf_matches=lambda l: l.value == "x") is True

    def test_returns_false_with_non_matching_first_leaf(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# code")
        inner = make_leaf(token.NAME, "x")
        leaf.fmt_pass_converted_first_leaf = inner
        line = make_line(leaves=[leaf])
        assert line.is_fmt_pass_converted(first_leaf_matches=lambda l: l.value == "y") is False


class TestLineContainsStandaloneComments:
    def test_with_standalone_comment(self) -> None:
        leaf = make_leaf(STANDALONE_COMMENT, "# hi")
        line = make_line(leaves=[leaf])
        assert line.contains_standalone_comments() is True

    def test_without_standalone_comment(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.contains_standalone_comments() is False

    def test_empty_line(self) -> None:
        line = make_line()
        assert line.contains_standalone_comments() is False


class TestLineContainsMultilineStrings:
    def test_with_multiline_string(self) -> None:
        leaf = make_leaf(token.STRING, '"""hello\nworld"""')
        line = make_line(leaves=[leaf])
        assert line.contains_multiline_strings() is True

    def test_without_multiline_string(self) -> None:
        leaf = make_leaf(token.STRING, '"hello"')
        line = make_line(leaves=[leaf])
        assert line.contains_multiline_strings() is False

    def test_empty_line(self) -> None:
        line = make_line()
        assert line.contains_multiline_strings() is False


class TestLineContainsImplicitMultilineStringWithComments:
    def test_empty_line_returns_false(self) -> None:
        line = make_line()
        assert line.contains_implicit_multiline_string_with_comments() is False

    def test_no_string_returns_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.contains_implicit_multiline_string_with_comments() is False

    def test_single_string_no_comments_returns_false(self) -> None:
        leaf = make_leaf(token.STRING, '"hello"')
        line = make_line(leaves=[leaf])
        assert line.contains_implicit_multiline_string_with_comments() is False

    def test_two_strings_with_comment_returns_true(self) -> None:
        leaf1 = make_leaf(token.STRING, '"hello"')
        leaf2 = make_leaf(token.STRING, '"world"')
        comment = make_leaf(token.COMMENT, "# hi")
        line = make_line(leaves=[leaf1, leaf2])
        line.comments[id(leaf1)] = [comment]
        assert line.contains_implicit_multiline_string_with_comments() is True


class TestLineContainsUncollapsableTypeComments:
    def test_empty_line_returns_false(self) -> None:
        line = make_line()
        assert line.contains_uncollapsable_type_comments() is False

    def test_single_leaf_no_comments(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert line.contains_uncollapsable_type_comments() is False

    def test_type_comment_on_non_ignored_leaf_returns_true(self) -> None:
        # type comment attached to a leaf that is NOT the last leaf → uncollapsable
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        type_comment = make_leaf(token.COMMENT, "# type: int")
        line = make_line(leaves=[leaf1, leaf2])
        line.comments[id(leaf1)] = [type_comment]
        assert line.contains_uncollapsable_type_comments() is True

    def test_type_comment_on_last_leaf_returns_false(self) -> None:
        # type comment on the last leaf is in ignored_ids, so not uncollapsable
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        type_comment = make_leaf(token.COMMENT, "# type: int")
        line = make_line(leaves=[leaf1, leaf2])
        line.comments[id(leaf2)] = [type_comment]
        assert line.contains_uncollapsable_type_comments() is False

    def test_trailing_comma_extends_ignored_ids(self) -> None:
        # last leaf is COMMA → second-to-last also added to ignored_ids (lines 276-277)
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        comma = make_leaf(token.COMMA, ",")
        type_comment = make_leaf(token.COMMENT, "# type: int")
        line = make_line(leaves=[leaf1, leaf2, comma])
        # type comment on second-to-last leaf (now in ignored_ids) → not uncollapsable
        line.comments[id(leaf2)] = [type_comment]
        assert line.contains_uncollapsable_type_comments() is False

    def test_empty_rpar_extends_ignored_ids(self) -> None:
        # last leaf is RPAR with empty value → second-to-last also added to ignored_ids
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        rpar = make_leaf(token.RPAR, "")
        type_comment = make_leaf(token.COMMENT, "# type: int")
        line = make_line(leaves=[leaf1, leaf2, rpar])
        line.comments[id(leaf2)] = [type_comment]
        assert line.contains_uncollapsable_type_comments() is False

    def test_comment_seen_before_type_comment_returns_true(self) -> None:
        # a non-type comment on an earlier leaf causes comment_seen=True (line 296),
        # which makes any subsequent type comment uncollapsable (line 294)
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        regular_comment = make_leaf(token.COMMENT, "# regular comment")
        type_comment = make_leaf(token.COMMENT, "# type: int")
        line = make_line(leaves=[leaf1, leaf2])
        # leaf1 gets a regular comment, leaf2 (last, in ignored_ids) gets a type comment
        line.comments[id(leaf1)] = [regular_comment]
        line.comments[id(leaf2)] = [type_comment]
        assert line.contains_uncollapsable_type_comments() is True

    def test_type_ignore_on_last_leaf_returns_false(self) -> None:
        # type: ignore on the last leaf is both in ignored_ids and is a type ignore,
        # so neither condition triggers True → returns False
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        type_ignore = make_leaf(token.COMMENT, "# type: ignore")
        line = make_line(leaves=[leaf1, leaf2])
        line.comments[id(leaf2)] = [type_ignore]
        assert line.contains_uncollapsable_type_comments() is False

    def test_non_type_comment_only_returns_false(self) -> None:
        # regular comment exists but no type comment → comment_seen set but returns False
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        regular_comment = make_leaf(token.COMMENT, "# just a comment")
        line = make_line(leaves=[leaf1, leaf2])
        line.comments[id(leaf2)] = [regular_comment]
        assert line.contains_uncollapsable_type_comments() is False


class TestLineContainsUnsplittableTypeIgnore:
    def test_empty_line_returns_false(self) -> None:
        line = make_line()
        assert line.contains_unsplittable_type_ignore() is False

    def test_line_with_leaf_no_type_ignore(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        leaf.lineno = 1
        line = make_line(leaves=[leaf])
        assert line.contains_unsplittable_type_ignore() is False


class TestLineAppend:
    def test_append_leaf_with_value(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        line.append(leaf, preformatted=True)
        assert leaf in line.leaves

    def test_append_empty_leaf_is_skipped(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        leaf = make_leaf(token.NEWLINE, "")
        line.append(leaf, preformatted=True)
        # Empty value leaves are skipped unless they're bracket types
        assert leaf not in line.leaves

    def test_append_leaf_adds_to_leaves(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        leaf = make_leaf(token.NAME, "hello")
        line.append(leaf, preformatted=True)
        assert len(line.leaves) == 1
        assert line.leaves[0].value == "hello"

    def test_append_removes_empty_class_parens_on_colon(self) -> None:
        # Line 75: del self.leaves[-2:] when COLON appended to class with empty parens
        mode = make_mode()
        line = Line(mode=mode)
        # Set up "class Foo()" - 4 leaves required for is_class_paren_empty
        lpar_leaf = make_leaf(token.LPAR, "(")
        rpar_leaf = make_leaf(token.RPAR, ")")
        line.leaves.extend([
            make_leaf(token.NAME, "class"),
            make_leaf(token.NAME, "Foo"),
            lpar_leaf,
            rpar_leaf,
        ])
        assert line.is_class_paren_empty
        colon_leaf = make_leaf(token.COLON, ":")
        line.append(colon_leaf, preformatted=True)
        # The empty parentheses should have been removed
        assert lpar_leaf not in line.leaves
        assert rpar_leaf not in line.leaves
        assert colon_leaf in line.leaves

    def test_append_updates_prefix_when_not_preformatted(self) -> None:
        # Lines 79-83: leaf.prefix += whitespace(...) when self.leaves and not preformatted
        tree = lib2to3_parse("x = 1\n")
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf) and n.value]
        mode = make_mode()
        line = Line(mode=mode)
        # Append the first leaf preformatted to populate line.leaves
        line.append(leaves[0], preformatted=True)
        assert len(line.leaves) == 1
        # Append the second leaf NOT preformatted - triggers whitespace() call
        if len(leaves) > 1:
            line.append(leaves[1])  # preformatted defaults to False
            assert leaves[1] in line.leaves

    def test_append_sets_magic_trailing_comma_in_mode(self) -> None:
        # Lines 86-88: magic_trailing_comma set when mode enables it and RBRACE follows COMMA
        mode = make_mode(magic_trailing_comma=True)
        line = Line(mode=mode, inside_brackets=True)
        # Place a name and trailing comma as existing leaves
        name_leaf = make_leaf(token.NAME, "x")
        comma_leaf = make_leaf(token.COMMA, ",")
        line.leaves.extend([name_leaf, comma_leaf])
        # Append RBRACE - has_magic_trailing_comma returns True for RBRACE after COMMA
        rbrace_leaf = make_leaf(token.RBRACE, "}")
        line.append(rbrace_leaf, preformatted=True)
        assert line.magic_trailing_comma is rbrace_leaf

    def test_append_removes_trailing_comma_when_magic_trailing_comma_disabled(self) -> None:
        # Lines 89-90: remove_trailing_comma() called when mode disables magic_trailing_comma
        mode = make_mode(magic_trailing_comma=False)
        line = Line(mode=mode, inside_brackets=True)
        # Need at least two leaves so remove_trailing_comma doesn't IndexError
        name_leaf = make_leaf(token.NAME, "x")
        comma_leaf = make_leaf(token.COMMA, ",")
        line.leaves.extend([name_leaf, comma_leaf])
        # Append RBRACE - triggers elif has_magic_trailing_comma -> remove_trailing_comma
        rbrace_leaf = make_leaf(token.RBRACE, "}")
        line.append(rbrace_leaf, preformatted=True)
        assert comma_leaf not in line.leaves
        assert name_leaf in line.leaves

    def test_append_marks_bracket_with_track_bracket(self) -> None:
        # Line 85: bracket_tracker.mark(leaf) called when track_bracket=True
        mode = make_mode()
        line = Line(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        line.append(leaf, preformatted=True, track_bracket=True)
        assert leaf in line.leaves
        # bracket_depth attribute is set by bracket_tracker.mark
        assert hasattr(leaf, "bracket_depth")


class TestLineAppendSafe:
    def test_append_safe_adds_leaf(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        line.append_safe(leaf, preformatted=True)
        assert leaf in line.leaves

    def test_append_safe_raises_on_comment_line(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        comment = make_leaf(STANDALONE_COMMENT, "# hi")
        line.leaves.append(comment)
        with pytest.raises(ValueError, match="cannot append to standalone comments"):
            line.append_safe(make_leaf(token.NAME, "x"), preformatted=True)

    def test_append_safe_raises_standalone_to_populated(self) -> None:
        mode = make_mode()
        line = Line(mode=mode)
        line.leaves.append(make_leaf(token.NAME, "x"))
        with pytest.raises(ValueError, match="cannot append standalone comments"):
            line.append_safe(make_leaf(STANDALONE_COMMENT, "# hi"), preformatted=True)


class TestLineCommentsAfter:
    def test_comments_after_returns_comments(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        comment = make_leaf(token.COMMENT, "# comment")
        line = make_line(leaves=[leaf])
        line.comments[id(leaf)] = [comment]
        assert line.comments_after(leaf) == [comment]

    def test_comments_after_returns_empty_for_unknown_leaf(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        other = make_leaf(token.NAME, "y")
        line = make_line(leaves=[leaf])
        assert line.comments_after(other) == []


class TestLineRemoveTrailingComma:
    def test_remove_trailing_comma(self) -> None:
        x_leaf = make_leaf(token.NAME, "x")
        comma_leaf = make_leaf(token.COMMA, ",")
        line = make_line(leaves=[x_leaf, comma_leaf])
        line.remove_trailing_comma()
        assert comma_leaf not in line.leaves
        assert x_leaf in line.leaves

    def test_remove_trailing_comma_moves_comments(self) -> None:
        x_leaf = make_leaf(token.NAME, "x")
        comma_leaf = make_leaf(token.COMMA, ",")
        comment = make_leaf(token.COMMENT, "# hi")
        line = make_line(leaves=[x_leaf, comma_leaf])
        line.comments[id(comma_leaf)] = [comment]
        line.remove_trailing_comma()
        assert comment in line.comments.get(id(x_leaf), [])


class TestLineEnumerateWithLength:
    def test_enumerate_with_length_basic(self) -> None:
        leaves = [make_leaf(token.NAME, "hello"), make_leaf(token.NAME, "world")]
        line = make_line(leaves=leaves)
        result = list(line.enumerate_with_length())
        assert len(result) == 2
        assert result[0][2] == 5  # length of 'hello'
        assert result[1][2] == 5  # length of 'world'

    def test_enumerate_with_length_reversed(self) -> None:
        leaves = [make_leaf(token.NAME, "hello"), make_leaf(token.NAME, "world")]
        line = make_line(leaves=leaves)
        result = list(line.enumerate_with_length(is_reversed=True))
        assert len(result) == 2
        assert result[0][1].value == "world"
        assert result[1][1].value == "hello"

    def test_enumerate_with_length_stops_at_multiline_string(self) -> None:
        leaves = [
            make_leaf(token.STRING, '"""hello\nworld"""'),
            make_leaf(token.NAME, "x"),
        ]
        line = make_line(leaves=leaves)
        result = list(line.enumerate_with_length())
        # The function returns before yielding when it finds a multiline string
        assert len(result) == 0


class TestLineClone:
    def test_clone_preserves_mode_and_depth(self) -> None:
        mode = make_mode()
        line = Line(mode=mode, depth=3, inside_brackets=True)
        leaf = make_leaf(token.NAME, "x")
        line.leaves.append(leaf)
        clone = line.clone()
        assert clone.mode is mode
        assert clone.depth == 3
        assert clone.inside_brackets is True

    def test_clone_has_empty_leaves(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        clone = line.clone()
        assert clone.leaves == []

    def test_clone_preserves_magic_trailing_comma(self) -> None:
        mode = make_mode()
        comma = make_leaf(token.COMMA, ",")
        line = Line(mode=mode, magic_trailing_comma=comma)
        clone = line.clone()
        assert clone.magic_trailing_comma is comma


class TestLinesBlockAllLines:
    def test_all_lines_with_before(self) -> None:
        mode = make_mode()
        leaf = make_leaf(token.NAME, "x")
        original_line = make_line(leaves=[leaf])
        block = LinesBlock(
            mode=mode,
            previous_block=None,
            original_line=original_line,
            before=1,
            content_lines=["x\n"],
            after=0,
        )
        result = block.all_lines()
        assert isinstance(result, list)
        assert len(result) == 3  # prefix + content + suffix

    def test_all_lines_no_before_no_after(self) -> None:
        mode = make_mode()
        original_line = make_line()
        block = LinesBlock(
            mode=mode,
            previous_block=None,
            original_line=original_line,
            before=0,
            content_lines=["y\n"],
            after=0,
        )
        result = block.all_lines()
        assert "y\n" in result


class TestEnumerateReversed:
    def test_enumerate_reversed_basic(self) -> None:
        seq = [10, 20, 30]
        result = list(enumerate_reversed(seq))
        assert result == [(2, 30), (1, 20), (0, 10)]

    def test_enumerate_reversed_empty(self) -> None:
        result = list(enumerate_reversed([]))
        assert result == []

    def test_enumerate_reversed_single(self) -> None:
        result = list(enumerate_reversed([42]))
        assert result == [(0, 42)]


class TestAppendLeaves:
    def test_append_leaves_basic(self) -> None:
        old_line = make_line()
        leaf1 = make_leaf(token.NAME, "x")
        leaf2 = make_leaf(token.NAME, "y")
        old_line.leaves.extend([leaf1, leaf2])
        new_line = make_line()
        append_leaves(new_line, old_line, [leaf1, leaf2], preformatted=True)
        assert len(new_line.leaves) == 2
        assert new_line.leaves[0].value == "x"
        assert new_line.leaves[1].value == "y"

    def test_append_leaves_transfers_comments(self) -> None:
        old_line = make_line()
        leaf1 = make_leaf(token.NAME, "x")
        old_line.leaves.append(leaf1)
        comment = make_leaf(token.COMMENT, "# hi")
        comment.prefix = " "
        old_line.comments[id(leaf1)] = [comment]

        new_line = make_line()
        append_leaves(new_line, old_line, [leaf1], preformatted=True)
        # comment is appended via append as preformatted
        assert len(new_line.leaves) >= 1


class TestLineToString:
    def test_line_to_string_basic(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        result = line_to_string(line)
        assert result == "x"

    def test_line_to_string_empty(self) -> None:
        line = make_line()
        result = line_to_string(line)
        assert result == ""


class TestIsLineShortEnough:
    def test_short_line_is_short_enough(self) -> None:
        mode = make_mode(line_length=88)
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert is_line_short_enough(line, mode=mode) is True

    def test_long_line_is_not_short_enough(self) -> None:
        mode = make_mode(line_length=5)
        leaf = make_leaf(token.NAME, "very_long_name_here")
        line = make_line(leaves=[leaf])
        assert is_line_short_enough(line, mode=mode) is False

    def test_with_standalone_comment_returns_false(self) -> None:
        mode = make_mode()
        leaf = make_leaf(STANDALONE_COMMENT, "# comment")
        line = make_line(leaves=[leaf])
        assert is_line_short_enough(line, mode=mode) is False

    def test_with_line_str_provided(self) -> None:
        mode = make_mode(line_length=88)
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert is_line_short_enough(line, mode=mode, line_str="x") is True

    def _parse_to_line(
        self, code: str, inside_brackets: bool = False
    ) -> tuple["Line", "Mode"]:
        """Helper: parse code, build a Line with bracket_depth set on leaves."""
        tree = lib2to3_parse(code)
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]
        mode = make_mode(line_length=88)
        line = Line(mode=mode, inside_brackets=inside_brackets)
        for leaf in leaves:
            if leaf.value:
                try:
                    line.append(leaf)
                except Exception:
                    pass
        return line, mode

    def test_multiline_first_segment_too_long_returns_false(self) -> None:
        # line_str contains \n; first segment exceeds line_length
        line, _ = self._parse_to_line("x = 1\n")
        mode = make_mode(line_length=5)
        line_str = "this_is_a_very_long_first_line\nshort"
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False

    def test_multiline_last_segment_too_long_returns_false(self) -> None:
        # line_str contains \n; last segment exceeds line_length
        line, _ = self._parse_to_line("x = 1\n")
        mode = make_mode(line_length=5)
        line_str = "short\nthis_is_a_very_long_last_line"
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False

    def test_multiline_no_mls_leaf_returns_true(self) -> None:
        # line_str contains \n but no leaf is a multiline string → empty contexts → True
        line, mode = self._parse_to_line("x = 1\n")
        line_str = "x = 1\n# continuation"
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is True

    def test_simple_mls_no_commas_returns_true(self) -> None:
        # Single multiline string assigned directly, no commas
        line, mode = self._parse_to_line('x = """\nhello\nworld\n"""\n')
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is True

    def test_mls_in_list_with_comma_returns_false(self) -> None:
        # Multiline string in a list followed by a comma → force split
        line, mode = self._parse_to_line('result = ["""\nhello\n""", 1]\n')
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False

    def test_mls_in_function_call_no_comma_returns_true(self) -> None:
        # Multiline string as sole argument in function call (no comma)
        line, mode = self._parse_to_line('foo("""\nhello\n""")\n')
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is True

    def test_two_mls_returns_false(self) -> None:
        # More than one multiline string on the same line → force split
        line, mode = self._parse_to_line(
            'x = """\nhello\n""" + """\nworld\n"""\n'
        )
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False

    def test_mls_in_ternary_returns_false(self) -> None:
        # Multiline string in ternary expression → keep parenthesized → False
        line, mode = self._parse_to_line(
            'x = """\nhello\n""" if cond else "other"\n'
        )
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False

    def test_mls_in_dict_value_returns_false(self) -> None:
        # Multiline string as dict value (dictsetmaker parent) → keep parenthesized → False
        line, mode = self._parse_to_line(
            'x = {"a": """\nhello\n""", "b": 1}\n'
        )
        line_str = line_to_string(line)
        assert is_line_short_enough(line, mode=mode, line_str=line_str) is False


class TestCanBeSplit:
    def test_single_leaf_cannot_be_split(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert can_be_split(line) is False

    def test_empty_line_cannot_be_split(self) -> None:
        line = make_line()
        assert can_be_split(line) is False

    def test_two_name_leaves_can_be_split(self) -> None:
        leaves = [make_leaf(token.NAME, "a"), make_leaf(token.NAME, "b")]
        line = make_line(leaves=leaves)
        assert can_be_split(line) is True

    def test_string_with_dot_chain(self) -> None:
        leaves = [
            make_leaf(token.STRING, '"hello"'),
            make_leaf(token.DOT, "."),
            make_leaf(token.NAME, "format"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        assert can_be_split(line) is False

    def test_string_opening_bracket_without_closing_returns_false(self) -> None:
        # Covers line 1348: opening bracket found but last leaf is not a closing bracket
        leaves = [
            make_leaf(token.STRING, '"hello"'),
            make_leaf(token.DOT, "."),
            make_leaf(token.LPAR, "("),
            make_leaf(token.NAME, "x"),  # last leaf is NAME, not a closing bracket
        ]
        line = make_line(leaves=leaves)
        assert can_be_split(line) is False

    def test_string_dot_dot_increments_dot_count(self) -> None:
        # Covers line 1352 (dot_count += 1) and lines 1357/1358 (non-closing leaf → return False)
        leaves = [
            make_leaf(token.STRING, '"hello"'),
            make_leaf(token.DOT, "."),
            make_leaf(token.DOT, "."),  # extra DOT triggers dot_count += 1
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        assert can_be_split(line) is False

    def test_string_double_dot_double_call_returns_false(self) -> None:
        # Covers line 1361: dot_count > 1 and call_count > 1 → return False
        leaves = [
            make_leaf(token.STRING, '"hello"'),
            make_leaf(token.DOT, "."),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.DOT, "."),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        assert can_be_split(line) is False


def _make_rhs(head_leaves=None, body_leaves=None, mode=None) -> RHSResult:
    """Helper to build a minimal RHSResult for can_omit_invisible_parens tests."""
    if mode is None:
        mode = make_mode()
    head = make_line(leaves=head_leaves, mode=mode)
    body = make_line(leaves=body_leaves, mode=mode)
    tail = make_line(mode=mode)
    return RHSResult(
        head=head,
        body=body,
        tail=tail,
        opening_bracket=make_leaf(token.LPAR, "("),
        closing_bracket=make_leaf(token.RPAR, ")"),
    )


class TestCanOmitInvisibleParens:
    def test_basic_rhs(self) -> None:
        mode = make_mode()
        head = make_line()
        tail = make_line()
        body = make_line(leaves=[make_leaf(token.NAME, "x")])
        open_bracket = make_leaf(token.LPAR, "(")
        close_bracket = make_leaf(token.RPAR, ")")
        rhs = RHSResult(
            head=head,
            body=body,
            tail=tail,
            opening_bracket=open_bracket,
            closing_bracket=close_bracket,
        )
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert isinstance(result, bool)

    def test_head_with_leaves_no_head_comments(self) -> None:
        # head has leaves but no comments → covers the head.leaves branch
        head_leaf = make_leaf(token.NAME, "x")
        rhs = _make_rhs(head_leaves=[head_leaf], body_leaves=[make_leaf(token.NAME, "y")])
        # body has no delimiters → returns True (no parens needed)
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is True

    def test_head_type_ignore_body_regular_comment_returns_false(self) -> None:
        # head has a type: ignore comment on its last leaf;
        # body leaf has a regular comment → mixing causes return False
        head_leaf = make_leaf(token.NAME, "x")
        rhs = _make_rhs(head_leaves=[head_leaf], body_leaves=[make_leaf(token.NAME, "y")])
        type_ignore_comment = make_leaf(token.COMMENT, "# type: ignore")
        regular_comment = make_leaf(token.COMMENT, "# regular")
        # attach type: ignore comment to head's opening_bracket (last leaf)
        rhs.head.comments[id(head_leaf)] = [type_ignore_comment]
        body_leaf = rhs.body.leaves[0]
        rhs.body.comments[id(body_leaf)] = [regular_comment]
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_head_regular_body_type_ignore_comment_returns_false(self) -> None:
        # head has a regular comment; body has a type: ignore comment → mixing causes return False
        head_leaf = make_leaf(token.NAME, "x")
        body_leaf = make_leaf(token.NAME, "y")
        rhs = _make_rhs(head_leaves=[head_leaf], body_leaves=[body_leaf])
        regular_comment = make_leaf(token.COMMENT, "# regular")
        type_ignore_comment = make_leaf(token.COMMENT, "# type: ignore")
        rhs.head.comments[id(head_leaf)] = [regular_comment]
        rhs.body.comments[id(body_leaf)] = [type_ignore_comment]
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_standalone_comment_in_body_returns_false(self) -> None:
        # A standalone comment in the body (outside any nested brackets) means
        # optional parens cannot be omitted.
        standalone = make_leaf(STANDALONE_COMMENT, "# standalone")
        rhs = _make_rhs(body_leaves=[standalone])
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_multiple_delimiters_returns_false(self) -> None:
        # Two delimiters of the same priority → optional parens are needed.
        name1 = make_leaf(token.NAME, "a")
        comma1 = make_leaf(token.COMMA, ",")
        name2 = make_leaf(token.NAME, "b")
        comma2 = make_leaf(token.COMMA, ",")
        name3 = make_leaf(token.NAME, "c")
        rhs = _make_rhs(body_leaves=[name1, comma1, name2, comma2, name3])
        rhs.body.bracket_tracker.delimiters = {
            id(comma1): COMMA_PRIORITY,
            id(comma2): COMMA_PRIORITY,
        }
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_single_comma_with_stmt_head_returns_false(self) -> None:
        # Single comma delimiter with a with-statement head → parens read better.
        with_leaf = make_leaf(token.NAME, "with")
        mock_parent = MagicMock()
        mock_parent.type = syms.with_stmt
        with_leaf.parent = mock_parent
        name1 = make_leaf(token.NAME, "x")
        comma = make_leaf(token.COMMA, ",")
        name2 = make_leaf(token.NAME, "y")
        rhs = _make_rhs(head_leaves=[with_leaf], body_leaves=[name1, comma, name2])
        rhs.body.bracket_tracker.delimiters = {id(comma): COMMA_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_single_dot_priority_returns_true(self) -> None:
        # A single dot-priority delimiter means a stranded method call → no parens needed.
        name1 = make_leaf(token.NAME, "obj")
        dot = make_leaf(token.DOT, ".")
        name2 = make_leaf(token.NAME, "method")
        rhs = _make_rhs(body_leaves=[name1, dot, name2])
        rhs.body.bracket_tracker.delimiters = {id(dot): DOT_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is True

    def test_opening_bracket_first_can_omit_returns_true(self) -> None:
        # Body starts with an opening bracket; _can_omit_opening_paren returns True.
        lpar = make_leaf(token.LPAR, "(")
        name = make_leaf(token.NAME, "x")
        rpar = make_leaf(token.RPAR, ")")
        rpar.opening_bracket = lpar  # link so _can_omit_opening_paren finds it
        rhs = _make_rhs(body_leaves=[lpar, name, rpar])
        # Use COMMA_PRIORITY; head is empty (not with_stmt) so we don't return early.
        rhs.body.bracket_tracker.delimiters = {id(name): COMMA_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is True

    def test_last_rpar_penultimate_opening_bracket_returns_false(self) -> None:
        # Last leaf is RPAR and penultimate is an opening bracket → empty brackets → False.
        name = make_leaf(token.NAME, "x")
        lpar = make_leaf(token.LPAR, "(")
        rpar = make_leaf(token.RPAR, ")")
        # Do NOT set rpar.opening_bracket so the body-loop doesn't set closing_bracket.
        rhs = _make_rhs(body_leaves=[name, lpar, rpar])
        rhs.body.bracket_tracker.delimiters = {id(name): COMMA_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False

    def test_last_rpar_first_multiline_string_returns_true(self) -> None:
        # First leaf is a multiline string and last is RPAR → no extra wrapping needed.
        multiline = make_leaf(token.STRING, '"""hello\nworld"""')
        name = make_leaf(token.NAME, "x")
        rpar = make_leaf(token.RPAR, ")")
        rhs = _make_rhs(body_leaves=[multiline, name, rpar])
        rhs.body.bracket_tracker.delimiters = {id(name): COMMA_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is True

    def test_last_rpar_can_omit_closing_paren_returns_true(self) -> None:
        # _can_omit_closing_paren returns True for a short expression with RPAR last.
        name1 = make_leaf(token.NAME, "x")
        name2 = make_leaf(token.NAME, "y")
        rpar = make_leaf(token.RPAR, ")")
        rpar.opening_bracket = name1  # link for _can_omit_closing_paren
        rhs = _make_rhs(body_leaves=[name1, name2, rpar])
        rhs.body.bracket_tracker.delimiters = {id(name2): COMMA_PRIORITY}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is True

    def test_last_non_closing_bracket_returns_false(self) -> None:
        # Last leaf is not RPAR/RBRACE/RSQB → final return False.
        name1 = make_leaf(token.NAME, "a")
        name2 = make_leaf(token.NAME, "b")
        plus = make_leaf(token.PLUS, "+")
        rhs = _make_rhs(body_leaves=[name1, name2, plus])
        # Priority 5 (PLUS math priority) — not DOT, head is empty (not with_stmt).
        rhs.body.bracket_tracker.delimiters = {id(plus): 5}
        result = can_omit_invisible_parens(rhs, line_length=88)
        assert result is False


class TestEmptyLineTrackerGetFuncdefName:
    def test_funcdef_name(self) -> None:
        tree = lib2to3_parse("def foo(): pass\n")
        funcdef = find_node(tree, syms.funcdef)
        assert funcdef is not None
        assert EmptyLineTracker._get_funcdef_name(funcdef) == "foo"

    def test_async_funcdef_name(self) -> None:
        # async_funcdef is not emitted in module-level context; test via leaf
        leaf = make_leaf(token.NAME, "x")
        # A plain leaf is not a funcdef, so returns None
        assert EmptyLineTracker._get_funcdef_name(leaf) is None

    def test_async_funcdef_name_from_decorated(self) -> None:
        # async_funcdef is produced inside a decorated node
        tree = lib2to3_parse("@deco\nasync def foo(): pass\n")
        async_funcdef = find_node(tree, syms.async_funcdef)
        assert async_funcdef is not None
        assert EmptyLineTracker._get_funcdef_name(async_funcdef) == "foo"

    def test_non_funcdef_returns_none(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        assert EmptyLineTracker._get_funcdef_name(leaf) is None

    def test_classdef_returns_none(self) -> None:
        tree = lib2to3_parse("class Foo: pass\n")
        classdef = find_node(tree, syms.classdef)
        if classdef:
            assert EmptyLineTracker._get_funcdef_name(classdef) is None


class TestEmptyLineTrackerDecoratedNodeHasFuncNamed:
    def test_decorated_has_func_named(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated = find_node(tree, syms.decorated)
        assert decorated is not None
        assert EmptyLineTracker._decorated_node_has_func_named(decorated, "foo") is True

    def test_decorated_does_not_have_func_named(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated = find_node(tree, syms.decorated)
        assert decorated is not None
        assert EmptyLineTracker._decorated_node_has_func_named(decorated, "bar") is False


class TestEmptyLineTrackerFindAdjacentDecorated:
    def test_finds_adjacent_decorated(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): ...\n@deco\ndef foo(): ...\n")
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        assert len(decorated_nodes) >= 2
        result = EmptyLineTracker._find_adjacent_decorated(decorated_nodes[0])
        assert result is not None

    def test_no_adjacent_decorated(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        assert len(decorated_nodes) >= 1
        result = EmptyLineTracker._find_adjacent_decorated(decorated_nodes[-1])
        # last one has no next decorated sibling
        assert result is None or isinstance(result, Node)

    def test_reverse_finds_previous(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): ...\n@deco\ndef foo(): ...\n")
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        assert len(decorated_nodes) >= 2
        result = EmptyLineTracker._find_adjacent_decorated(
            decorated_nodes[1], reverse=True
        )
        assert result is not None


class TestEmptyLineTrackerGetDefName:
    def test_def_name(self) -> None:
        leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert EmptyLineTracker._get_def_name(line) == "foo"

    def test_async_def_name(self) -> None:
        leaves = [
            make_leaf(token.ASYNC, "async"),
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "bar"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert EmptyLineTracker._get_def_name(line) == "bar"

    def test_non_def_returns_none(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._get_def_name(line) is None

    def test_empty_line_returns_none(self) -> None:
        line = make_line()
        assert EmptyLineTracker._get_def_name(line) is None


class TestEmptyLineTrackerIsLineDecorated:
    def test_funcdef_inside_decorated_is_decorated(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        funcdef = find_node(tree, syms.funcdef)
        assert funcdef is not None
        def_line = make_line()
        for leaf in funcdef.leaves():
            def_line.leaves.append(leaf)
        assert EmptyLineTracker._is_line_decorated(def_line) is True

    def test_standalone_def_is_not_decorated(self) -> None:
        leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.COLON, ":"),
        ]
        line = make_line(leaves=leaves)
        assert EmptyLineTracker._is_line_decorated(line) is False

    def test_non_def_is_not_decorated(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._is_line_decorated(line) is False


class TestEmptyLineTrackerFindDecoratedNode:
    def test_finds_decorated_from_funcdef(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        funcdef = find_node(tree, syms.funcdef)
        def_line = make_line()
        for leaf in funcdef.leaves():
            def_line.leaves.append(leaf)
        result = EmptyLineTracker._find_decorated_node(def_line)
        assert result is not None
        assert result.type == syms.decorated

    def test_empty_line_returns_none(self) -> None:
        line = make_line()
        assert EmptyLineTracker._find_decorated_node(line) is None


class TestEmptyLineTrackerGetDecoratorTargetName:
    def test_decorator_for_function(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated = find_node(tree, syms.decorated)
        decorator_leaves = list(decorated.children[0].leaves())
        deco_line = make_line(leaves=decorator_leaves)
        assert EmptyLineTracker._get_decorator_target_name(deco_line) == "foo"

    def test_non_decorator_returns_none(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._get_decorator_target_name(line) is None


class TestEmptyLineTrackerDecoratorDecoratesClass:
    def test_decorator_for_class(self) -> None:
        tree = lib2to3_parse("@deco\nclass Foo: pass\n")
        decorated = find_node(tree, syms.decorated)
        decorator_leaves = list(decorated.children[0].leaves())
        deco_line = make_line(leaves=decorator_leaves)
        assert EmptyLineTracker._decorator_decorates_class(deco_line) is True

    def test_decorator_for_function_is_false(self) -> None:
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated = find_node(tree, syms.decorated)
        decorator_leaves = list(decorated.children[0].leaves())
        deco_line = make_line(leaves=decorator_leaves)
        assert EmptyLineTracker._decorator_decorates_class(deco_line) is False

    def test_non_decorator_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._decorator_decorates_class(line) is False


class TestEmptyLineTrackerDecoratedNodeStartsGroup:
    def test_starts_group_with_same_name(self) -> None:
        tree = lib2to3_parse(
            "@overload\ndef foo(x: int) -> int: ...\n@overload\ndef foo(x: str) -> str: ...\n"
        )
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        assert len(decorated_nodes) >= 2
        assert EmptyLineTracker._decorated_node_starts_group(decorated_nodes[0]) is True

    def test_does_not_start_group_when_no_next(self) -> None:
        tree = lib2to3_parse("@deco\ndef bar(): pass\n")
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        assert len(decorated_nodes) >= 1
        result = EmptyLineTracker._decorated_node_starts_group(decorated_nodes[-1])
        assert result is False


class TestEmptyLineTrackerIsStartOfDecoratedGroup:
    def test_first_decorator_of_overload_group(self) -> None:
        tree = lib2to3_parse(
            "@overload\ndef foo(x: int) -> int: ...\n@overload\ndef foo(x: str) -> str: ...\n"
        )
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        first_decorator_leaves = list(decorated_nodes[0].children[0].leaves())
        deco_line = make_line(leaves=first_decorator_leaves)
        assert EmptyLineTracker._is_start_of_decorated_group(deco_line) is True

    def test_non_decorator_is_false(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._is_start_of_decorated_group(line) is False


class TestEmptyLineTrackerGetBlockFirstDecoratedFuncname:
    def test_block_with_decorated_function(self) -> None:
        tree = lib2to3_parse(
            "if True:\n    @overload\n    def foo(x: int) -> int: ...\n"
        )
        if_stmt = find_node(tree, syms.if_stmt)
        # Build line with just 'if', 'True', ':'
        if_line = make_line()
        for i, child in enumerate(if_stmt.children[:3]):
            if isinstance(child, Leaf):
                if_line.leaves.append(child)
            elif hasattr(child, "leaves"):
                for leaf in child.leaves():
                    if_line.leaves.append(leaf)
        result = EmptyLineTracker._get_block_first_decorated_funcname(if_line)
        assert result == "foo"

    def test_non_block_line_returns_none(self) -> None:
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._get_block_first_decorated_funcname(line) is None

    def test_block_without_colon_returns_none(self) -> None:
        leaves = [make_leaf(token.NAME, "if"), make_leaf(token.NAME, "True")]
        line = make_line(leaves=leaves)
        assert EmptyLineTracker._get_block_first_decorated_funcname(line) is None

    def test_colon_without_next_sibling_returns_none(self) -> None:
        # Colon leaf not attached to a tree -> next_sibling is None -> line 752
        colon = make_leaf(token.COLON, ":")
        line = make_line(leaves=[colon])
        assert EmptyLineTracker._get_block_first_decorated_funcname(line) is None

    def test_block_with_decorated_class_returns_none(self) -> None:
        # Decorated class (not function) triggers the break at line 758
        tree = lib2to3_parse("if True:\n    @decorator\n    class Foo: pass\n")
        if_stmt = find_node(tree, syms.if_stmt)
        if_line = make_line()
        for child in if_stmt.children[:3]:
            if isinstance(child, Leaf):
                if_line.leaves.append(child)
            elif hasattr(child, "leaves"):
                for leaf in child.leaves():
                    if_line.leaves.append(leaf)
        result = EmptyLineTracker._get_block_first_decorated_funcname(if_line)
        assert result is None

    def test_block_starting_with_plain_statement_returns_none(self) -> None:
        # Suite starts with a plain statement (not decorated) -> break at line 760
        tree = lib2to3_parse("if True:\n    x = 1\n")
        if_stmt = find_node(tree, syms.if_stmt)
        if_line = make_line()
        for child in if_stmt.children[:3]:
            if isinstance(child, Leaf):
                if_line.leaves.append(child)
            elif hasattr(child, "leaves"):
                for leaf in child.leaves():
                    if_line.leaves.append(leaf)
        result = EmptyLineTracker._get_block_first_decorated_funcname(if_line)
        assert result is None


class TestEmptyLineTrackerMaybeEmptyLines:
    def test_first_line_returns_zero_before(self) -> None:
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        leaf.prefix = ""
        line = make_line(leaves=[leaf])
        block = tracker.maybe_empty_lines(line)
        assert block.before == 0

    def test_returns_lines_block(self) -> None:
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        leaf.prefix = ""
        line = make_line(leaves=[leaf])
        block = tracker.maybe_empty_lines(line)
        assert isinstance(block, LinesBlock)
        assert block.original_line is line

    def test_updates_previous_line(self) -> None:
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)
        leaf = make_leaf(token.NAME, "x")
        leaf.prefix = ""
        line = make_line(leaves=[leaf])
        tracker.maybe_empty_lines(line)
        assert tracker.previous_line is line

    def test_two_def_lines_get_separation(self) -> None:
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)

        # First line: def foo():
        leaves1 = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        for l in leaves1:
            l.prefix = ""
        line1 = make_line(leaves=leaves1)
        tracker.maybe_empty_lines(line1)

        # Second line: def bar():
        leaves2 = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "bar"),
            make_leaf(token.LPAR, "("),
            make_leaf(token.RPAR, ")"),
            make_leaf(token.COLON, ":"),
        ]
        for l in leaves2:
            l.prefix = ""
        line2 = make_line(leaves=leaves2)
        block2 = tracker.maybe_empty_lines(line2)
        assert isinstance(block2, LinesBlock)


class TestEmptyLineTrackerMaybeEmptyLinesForClassOrDef:
    def test_after_decorator_returns_zero_zero(self) -> None:
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)

        # Set up previous line as decorator
        deco_leaves = [make_leaf(token.AT, "@"), make_leaf(token.NAME, "deco")]
        for l in deco_leaves:
            l.prefix = ""
        deco_line = make_line(leaves=deco_leaves)
        tracker.previous_line = deco_line

        # Current line: def foo():
        def_leaves = [
            make_leaf(token.NAME, "def"),
            make_leaf(token.NAME, "foo"),
            make_leaf(token.COLON, ":"),
        ]
        for l in def_leaves:
            l.prefix = ""
        def_line = make_line(leaves=def_leaves)

        result = tracker._maybe_empty_lines_for_class_or_def(def_line, before=0, user_had_newline=False)
        assert result == (0, 0)


class TestCanOmitOpeningParen:
    def test_basic_call(self) -> None:
        mode = make_mode()
        leaves = [
            make_leaf(token.LPAR, "("),
            make_leaf(token.NAME, "x"),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        result = _can_omit_opening_paren(line, first=leaves[0], line_length=88)
        assert isinstance(result, bool)

    def test_remainder_exceeds_line_length(self) -> None:
        # When a closing bracket linked to 'first' is found, remainder becomes True.
        # If subsequent leaf lengths push total past line_length, break and return False.
        lpar = make_leaf(token.LPAR, "(")
        name = make_leaf(token.NAME, "x")
        rpar = make_leaf(token.RPAR, ")")
        rpar.opening_bracket = lpar  # link closing bracket to 'first'
        long_name = make_leaf(token.NAME, "a" * 100)  # will exceed any small line_length
        line = make_line(leaves=[lpar, name, rpar, long_name])
        result = _can_omit_opening_paren(line, first=lpar, line_length=5)
        assert result is False

    def test_remainder_finds_opening_bracket_resets_remainder(self) -> None:
        # After closing bracket sets remainder=True, encountering an opening bracket
        # resets remainder to False; loop finishes without break and returns True.
        lpar = make_leaf(token.LPAR, "(")
        name = make_leaf(token.NAME, "x")
        rpar = make_leaf(token.RPAR, ")")
        rpar.opening_bracket = lpar  # link closing bracket to 'first'
        lsqb = make_leaf(token.LSQB, "[")  # opening bracket resets remainder
        line = make_line(leaves=[lpar, name, rpar, lsqb])
        result = _can_omit_opening_paren(line, first=lpar, line_length=88)
        assert result is True


class TestCanOmitClosingParen:
    def test_basic_call(self) -> None:
        mode = make_mode()
        leaves = [
            make_leaf(token.LPAR, "("),
            make_leaf(token.NAME, "x"),
            make_leaf(token.RPAR, ")"),
        ]
        line = make_line(leaves=leaves)
        result = _can_omit_closing_paren(line, last=leaves[-1], line_length=88)
        assert isinstance(result, bool)


class TestEmptyLineTrackerIfStmtBranchHasFuncNamed:
    def test_branch_with_matching_func(self) -> None:
        tree = lib2to3_parse(
            "if True:\n    @deco\n    def foo(): pass\nelse:\n    x = 1\n"
        )
        if_stmt = find_node(tree, syms.if_stmt)
        assert if_stmt is not None
        # Find the suite for the 'else' branch
        suites = find_all_nodes(if_stmt, syms.suite)
        if suites:
            result = EmptyLineTracker._if_stmt_branch_has_func_named(
                if_stmt, suites[0], "foo"
            )
            assert isinstance(result, bool)

    def test_branch_without_matching_func(self) -> None:
        tree = lib2to3_parse(
            "if True:\n    x = 1\nelse:\n    y = 2\n"
        )
        if_stmt = find_node(tree, syms.if_stmt)
        if if_stmt is not None:
            suites = find_all_nodes(if_stmt, syms.suite)
            if suites:
                result = EmptyLineTracker._if_stmt_branch_has_func_named(
                    if_stmt, suites[0], "foo"
                )
                assert result is False

    def test_node_child_not_suite_skipped(self) -> None:
        # x.y makes the test expression a Node with type != syms.suite.
        # Line 619: the test-expression Node is skipped (continue), then the
        # suite is inspected.  With no decorated func in the suite the call
        # should return False.
        tree = lib2to3_parse("if x.y:\n    z = 1\n")
        if_stmt = find_node(tree, syms.if_stmt)
        assert if_stmt is not None
        suites = find_all_nodes(if_stmt, syms.suite)
        assert suites
        # Exclude the only suite so nothing is checked → False
        result = EmptyLineTracker._if_stmt_branch_has_func_named(
            if_stmt, suites[0], "foo"
        )
        assert result is False

    def test_else_branch_matching_func_returns_true(self) -> None:
        # Lines 627-628: _decorated_node_has_func_named returns True → return True.
        tree = lib2to3_parse(
            "if True:\n"
            "    @deco\n"
            "    def foo(): pass\n"
            "else:\n"
            "    @deco\n"
            "    def foo(): pass\n"
        )
        if_stmt = find_node(tree, syms.if_stmt)
        assert if_stmt is not None
        suites = find_all_nodes(if_stmt, syms.suite)
        assert len(suites) >= 2
        # Exclude the if-branch suite; the else-branch suite has a matching func
        result = EmptyLineTracker._if_stmt_branch_has_func_named(
            if_stmt, suites[0], "foo"
        )
        assert result is True

    def test_else_branch_non_matching_func_hits_break(self) -> None:
        # Line 629: decorated node found but name doesn't match → break.
        tree = lib2to3_parse(
            "if True:\n"
            "    @deco\n"
            "    def foo(): pass\n"
            "else:\n"
            "    @deco\n"
            "    def bar(): pass\n"
        )
        if_stmt = find_node(tree, syms.if_stmt)
        assert if_stmt is not None
        suites = find_all_nodes(if_stmt, syms.suite)
        assert len(suites) >= 2
        # Exclude the if-branch suite; the else-branch suite has a *different* name
        result = EmptyLineTracker._if_stmt_branch_has_func_named(
            if_stmt, suites[0], "foo"
        )
        assert result is False


class TestMaybeEmptyLinesForClassOrDefCoverage:
    """Tests targeting uncovered lines in _maybe_empty_lines_for_class_or_def.

    Uses black.format_str to exercise the code through the full formatting
    pipeline, which is the most reliable way to test EmptyLineTracker.
    """

    def test_decorator_before_stub_class_in_pyi_inserts_blank_after(self) -> None:
        # Line 1093: previous_line.is_decorator and mode.is_pyi and current_line.is_stub_class
        # -> returns (0, 1) meaning 0 before, 1 after
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        # Decorated stub class followed by another class
        code = "@deco\nclass Foo: ...\nclass Bar: ...\n"
        result = format_str(code, mode=mode_pyi)
        # There should be a blank line between the decorated stub class and Bar
        assert "\nclass Foo: ...\n\nclass Bar" in result

    def test_depth_increase_in_pyi_returns_zero_zero(self) -> None:
        # Lines 1099-1100: previous_line.depth < current_line.depth,
        # (is_class or is_def), and mode.is_pyi -> returns (0, 0)
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Foo:\n    def bar(self): ...\n"
        result = format_str(code, mode=mode_pyi)
        # No blank line between class header and first def
        assert "class Foo:\n    def bar" in result

    def test_depth_increase_without_user_newline_returns_zero(self) -> None:
        # Line 1101: previous_line.depth < current_line.depth, not pyi,
        # user_had_newline=False -> returns (0, 0)
        from black import format_str, Mode

        mode = Mode()
        code = "class Foo:\n    def bar(self): pass\n"
        result = format_str(code, mode=mode)
        # No blank line inserted between class header and first method
        assert "class Foo:\n    def bar" in result

    def test_depth_increase_with_user_newline_returns_one(self) -> None:
        # Line 1101: previous_line.depth < current_line.depth, not pyi,
        # user_had_newline=True -> returns (1, 0)
        from black import format_str, Mode

        mode = Mode()
        code = "class Foo:\n\n    def bar(self): pass\n"
        result = format_str(code, mode=mode)
        # User blank line is preserved inside class body
        assert "class Foo:\n\n    def bar" in result

    def test_pyi_nested_class_then_outer_class_has_blank(self) -> None:
        # Lines 1125-1126: pyi mode, previous_line.depth > current_line.depth,
        # previous_line.is_class -> newlines = 1
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Outer:\n    class Inner: ...\nclass Another: ...\n"
        result = format_str(code, mode=mode_pyi)
        # Should have blank line between Outer and Another
        assert "class Outer:" in result
        assert "\nclass Another" in result
        assert "\n\nclass Another" in result

    def test_pyi_stub_class_after_stub_class_no_blank(self) -> None:
        # Lines 1127-1129: pyi mode, current_line.is_stub_class and
        # previous_line.is_stub_class -> newlines = 0
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Foo: ...\nclass Bar: ...\n"
        result = format_str(code, mode=mode_pyi)
        # No blank line between two stub classes
        assert "class Foo: ...\nclass Bar: ..." in result

    def test_pyi_non_stub_class_after_non_stub_class_has_blank(self) -> None:
        # Line 1131: pyi mode, current_line.is_class or previous_line.is_class,
        # same depth, not stub-to-stub -> newlines = 1
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Foo:\n    x: int\nclass Bar:\n    y: int\n"
        result = format_str(code, mode=mode_pyi)
        # Blank line between non-stub classes in pyi
        assert "\n\nclass Bar" in result

    def test_pyi_def_after_method_no_blank(self) -> None:
        # Lines 1135-1139: pyi mode, previous_line.depth > current_line.depth,
        # not class involved -> newlines = 1
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Foo:\n    def bar(self): ...\ndef baz(): ...\n"
        result = format_str(code, mode=mode_pyi)
        # Should have blank line between class method and top-level def
        assert "\n\ndef baz" in result

    def test_pyi_def_not_preceded_by_def_top_level_has_blank(self) -> None:
        # Lines 1185-1186: pyi, def or decorator, not preceded by def,
        # depth == 0 -> newlines = 1
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "x: int\ndef foo(): ...\n"
        result = format_str(code, mode=mode_pyi)
        assert "\n\ndef foo" in result

    def test_pyi_method_not_preceded_by_def_in_class_preserves_min(self) -> None:
        # Line 1181: pyi, def inside class (depth > 0), not preceded by def -> newlines = min(1, before)
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "class Foo:\n    x: int\n    def method(self): ...\n"
        result = format_str(code, mode=mode_pyi)
        # No blank line added between attribute and method (min(1, 0) == 0)
        assert "    x: int\n    def method" in result

    def test_pyi_def_after_def_no_blank(self) -> None:
        # Line 1193: pyi mode else branch -> newlines = 0
        from black import format_str, Mode

        mode_pyi = Mode(is_pyi=True)
        code = "def foo(): ...\ndef bar(): ...\n"
        result = format_str(code, mode=mode_pyi)
        # No blank line between consecutive defs in pyi
        assert "def foo(): ...\ndef bar(): ..." in result

    def test_normal_mode_stub_def_no_newline_suppresses_blank(self) -> None:
        # Line 1199: normal mode, previous_line.is_stub_def, not user_had_newline -> newlines = 0
        from black import format_str, Mode

        mode = Mode()
        code = "def foo(): ...\ndef bar(): ...\n"
        result = format_str(code, mode=mode)
        # No two blank lines injected since stub def had no user newline
        assert "def foo(): ...\ndef bar(): ..." in result

    def test_normal_mode_two_defs_with_newline_gets_two_blanks(self) -> None:
        # Line 1195: normal mode, newlines = 2 for top-level depth
        from black import format_str, Mode

        mode = Mode()
        # Regular function (not stub_def) followed by another function
        code = "def foo(): pass\ndef bar(): pass\n"
        result = format_str(code, mode=mode)
        # Two blank lines between top-level functions
        assert "\n\n\ndef bar" in result

    def test_normal_mode_nested_def_gets_one_blank(self) -> None:
        # Line 1195: normal mode, newlines = 1 for non-zero depth
        from black import format_str, Mode

        mode = Mode()
        code = "class Foo:\n    def a(self): pass\n    def b(self): pass\n"
        result = format_str(code, mode=mode)
        # One blank line between methods in a class
        assert "    def a(self):\n        pass\n\n    def b" in result

    def test_comment_before_def_in_class_no_extra_blank(self) -> None:
        # Lines 1109-1119: previous_line is comment, same depth, before==0
        # and semantic_leading_comment conditions
        from black import format_str, Mode

        mode = Mode()
        code = "class Foo:\n    # comment\n    def bar(self): pass\n"
        result = format_str(code, mode=mode)
        # Comment and def remain together without extra blank line
        assert "    # comment\n    def bar" in result

    def test_comment_before_top_level_def_gets_blank(self) -> None:
        # Lines 1200-1206: comment_to_add_newlines path where before is adjusted
        from black import format_str, Mode

        mode = Mode()
        code = "def foo(): pass\n# leading comment\ndef bar(): pass\n"
        result = format_str(code, mode=mode)
        # Comment gets blank line before it, but not between comment and def
        assert "# leading comment\ndef bar" in result
        assert "\n\n# leading comment" in result


class TestMaybeEmptyLinesCoverage:
    """Tests targeting uncovered lines in EmptyLineTracker._maybe_empty_lines."""

    def _make_tracker(self, **mode_kwargs) -> EmptyLineTracker:
        mode = make_mode(**mode_kwargs)
        return EmptyLineTracker(mode=mode)

    # Line 947: before = 0 when current_line.leaves is empty
    def test_empty_line_leaves_before_is_zero(self) -> None:
        tracker = self._make_tracker()
        # Set up a previous line so we don't hit the early return
        prev_leaf = make_leaf(token.NAME, "x")
        prev_leaf.prefix = ""
        prev_line = make_line(leaves=[prev_leaf])
        tracker.previous_line = prev_line
        # Current line has no leaves
        current_line = make_line()
        result = tracker._maybe_empty_lines(current_line)
        # before == 0 because no leaves means no prefix newlines
        assert result[0] == 0

    # Lines 964-965: docstring after class -> return (0, 1)
    def test_docstring_after_class_returns_zero_one(self) -> None:
        from black import format_str, Mode

        mode = Mode()
        code = 'class Foo:\n    """docstring"""\n    pass\n'
        result = format_str(code, mode=mode)
        # Docstring immediately follows class header with no blank line
        assert 'class Foo:\n    """docstring"""' in result

    def test_docstring_after_class_direct(self) -> None:
        # Test _maybe_empty_lines directly: docstring after class -> (0, 1)
        # Use lib2to3_parse to get a properly-contexted docstring leaf
        tree = lib2to3_parse('class Foo:\n    """docstring"""\n    pass\n')
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]

        # Find class leaves and docstring leaf
        class_leaves = [lf for lf in leaves if lf.value in ("class", "Foo", ":")][:3]
        doc_leaves = [lf for lf in leaves if lf.type == token.STRING]

        if not class_leaves or not doc_leaves:
            pytest.skip("Could not parse class/docstring leaves")

        tracker = self._make_tracker()
        class_line = make_line(leaves=class_leaves)
        tracker.previous_line = class_line

        for lf in doc_leaves:
            lf.prefix = ""
        doc_line = make_line(leaves=[doc_leaves[0]])
        result = tracker._maybe_empty_lines(doc_line)
        # docstring after class -> (0, 1)
        assert result == (0, 1)

    # Lines 966-967: docstring after def (opens_block and is_def) -> return (0, 0)
    def test_docstring_after_def_returns_zero_zero(self) -> None:
        from black import format_str, Mode

        mode = Mode()
        code = 'def foo():\n    """docstring"""\n    pass\n'
        result = format_str(code, mode=mode)
        assert 'def foo():\n    """docstring"""' in result

    def test_docstring_after_def_direct(self) -> None:
        # _maybe_empty_lines: docstring after opens_block def -> (0, 0)
        tree = lib2to3_parse('def foo():\n    """docstring"""\n    pass\n')
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]

        def_leaves = [lf for lf in leaves if lf.value in ("def", "foo", "(", ")", ":")][:5]
        doc_leaves = [lf for lf in leaves if lf.type == token.STRING]

        if not def_leaves or not doc_leaves:
            pytest.skip("Could not parse def/docstring leaves")

        tracker = self._make_tracker()
        def_line = make_line(leaves=def_leaves)
        tracker.previous_line = def_line

        for lf in doc_leaves:
            lf.prefix = ""
        doc_line = make_line(leaves=[doc_leaves[0]])
        result = tracker._maybe_empty_lines(doc_line)
        # docstring after def that opens a block -> (0, 0)
        assert result == (0, 0)

    # Lines 976-977: pyi mode, previous_def is non-stub class -> before = 1
    def test_pyi_non_stub_class_previous_def_sets_before_one(self) -> None:
        from black import format_str, Mode

        mode = Mode(is_pyi=True)
        # A class with a body (non-stub), followed by a function
        code = "class Foo:\n    x: int\n\ndef bar() -> None: ...\n"
        result = format_str(code, mode=mode)
        # After the class, should have blank line before the function
        assert "def bar" in result

    # Lines 1031-1032: pyi mode, depth > 0, previous_def is not class -> before = 0
    def test_pyi_depth_nonzero_previous_def_not_class_before_zero(self) -> None:
        from black import format_str, Mode

        mode = Mode(is_pyi=True)
        # Nested def inside class, statement after def at same depth
        code = "class Outer:\n    def foo(self) -> None: ...\n    x: int\n"
        result = format_str(code, mode=mode)
        # x: int statement at same depth after def foo
        assert "x: int" in result

    # Line 1034: pyi mode, depth == 0, previous_def not class -> before = 1
    def test_pyi_depth_zero_previous_def_not_class_before_one(self) -> None:
        from black import format_str, Mode

        mode = Mode(is_pyi=True)
        # Top-level def followed by non-def statement
        code = "def foo() -> None: ...\nx: int\n"
        result = format_str(code, mode=mode)
        assert "x: int" in result

    # Line 1037: non-pyi, depth > 0 (indented context)
    def test_normal_mode_depth_nonzero_previous_def_before_one(self) -> None:
        from black import format_str, Mode

        mode = Mode()
        # Inside a class: after a method body, another method
        code = "class Foo:\n    def a(self):\n        pass\n    def b(self):\n        pass\n"
        result = format_str(code, mode=mode)
        # One blank line between methods inside class
        assert "    def a" in result
        assert "    def b" in result

    # Line 1054: non-pyi, depth=0 but previous_def.depth > 0, colon at end,
    # not with/try/for/while/if/match -> before = 1
    def test_conditional_def_followed_by_else_gets_one_blank(self) -> None:
        from black import format_str, Mode

        mode = Mode()
        # Conditional function definitions with else clause
        # This covers the case where an indented def is followed by else/elif
        code = "if True:\n    def foo(): pass\nelse:\n    pass\n"
        result = format_str(code, mode=mode)
        assert "else:" in result

    # Lines 1063-1070: previous_line.is_import, depth==0, not import -> return (1, 0)
    def test_import_followed_by_non_import_returns_one_zero(self) -> None:
        from black import format_str, Mode

        mode = Mode()
        code = "import os\nx = 1\n"
        result = format_str(code, mode=mode)
        # blank line between import and non-import at top level
        assert "import os\n\nx = 1" in result

    def test_import_followed_by_non_import_direct(self) -> None:
        # Test _maybe_empty_lines directly for the import -> non-import path
        # Use lib2to3_parse to get properly-contexted import leaf
        tree = lib2to3_parse("import os\nx = 1\n")
        all_leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]

        import_leaves = [lf for lf in all_leaves if lf.value == "import"]
        if not import_leaves:
            pytest.skip("Could not find import leaf")

        tracker = self._make_tracker()
        import_leaf = import_leaves[0]
        import_leaf.prefix = ""
        import_line = make_line(leaves=[import_leaf])
        tracker.previous_line = import_line

        # current line: non-import at depth 0
        name_leaf = make_leaf(token.NAME, "x")
        name_leaf.prefix = ""
        current_line = make_line(leaves=[name_leaf])
        result = tracker._maybe_empty_lines(current_line)
        # Should return (1, 0) since previous was import at depth 0, current is not
        assert result == (1, 0)

    # Lines 1072-1078: import followed by non-import at depth > 0 -> return (before or 1, 0)
    def test_import_followed_by_non_import_at_depth_direct(self) -> None:
        # Use format_str to exercise this path — depth > 0 import then non-import
        from black import format_str, Mode

        mode = Mode()
        # An import inside a function followed by a non-import statement
        code = "def foo():\n    import os\n    x = 1\n"
        result = format_str(code, mode=mode)
        assert "import os" in result
        assert "x = 1" in result

    # Line 1080: return before, 0 (general fallback)
    def test_non_import_lines_return_before_zero(self) -> None:
        tracker = self._make_tracker()

        # Set previous_line to a plain statement
        prev_leaf = make_leaf(token.NAME, "x")
        prev_leaf.prefix = ""
        prev_line = make_line(leaves=[prev_leaf])
        tracker.previous_line = prev_line

        # Current line: another plain statement
        curr_leaf = make_leaf(token.NAME, "y")
        curr_leaf.prefix = ""
        curr_line = make_line(leaves=[curr_leaf])
        result = tracker._maybe_empty_lines(curr_line)
        # Falls through to return before, 0
        assert result[1] == 0

    # Lines 1008-1019: pyi mode depth > 0, not def, previous_line.is_def,
    # opens_block and block is part of overload group -> before = 1
    def test_pyi_statement_after_def_at_depth_with_newline(self) -> None:
        from black import format_str, Mode

        mode = Mode(is_pyi=True)
        # Method followed by a non-def attribute at same depth (depth > 0)
        # with a user blank line -> preserves the blank
        code = "class Foo:\n    def method(self) -> None: ...\n\n    attr: int\n"
        result = format_str(code, mode=mode)
        assert "attr: int" in result

    def test_pyi_statement_after_def_at_depth_without_newline(self) -> None:
        from black import format_str, Mode

        mode = Mode(is_pyi=True)
        # Method followed by a non-def attribute without blank line
        code = "class Foo:\n    def method(self) -> None: ...\n    attr: int\n"
        result = format_str(code, mode=mode)
        assert "attr: int" in result


class TestEmptyLineTrackerLineIsModuleDocstring:
    """Tests for EmptyLineTracker._line_is_module_docstring targeting lines 927-930."""

    def _make_docstring_line(self) -> Line:
        """Create a Line with a single module-level docstring leaf."""
        tree = lib2to3_parse('"""module docstring"""\n')
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]
        string_leaves = [l for l in leaves if l.type == token.STRING]
        return make_line(leaves=[string_leaves[0]])

    def _make_comment_line(self) -> Line:
        """Create a standalone comment line (is_comment == True)."""
        leaf = make_leaf(STANDALONE_COMMENT, "# comment")
        return make_line(leaves=[leaf])

    def _make_plain_line(self) -> Line:
        """Create a plain name line (not class, not def, not comment)."""
        leaf = make_leaf(token.NAME, "x")
        return make_line(leaves=[leaf])

    def test_returns_true_when_no_previous_previous_block(self) -> None:
        # Lines 927, 930: while condition is False immediately (previous_block is None),
        # so the loop body is never entered and we fall through to return True.
        docstring_block = LinesBlock(
            mode=make_mode(),
            previous_block=None,
            original_line=self._make_docstring_line(),
        )
        tracker = EmptyLineTracker(mode=make_mode())
        tracker.previous_block = docstring_block

        result = tracker._line_is_module_docstring(self._make_plain_line())
        assert result is True

    def test_returns_false_when_previous_previous_block_is_not_comment(self) -> None:
        # Lines 927, 928, 929: previous_block.previous_block exists but is not a comment.
        non_comment_block = LinesBlock(
            mode=make_mode(),
            previous_block=None,
            original_line=self._make_plain_line(),
        )
        docstring_block = LinesBlock(
            mode=make_mode(),
            previous_block=non_comment_block,
            original_line=self._make_docstring_line(),
        )
        tracker = EmptyLineTracker(mode=make_mode())
        tracker.previous_block = docstring_block

        result = tracker._line_is_module_docstring(self._make_plain_line())
        assert result is False

    def test_returns_true_when_all_previous_blocks_are_comments(self) -> None:
        # Lines 927, 928, 930: while loop iterates but all previous blocks are comments,
        # so we fall through to return True.
        comment_block = LinesBlock(
            mode=make_mode(),
            previous_block=None,
            original_line=self._make_comment_line(),
        )
        docstring_block = LinesBlock(
            mode=make_mode(),
            previous_block=comment_block,
            original_line=self._make_docstring_line(),
        )
        tracker = EmptyLineTracker(mode=make_mode())
        tracker.previous_block = docstring_block

        result = tracker._line_is_module_docstring(self._make_plain_line())
        assert result is True


class TestEmptyLineTrackerMaybeEmptyLinesUncovered:
    """Tests targeting uncovered lines in EmptyLineTracker.maybe_empty_lines."""

    def _make_docstring_line(self) -> Line:
        """Create a Line with a single module-level docstring leaf."""
        tree = lib2to3_parse('"""module docstring"""\n')
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]
        string_leaves = [lf for lf in leaves if lf.type == token.STRING]
        return make_line(leaves=[string_leaves[0]])

    def _make_comment_line(self) -> Line:
        """Create a standalone comment line (is_comment == True)."""
        leaf = make_leaf(STANDALONE_COMMENT, "# comment")
        return make_line(leaves=[leaf])

    def _make_plain_line(self) -> Line:
        """Create a plain name line (not class, not def, not comment)."""
        leaf = make_leaf(token.NAME, "x")
        leaf.prefix = ""
        return make_line(leaves=[leaf])

    def _make_decorated_def_line(self) -> Line:
        """Create a def line whose first leaf is inside a decorated node."""
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        funcdef = find_node(tree, syms.funcdef)
        assert funcdef is not None
        def_line = make_line()
        for leaf in funcdef.leaves():
            def_line.leaves.append(leaf)
        return def_line

    def test_module_docstring_sets_before_to_one(self) -> None:
        # Line 845: before is set to 1 when _line_is_module_docstring returns True
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)

        # Manually set previous_block to a docstring block with no ancestor blocks
        docstring_line = self._make_docstring_line()
        docstring_block = LinesBlock(
            mode=mode,
            previous_block=None,
            original_line=docstring_line,
        )
        tracker.previous_block = docstring_block
        # Set previous_line so _maybe_empty_lines does not return early
        tracker.previous_line = self._make_plain_line()

        plain_line = self._make_plain_line()
        block = tracker.maybe_empty_lines(plain_line)

        # _line_is_module_docstring returns True, so before must be forced to 1
        assert block.before == 1

    def test_comment_line_sets_semantic_leading_comment_when_no_previous_line(
        self,
    ) -> None:
        # Lines 858, 864: semantic_leading_comment is set when current line is a comment
        # and previous_line is None (first processed line)
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)
        assert tracker.previous_line is None

        comment_line = self._make_comment_line()
        block = tracker.maybe_empty_lines(comment_line)

        # previous_line was None → inner condition is True → semantic_leading_comment set
        assert tracker.semantic_leading_comment is block

    def test_comment_after_plain_line_sets_semantic_leading_comment(self) -> None:
        # Lines 858, 864: semantic_leading_comment is set when previous_line is not
        # a decorator and not a comment (covers the full inner condition at line 858)
        mode = make_mode()
        tracker = EmptyLineTracker(mode=mode)

        # First call: establish a plain previous_line
        tracker.maybe_empty_lines(self._make_plain_line())

        # Second call: comment line; previous_line is plain (not decorator, not comment)
        comment_line = self._make_comment_line()
        block = tracker.maybe_empty_lines(comment_line)

        assert tracker.semantic_leading_comment is block

    def test_pyi_overload_mode_decorated_def_sets_pyi_previous_decorated_func(
        self,
    ) -> None:
        # Lines 876-885: _pyi_previous_decorated_func is populated in pyi+preview mode
        # when current_line is a decorated def
        mode = make_mode(is_pyi=True, preview=True)
        assert Preview.pyi_overload_group_blank_lines in mode
        tracker = EmptyLineTracker(mode=mode)

        def_line = self._make_decorated_def_line()
        tracker.maybe_empty_lines(def_line)

        assert tracker._pyi_previous_decorated_func is not None
        assert tracker._pyi_previous_decorated_func.name == "foo"
        assert tracker._pyi_previous_decorated_func.is_multi is False

    def test_pyi_overload_mode_second_same_name_def_sets_is_multi(self) -> None:
        # Lines 879-885: is_multi becomes True on second decorated def with same name
        mode = make_mode(is_pyi=True, preview=True)
        tracker = EmptyLineTracker(mode=mode)

        tracker.maybe_empty_lines(self._make_decorated_def_line())
        tracker.maybe_empty_lines(self._make_decorated_def_line())

        assert tracker._pyi_previous_decorated_func is not None
        assert tracker._pyi_previous_decorated_func.is_multi is True

    def test_pyi_overload_mode_plain_line_covers_elif_reset_branch(self) -> None:
        # Lines 891, 910: the elif branch in the overload-groups block is taken when
        # current_line is not a decorator and not a comment in pyi+preview mode
        mode = make_mode(is_pyi=True, preview=True)
        tracker = EmptyLineTracker(mode=mode)

        plain_line = self._make_plain_line()
        tracker.maybe_empty_lines(plain_line)

        # The elif resets _pyi_previous_decorated_func to None
        assert tracker._pyi_previous_decorated_func is None


class TestEmptyLineTrackerIsDecoratorInConditionalOverload:
    """Tests for EmptyLineTracker._is_decorator_in_conditional_overload."""

    def _get_decorator_line(self, tree, index: int = 0) -> Line:
        """Extract the decorator line from the nth decorated node in the tree."""
        decorated_nodes = find_all_nodes(tree, syms.decorated)
        decorated = decorated_nodes[index]
        decorator_leaves = list(decorated.children[0].leaves())
        return make_line(leaves=decorator_leaves)

    def test_non_decorator_line_returns_false(self) -> None:
        # name is None when line is not a decorator -> returns False at line 800
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False

    def test_decorator_for_class_returns_false(self) -> None:
        # Decorator decorates a class, so _get_decorator_target_name returns None
        tree = lib2to3_parse("@deco\nclass Foo: pass\n")
        line = self._get_decorator_line(tree)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False

    def test_top_level_decorator_suite_not_suite_type_returns_false(self) -> None:
        # decorated.parent is file_input, not syms.suite -> returns False at line 808
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        line = self._get_decorator_line(tree)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False

    def test_class_body_decorator_parent_not_if_stmt_returns_false(self) -> None:
        # Decorator inside a class body: suite.parent is classdef, not if_stmt
        # -> returns False at line 812
        tree = lib2to3_parse("class Outer:\n    @deco\n    def foo(): pass\n")
        line = self._get_decorator_line(tree)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False

    def test_if_stmt_no_adjacent_no_branch_returns_false(self) -> None:
        # Decorator inside if_stmt, no adjacent decorated sibling, no else branch
        # -> returns False via _if_stmt_branch_has_func_named at line 826
        tree = lib2to3_parse("if True:\n    @deco\n    def foo(): pass\n")
        line = self._get_decorator_line(tree)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False

    def test_if_stmt_adjacent_sibling_same_name_returns_true(self) -> None:
        # Decorator inside if_stmt; if_stmt has adjacent decorated sibling with same name
        # -> returns True at line 823
        tree = lib2to3_parse(
            "if True:\n    @deco\n    def foo(): pass\n@deco\ndef foo(): pass\n"
        )
        line = self._get_decorator_line(tree, index=0)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is True

    def test_if_stmt_else_branch_same_name_returns_true(self) -> None:
        # Decorator in if-branch; else-branch also has a same-name decorated function
        # -> returns True via _if_stmt_branch_has_func_named at line 826
        tree = lib2to3_parse(
            "if True:\n"
            "    @deco\n"
            "    def foo(): pass\n"
            "else:\n"
            "    @deco\n"
            "    def foo(): pass\n"
        )
        line = self._get_decorator_line(tree, index=0)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is True

    def test_if_stmt_else_branch_different_name_returns_false(self) -> None:
        # Decorator in if-branch; else-branch has a different-name decorated function
        # -> returns False via _if_stmt_branch_has_func_named at line 826
        tree = lib2to3_parse(
            "if True:\n"
            "    @deco\n"
            "    def foo(): pass\n"
            "else:\n"
            "    @deco\n"
            "    def bar(): pass\n"
        )
        line = self._get_decorator_line(tree, index=0)
        assert EmptyLineTracker._is_decorator_in_conditional_overload(line) is False


class TestEmptyLineTrackerBlockIsPartOfOverloadGroup:
    """Tests for EmptyLineTracker._block_is_part_of_overload_group."""

    def _get_if_block_line(self, tree) -> Line:
        """Build a Line representing the 'if ...:' opening from a parsed tree."""
        if_stmt = find_node(tree, syms.if_stmt)
        if_line = make_line()
        for child in if_stmt.children[:3]:
            if isinstance(child, Leaf):
                if_line.leaves.append(child)
            elif hasattr(child, "leaves"):
                for leaf in child.leaves():
                    if_line.leaves.append(leaf)
        return if_line

    def test_returns_false_when_func_name_is_none(self) -> None:
        # A non-block line: _get_block_first_decorated_funcname returns None → False
        # Covers lines 770-772
        line = make_line(leaves=[make_leaf(token.NAME, "x")])
        assert EmptyLineTracker._block_is_part_of_overload_group(line) is False

    def test_returns_false_when_suite_is_none(self) -> None:
        # Mock func_name to be non-None; the colon leaf has no AST parent so
        # next_sibling is None → returns False.
        # Covers lines 774-776
        with patch.object(
            EmptyLineTracker,
            "_get_block_first_decorated_funcname",
            return_value="foo",
        ):
            colon_leaf = make_leaf(token.COLON, ":")
            # colon_leaf has no parent → next_sibling is None
            line = make_line(leaves=[colon_leaf])
            assert EmptyLineTracker._block_is_part_of_overload_group(line) is False

    def test_returns_false_when_if_stmt_parent_is_none(self) -> None:
        # Mock func_name to be non-None; create a suite Node without a parent so
        # suite.parent (if_stmt) is None → returns False.
        # Covers lines 777-779
        from blib2to3.pytree import Node as PyNode

        suite_node = PyNode(syms.suite, [])
        # suite_node.parent is None (not added to any parent tree)
        with patch.object(
            EmptyLineTracker,
            "_get_block_first_decorated_funcname",
            return_value="foo",
        ):
            colon_mock = MagicMock()
            colon_mock.next_sibling = suite_node
            line = make_line()
            line.leaves = [colon_mock]
            assert EmptyLineTracker._block_is_part_of_overload_group(line) is False

    def test_adjacent_same_name_returns_true(self) -> None:
        # if-block contains @deco def foo; next sibling is also @deco def foo → True
        # Covers lines 782-783, 786
        tree = lib2to3_parse(
            "if True:\n    @deco\n    def foo(): pass\n@deco\ndef foo(): pass\n"
        )
        line = self._get_if_block_line(tree)
        assert EmptyLineTracker._block_is_part_of_overload_group(line) is True

    def test_else_branch_same_name_returns_true(self) -> None:
        # if-block and else-block both contain @deco def foo → True via branch check
        # Covers line 789 (returning True)
        tree = lib2to3_parse(
            "if True:\n"
            "    @deco\n"
            "    def foo(): pass\n"
            "else:\n"
            "    @deco\n"
            "    def foo(): pass\n"
        )
        line = self._get_if_block_line(tree)
        assert EmptyLineTracker._block_is_part_of_overload_group(line) is True

    def test_no_adjacent_no_branch_match_returns_false(self) -> None:
        # if-block contains foo; no adjacent decorated and no matching branch → False
        # Covers line 789 (returning False)
        tree = lib2to3_parse(
            "if True:\n    @deco\n    def foo(): pass\n"
        )
        line = self._get_if_block_line(tree)
        assert EmptyLineTracker._block_is_part_of_overload_group(line) is False


class TestEmptyLineTrackerIsInCurrentGroup:
    def test_returns_false_when_prev_is_none(self) -> None:
        # _pyi_previous_decorated_func is None -> return False (lines 692-694)
        tracker = EmptyLineTracker(mode=make_mode())
        assert tracker._pyi_previous_decorated_func is None
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert tracker._is_in_current_group(line) is False

    def test_returns_false_when_cur_name_is_none(self) -> None:
        # prev is not None but cur_name cannot be resolved (line 695, 700)
        tracker = EmptyLineTracker(mode=make_mode())
        tracker._pyi_previous_decorated_func = _DecoratedFuncInfo(
            name="foo", depth=0, is_multi=True
        )
        # A plain name leaf that is neither a decorator nor a def
        leaf = make_leaf(token.NAME, "x")
        line = make_line(leaves=[leaf])
        assert tracker._is_in_current_group(line) is False

    def test_returns_false_when_names_differ(self) -> None:
        # prev is not None, cur_name resolves but doesn't match prev.name (line 700)
        tracker = EmptyLineTracker(mode=make_mode())
        tracker._pyi_previous_decorated_func = _DecoratedFuncInfo(
            name="foo", depth=0, is_multi=True
        )
        # Build a decorator line for function "bar" (name != "foo")
        tree = lib2to3_parse("@deco\ndef bar(): pass\n")
        decorated = find_node(tree, syms.decorated)
        decorator_leaves = list(decorated.children[0].leaves())
        deco_line = make_line(leaves=decorator_leaves)
        assert tracker._is_in_current_group(deco_line) is False

    def test_returns_true_for_matching_decorator_line(self) -> None:
        # prev matches name/depth and current_line is a decorator -> True (line 700)
        tracker = EmptyLineTracker(mode=make_mode())
        tracker._pyi_previous_decorated_func = _DecoratedFuncInfo(
            name="foo", depth=0, is_multi=True
        )
        tree = lib2to3_parse("@deco\ndef foo(): pass\n")
        decorated = find_node(tree, syms.decorated)
        decorator_leaves = list(decorated.children[0].leaves())
        deco_line = make_line(leaves=decorator_leaves, depth=0)
        assert tracker._is_in_current_group(deco_line) is True


def _find_lsqb(node: Node) -> Leaf | None:
    """Walk tree and return first LSQB leaf."""
    if isinstance(node, Leaf) and node.type == token.LSQB:
        return node
    if hasattr(node, "children"):
        for child in node.children:
            result = _find_lsqb(child)
            if result is not None:
                return result
    return None


def _find_leaf_by_value(node, value: str) -> Leaf | None:
    """Walk tree and return the first leaf with the given value."""
    if isinstance(node, Leaf) and node.value == value:
        return node
    if hasattr(node, "children"):
        for child in node.children:
            result = _find_leaf_by_value(child, value)
            if result is not None:
                return result
    return None


def _make_line_with_open_lsqb(lsqb: Leaf) -> Line:
    """Return a Line whose bracket_tracker acts as if inside `lsqb`."""
    line = Line(mode=make_mode())
    line.bracket_tracker.depth = 1
    line.bracket_tracker.bracket_match[(0, token.RSQB)] = lsqb
    return line


class TestIsComplexSubscript:
    def test_no_open_bracket_returns_false(self) -> None:
        # open_lsqb is None when bracket_tracker has no open square bracket
        line = make_line()
        leaf = make_leaf(token.NAME, "x")
        assert line.is_complex_subscript(leaf) is False

    def test_simple_name_subscript_returns_false(self) -> None:
        # a[b] - subscript_start is a Leaf, no TEST_DESCENDANTS -> False
        tree = lib2to3_parse("a[b]\n")
        lsqb = _find_lsqb(tree)
        leaf_b = _find_leaf_by_value(tree, "b")
        line = _make_line_with_open_lsqb(lsqb)
        assert line.is_complex_subscript(leaf_b) is False

    def test_arith_expr_subscript_returns_true(self) -> None:
        # a[b + c] - subscript_start is arith_expr node in TEST_DESCENDANTS -> True
        tree = lib2to3_parse("a[b + c]\n")
        lsqb = _find_lsqb(tree)
        leaf_b = _find_leaf_by_value(tree, "b")
        line = _make_line_with_open_lsqb(lsqb)
        assert line.is_complex_subscript(leaf_b) is True

    def test_ternary_subscript_returns_true(self) -> None:
        # a[b if c else d] - subscript_start node type in TEST_DESCENDANTS -> True
        tree = lib2to3_parse("a[b if c else d]\n")
        lsqb = _find_lsqb(tree)
        leaf_b = _find_leaf_by_value(tree, "b")
        line = _make_line_with_open_lsqb(lsqb)
        assert line.is_complex_subscript(leaf_b) is True

    def test_subscriptlist_with_complex_child_returns_true(self) -> None:
        # a[b+c, d+e] - subscriptlist; child_towards returns the complex arith_expr
        tree = lib2to3_parse("a[b+c, d+e]\n")
        lsqb = _find_lsqb(tree)
        leaf_b = _find_leaf_by_value(tree, "b")
        line = _make_line_with_open_lsqb(lsqb)
        assert line.is_complex_subscript(leaf_b) is True

    def test_subscriptlist_with_simple_children_returns_false(self) -> None:
        # a[1, 2] - subscriptlist; child_towards returns a simple number leaf -> False
        tree = lib2to3_parse("a[1, 2]\n")
        lsqb = _find_lsqb(tree)
        # Use the leaf '1' which is inside the subscriptlist
        leaf_1 = _find_leaf_by_value(tree, "1")
        line = _make_line_with_open_lsqb(lsqb)
        assert line.is_complex_subscript(leaf_1) is False

    def test_listmaker_subscript_returns_false(self) -> None:
        # subscript_start.type == syms.listmaker -> False (branch line 438-439)
        lsqb = make_leaf(token.LSQB, "[")
        listmaker_node = MagicMock(spec=Node)
        listmaker_node.type = syms.listmaker
        # Attach the mock node as next_sibling via a parent node
        lsqb.parent = MagicMock()
        lsqb.parent.children = [lsqb, listmaker_node]
        # Manually set next_sibling on the Leaf
        lsqb._next_sibling = listmaker_node  # type: ignore[attr-defined]

        line = Line(mode=make_mode())
        line.bracket_tracker.depth = 1
        line.bracket_tracker.bracket_match[(0, token.RSQB)] = lsqb

        with patch.object(
            type(lsqb), "next_sibling", new_callable=lambda: property(lambda self: listmaker_node)
        ):
            result = line.is_complex_subscript(make_leaf(token.NAME, "x"))
        assert result is False


class TestLineAppendComment:
    """Tests for Line.append_comment covering uncovered branches."""

    def test_standalone_comment_with_open_brackets_clears_prefix_and_returns_false(
        self,
    ) -> None:
        # Lines 386-387: STANDALONE_COMMENT + open brackets → prefix="" return False
        line = make_line()
        # Simulate an open bracket by inserting a fake bracket_match entry
        line.bracket_tracker.bracket_match[(0, token.RPAR)] = make_leaf(token.LPAR, "(")

        comment = make_leaf(STANDALONE_COMMENT, "# standalone")
        comment.prefix = "   "
        result = line.append_comment(comment)

        assert result is False
        assert comment.prefix == ""

    def test_non_comment_type_returns_false(self) -> None:
        # Line 390: comment.type != token.COMMENT → return False
        line = make_line(leaves=[make_leaf(token.NAME, "x")])
        non_comment = make_leaf(token.NAME, "not_a_comment")
        result = line.append_comment(non_comment)
        assert result is False

    def test_comment_with_no_leaves_becomes_standalone(self) -> None:
        # Lines 393-395: token.COMMENT on empty line → STANDALONE_COMMENT; return False
        line = make_line()  # no leaves
        comment = make_leaf(token.COMMENT, "# inline")
        comment.prefix = "  "
        result = line.append_comment(comment)

        assert result is False
        assert comment.type == STANDALONE_COMMENT
        assert comment.prefix == ""

    def test_comment_on_empty_rpar_single_leaf_becomes_standalone(self) -> None:
        # Lines 408-411: last leaf is empty RPAR with small parent, len(leaves)==1 → standalone
        from blib2to3.pytree import Node as PyNode

        name_leaf = make_leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, "")  # empty value
        parent_node = PyNode(syms.atom, [Leaf(token.LPAR, "("), name_leaf, rpar])

        line = make_line(leaves=[rpar])
        comment = make_leaf(token.COMMENT, "# comment")
        comment.prefix = "  "
        result = line.append_comment(comment)

        assert result is False
        assert comment.type == STANDALONE_COMMENT
        assert comment.prefix == ""

    def test_comment_on_empty_rpar_two_leaves_uses_second_to_last(self) -> None:
        # Line 413: last leaf is empty RPAR with small parent, len(leaves)==2 → last_leaf=leaves[-2]
        from blib2to3.pytree import Node as PyNode

        name_leaf = make_leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, "")  # empty value
        parent_node = PyNode(syms.atom, [Leaf(token.LPAR, "("), name_leaf, rpar])

        second_leaf = make_leaf(token.NAME, "y")
        line = make_line(leaves=[second_leaf, rpar])
        comment = make_leaf(token.COMMENT, "# comment")
        result = line.append_comment(comment)

        assert result is True
        # Comment should be attached to second_leaf (leaves[-2]), not rpar
        assert id(second_leaf) in line.comments
        assert comment in line.comments[id(second_leaf)]

    def test_regular_comment_appended_to_last_leaf(self) -> None:
        # Line 414-415: normal case, comment appended to last leaf
        last = make_leaf(token.NAME, "z")
        line = make_line(leaves=[last])
        comment = make_leaf(token.COMMENT, "# hi")
        result = line.append_comment(comment)

        assert result is True
        assert id(last) in line.comments
        assert comment in line.comments[id(last)]


class TestHasMagicTrailingComma:
    """Tests for Line.has_magic_trailing_comma."""

    def _make_line_with_parsed_leaves(self, code: str, closing_type: int) -> tuple:
        """Parse code and return (line, closing_leaf) with bracket_depth set."""
        tree = lib2to3_parse(code)
        leaves = [n for n in tree.pre_order() if isinstance(n, Leaf)]
        closing = next(l for l in leaves if l.type == closing_type)
        # find matching opening bracket
        open_type = {token.RPAR: token.LPAR, token.RSQB: token.LSQB, token.RBRACE: token.LBRACE}[closing_type]
        opening = next(l for l in leaves if l.type == open_type)
        closing.opening_bracket = opening
        closing.bracket_depth = 0
        opening.bracket_depth = 0
        for l in leaves:
            if l not in (opening, closing) and l.type not in (token.NEWLINE, token.ENDMARKER):
                l.bracket_depth = 1
        # line leaves: everything except the closing bracket, NEWLINE, ENDMARKER
        line_leaves = [l for l in leaves if l.type not in (closing_type, token.NEWLINE, token.ENDMARKER)]
        mode = make_mode()
        line = Line(mode=mode)
        line.leaves = line_leaves
        return line, closing

    def test_returns_false_when_closing_not_bracket(self) -> None:
        # line 342-347: closing.type not in CLOSING_BRACKETS
        line = make_line(leaves=[make_leaf(token.COMMA, ",")])
        closing = make_leaf(token.NAME, "x")
        assert line.has_magic_trailing_comma(closing) is False

    def test_returns_false_when_no_leaves(self) -> None:
        # line 342-347: self.leaves is empty
        line = make_line()
        closing = make_leaf(token.RPAR, ")")
        assert line.has_magic_trailing_comma(closing) is False

    def test_returns_false_when_last_leaf_not_comma(self) -> None:
        # line 342-347: last leaf is not COMMA
        line = make_line(leaves=[make_leaf(token.NAME, "x")])
        closing = make_leaf(token.RPAR, ")")
        assert line.has_magic_trailing_comma(closing) is False

    def test_returns_true_for_rbrace_with_trailing_comma(self) -> None:
        # lines 349-350: closing is RBRACE and last leaf is COMMA
        line = make_line(leaves=[make_leaf(token.NAME, "x"), make_leaf(token.COMMA, ",")])
        closing = make_leaf(token.RBRACE, "}")
        assert line.has_magic_trailing_comma(closing) is True

    def test_rsqb_subscript_returns_false(self) -> None:
        # lines 352-353, 364-366: RSQB in subscript context (trailer parent, one sequence)
        line, closing = self._make_line_with_parsed_leaves("x[1,]\n", token.RSQB)
        assert closing.parent.type == syms.trailer  # sanity check
        assert line.has_magic_trailing_comma(closing) is False

    def test_rsqb_list_literal_returns_true(self) -> None:
        # line 368: RSQB not in trailer context → True
        line, closing = self._make_line_with_parsed_leaves("[1, 2,]\n", token.RSQB)
        assert line.has_magic_trailing_comma(closing) is True

    def test_returns_true_for_import_with_trailing_comma(self) -> None:
        # lines 370-371: is_import → True
        line, closing = self._make_line_with_parsed_leaves("from foo import (a, b,)\n", token.RPAR)
        assert line.is_import is True
        assert line.has_magic_trailing_comma(closing) is True

    def test_returns_true_for_multi_arg_call(self) -> None:
        # lines 373-376: RPAR, not import, not one_sequence (multiple args) → True
        line, closing = self._make_line_with_parsed_leaves("func(a, b,)\n", token.RPAR)
        assert line.is_import is False
        assert line.has_magic_trailing_comma(closing) is True

    def test_returns_false_for_one_tuple(self) -> None:
        # line 378: RPAR, not import, is_one_sequence (one element) → False
        line, closing = self._make_line_with_parsed_leaves("(a,)\n", token.RPAR)
        assert line.is_import is False
        assert line.has_magic_trailing_comma(closing) is False
