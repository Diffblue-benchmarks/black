"""Tests for black.trans module."""
from typing import Literal

import pytest

from black import lib2to3_parse
from black.linegen import LineGenerator
from black.mode import Mode
from black.rusty import Err
from black.trans import (
    CannotTransform,
    CustomSplit,
    CustomSplitMapMixin,
    StringMerger,
    TErr,
    _toggle_fexpr_quotes,
    fstring_contains_expr,
    handle_is_simple_look_up_prev,
    handle_is_simple_lookup_forward,
    hug_power_op,
    insert_str_child_factory,
    is_expression_chained,
    is_valid_index_factory,
    iter_fexpr_spans,
)
from blib2to3.pgen2 import token
from blib2to3.pytree import Leaf, Node


def make_line(src: str) -> "object":
    """Parse a source string and return the first generated Line."""
    mode = Mode()
    tree = lib2to3_parse(src)
    lg = LineGenerator(mode=mode, features=[])
    lines = list(lg.visit(tree))
    return lines[0]


class TestTErr:
    def test_terr_returns_err_instance(self) -> None:
        result = TErr("some error")
        assert isinstance(result, Err)

    def test_terr_wraps_cannot_transform(self) -> None:
        result = TErr("some error")
        inner = result.err()
        assert isinstance(inner, CannotTransform)

    def test_terr_message_preserved(self) -> None:
        msg = "transformation not possible"
        result = TErr(msg)
        assert str(result.err()) == msg

    def test_terr_empty_message(self) -> None:
        result = TErr("")
        assert isinstance(result.err(), CannotTransform)


class TestIsExpressionChained:
    def test_single_leaf_returns_true(self) -> None:
        leaf = Leaf(token.NAME, "x")
        assert is_expression_chained([leaf]) is True

    def test_name_followed_by_dot_returns_true(self) -> None:
        name = Leaf(token.NAME, "x")
        dot = Leaf(token.DOT, ".")
        assert is_expression_chained([name, dot]) is True

    def test_name_followed_by_name_returns_false(self) -> None:
        name1 = Leaf(token.NAME, "x")
        name2 = Leaf(token.NAME, "y")
        assert is_expression_chained([name1, name2]) is False

    def test_rpar_followed_by_rpar_returns_true(self) -> None:
        rpar1 = Leaf(token.RPAR, ")")
        rpar2 = Leaf(token.RPAR, ")")
        assert is_expression_chained([rpar1, rpar2]) is True

    def test_rpar_followed_by_rsqb_returns_true(self) -> None:
        rpar = Leaf(token.RPAR, ")")
        rsqb = Leaf(token.RSQB, "]")
        assert is_expression_chained([rpar, rsqb]) is True

    def test_rpar_followed_by_name_returns_false(self) -> None:
        rpar = Leaf(token.RPAR, ")")
        name = Leaf(token.NAME, "x")
        assert is_expression_chained([rpar, name]) is False

    def test_lpar_followed_by_name_returns_true(self) -> None:
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        assert is_expression_chained([lpar, name]) is True

    def test_lpar_followed_by_lpar_returns_true(self) -> None:
        lpar1 = Leaf(token.LPAR, "(")
        lpar2 = Leaf(token.LPAR, "(")
        assert is_expression_chained([lpar1, lpar2]) is True

    def test_lpar_followed_by_lsqb_returns_true(self) -> None:
        lpar = Leaf(token.LPAR, "(")
        lsqb = Leaf(token.LSQB, "[")
        assert is_expression_chained([lpar, lsqb]) is True

    def test_lpar_followed_by_rpar_returns_false(self) -> None:
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        assert is_expression_chained([lpar, rpar]) is False

    def test_number_followed_by_dot_returns_false(self) -> None:
        num = Leaf(token.NUMBER, "42")
        dot = Leaf(token.DOT, ".")
        assert is_expression_chained([num, dot]) is False


class TestIterFexprSpans:
    def test_no_expressions_yields_nothing(self) -> None:
        assert list(iter_fexpr_spans("hello world")) == []

    def test_single_expression(self) -> None:
        spans = list(iter_fexpr_spans("hello {world}"))
        assert spans == [(6, 13)]

    def test_multiple_expressions(self) -> None:
        spans = list(iter_fexpr_spans("hello {a} and {b}"))
        assert spans == [(6, 9), (14, 17)]

    def test_escaped_braces_ignored(self) -> None:
        spans = list(iter_fexpr_spans("hello {{escaped}}"))
        assert spans == []

    def test_empty_string(self) -> None:
        assert list(iter_fexpr_spans("")) == []

    def test_nested_expressions(self) -> None:
        spans = list(iter_fexpr_spans("{x:{y}}"))
        # {x:{y}} — the outer brace starts at 0, inner at 3
        # Outer doesn't close until the final }
        assert len(spans) >= 1

    def test_unmatched_closing_brace_ignored(self) -> None:
        # Unmatched } just gets skipped
        spans = list(iter_fexpr_spans("hello }"))
        assert spans == []

    def test_expression_with_string_inside(self) -> None:
        spans = list(iter_fexpr_spans('{x["key"]}'))
        assert spans == [(0, 10)]


class TestFstringContainsExpr:
    def test_with_expression_returns_true(self) -> None:
        assert fstring_contains_expr("hello {world}") is True

    def test_without_expression_returns_false(self) -> None:
        assert fstring_contains_expr("hello world") is False

    def test_empty_string_returns_false(self) -> None:
        assert fstring_contains_expr("") is False

    def test_escaped_braces_returns_false(self) -> None:
        assert fstring_contains_expr("{{not an expr}}") is False


class TestToggleFexprQuotes:
    def test_replaces_double_with_single_in_expression(self) -> None:
        s = 'prefix {x == "y"} suffix'
        result = _toggle_fexpr_quotes(s, '"')
        assert result == "prefix {x == 'y'} suffix"

    def test_replaces_single_with_double_in_expression(self) -> None:
        s = "prefix {x == 'y'} suffix"
        result = _toggle_fexpr_quotes(s, "'")
        assert result == 'prefix {x == "y"} suffix'

    def test_no_expression_returns_unchanged(self) -> None:
        s = "hello world"
        result = _toggle_fexpr_quotes(s, '"')
        assert result == s

    def test_multiple_expressions_all_toggled(self) -> None:
        s = '{x == "a"} and {y == "b"}'
        result = _toggle_fexpr_quotes(s, '"')
        assert result == "{x == 'a'} and {y == 'b'}"

    def test_outside_expression_not_changed(self) -> None:
        # Quotes outside expressions should not be changed
        s = '"outside" {x == "inside"}'
        result = _toggle_fexpr_quotes(s, '"')
        assert '"outside"' in result
        assert "'inside'" in result


class TestIsValidIndexFactory:
    def test_valid_index_zero(self) -> None:
        is_valid = is_valid_index_factory([1, 2, 3])
        assert is_valid(0) is True

    def test_valid_index_last(self) -> None:
        is_valid = is_valid_index_factory([1, 2, 3])
        assert is_valid(2) is True

    def test_invalid_index_out_of_bounds(self) -> None:
        is_valid = is_valid_index_factory([1, 2, 3])
        assert is_valid(3) is False

    def test_invalid_index_negative(self) -> None:
        is_valid = is_valid_index_factory([1, 2, 3])
        assert is_valid(-1) is False

    def test_empty_sequence_all_invalid(self) -> None:
        is_valid = is_valid_index_factory([])
        assert is_valid(0) is False

    def test_single_element_sequence(self) -> None:
        is_valid = is_valid_index_factory(["only"])
        assert is_valid(0) is True
        assert is_valid(1) is False

    def test_works_with_string_sequence(self) -> None:
        is_valid = is_valid_index_factory("abc")
        assert is_valid(0) is True
        assert is_valid(2) is True
        assert is_valid(3) is False


class TestCustomSplitMapMixin:
    @pytest.fixture
    def merger(self) -> StringMerger:
        return StringMerger(line_length=88, normalize_strings=True)

    def test_get_key_returns_tuple(self, merger: StringMerger) -> None:
        key = StringMerger._get_key("hello")
        assert isinstance(key, tuple)
        assert len(key) == 2

    def test_get_key_second_element_is_string(self, merger: StringMerger) -> None:
        key = StringMerger._get_key("hello")
        assert key[1] == "hello"

    def test_has_custom_splits_false_initially(self, merger: StringMerger) -> None:
        assert merger.has_custom_splits("test") is False

    def test_add_then_has_custom_splits(self, merger: StringMerger) -> None:
        s = "test string"
        merger.add_custom_splits(s, [CustomSplit(False, 4)])
        assert merger.has_custom_splits(s) is True

    def test_pop_returns_splits(self, merger: StringMerger) -> None:
        s = "test string"
        splits = [CustomSplit(False, 4), CustomSplit(True, 7)]
        merger.add_custom_splits(s, splits)
        popped = merger.pop_custom_splits(s)
        assert len(popped) == 2
        assert popped[0].has_prefix is False
        assert popped[0].break_idx == 4
        assert popped[1].has_prefix is True
        assert popped[1].break_idx == 7

    def test_pop_removes_splits(self, merger: StringMerger) -> None:
        s = "test string"
        merger.add_custom_splits(s, [CustomSplit(False, 4)])
        merger.pop_custom_splits(s)
        assert merger.has_custom_splits(s) is False

    def test_pop_empty_returns_empty_list(self, merger: StringMerger) -> None:
        result = merger.pop_custom_splits("nonexistent")
        assert result == []

    def test_add_custom_splits_with_empty_iterable(
        self, merger: StringMerger
    ) -> None:
        s = "test"
        merger.add_custom_splits(s, [])
        # Key is added but empty tuple maps to has_custom_splits returning False
        # since defaultdict(tuple) returns empty tuple for missing keys,
        # and the key will be in the map with empty tuple
        popped = merger.pop_custom_splits(s)
        assert popped == []


class TestHugPowerOp:
    def test_raises_when_no_doublestar(self) -> None:
        line = make_line("x + y\n")
        with pytest.raises(CannotTransform, match="No doublestar token"):
            list(hug_power_op(line, [], Mode()))

    def test_simple_name_power_number_is_hugged(self) -> None:
        line = make_line("x ** 2\n")
        mode = Mode()
        result = list(hug_power_op(line, [], mode))
        assert len(result) == 1
        leaves = result[0].leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        # Both sides should have no space (prefix = "")
        assert leaves[ds_idx].prefix == ""
        assert leaves[ds_idx + 1].prefix == ""

    def test_name_power_name_is_hugged(self) -> None:
        line = make_line("x ** y\n")
        mode = Mode()
        result = list(hug_power_op(line, [], mode))
        leaves = result[0].leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        assert leaves[ds_idx].prefix == ""
        assert leaves[ds_idx + 1].prefix == ""

    def test_call_power_number_not_hugged(self) -> None:
        # foo() ** 2 should not be hugged (not a simple lookup)
        line = make_line("foo() ** 2\n")
        mode = Mode()
        result = list(hug_power_op(line, [], mode))
        leaves = result[0].leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        # The doublestar should retain its space prefix (not hugged)
        assert leaves[ds_idx].prefix == " "

    def test_dotted_lookup_power_number_is_hugged(self) -> None:
        line = make_line("foo.bar ** 2\n")
        mode = Mode()
        result = list(hug_power_op(line, [], mode))
        leaves = result[0].leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        assert leaves[ds_idx].prefix == ""
        assert leaves[ds_idx + 1].prefix == ""

    def test_subscript_power_not_hugged(self) -> None:
        # x ** y[0] should not be hugged since right side has LSQB
        line = make_line("x ** y[0]\n")
        mode = Mode()
        result = list(hug_power_op(line, [], mode))
        leaves = result[0].leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        # should_hug is False (right side is not simple), so ** keeps original prefix
        assert leaves[ds_idx].prefix == " "


class TestHandleIsSimpleLookUpPrev:
    def test_simple_name_returns_true(self) -> None:
        line = make_line("x ** 2\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_look_up_prev(
            line, ds_idx - 1, {token.RPAR, token.RSQB}
        )
        assert result is True

    def test_function_call_returns_false(self) -> None:
        line = make_line("foo() ** 2\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_look_up_prev(
            line, ds_idx - 1, {token.RPAR, token.RSQB}
        )
        assert result is False

    def test_dotted_name_returns_true(self) -> None:
        line = make_line("foo.bar ** 2\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_look_up_prev(
            line, ds_idx - 1, {token.RPAR, token.RSQB}
        )
        assert result is True


class TestHandleIsSimpleLookupForward:
    def test_simple_name_returns_true(self) -> None:
        line = make_line("x ** y\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_lookup_forward(
            line, ds_idx + 1, {token.LPAR, token.LSQB}
        )
        assert result is True

    def test_number_returns_true(self) -> None:
        line = make_line("x ** 2\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_lookup_forward(
            line, ds_idx + 1, {token.LPAR, token.LSQB}
        )
        assert result is True

    def test_subscript_returns_false(self) -> None:
        line = make_line("x ** y[0]\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_lookup_forward(
            line, ds_idx + 1, {token.LPAR, token.LSQB}
        )
        assert result is False

    def test_call_returns_false(self) -> None:
        line = make_line("x ** foo()\n")
        leaves = line.leaves
        ds_idx = next(i for i, l in enumerate(leaves) if l.type == token.DOUBLESTAR)
        result = handle_is_simple_lookup_forward(
            line, ds_idx + 1, {token.LPAR, token.LSQB}
        )
        assert result is False


class TestInsertStrChildFactory:
    def test_inserts_leaves_at_correct_position(self) -> None:
        node = Node(264, [])
        string_leaf = Leaf(token.STRING, '"foo"')
        node.append_child(string_leaf)

        insert_str_child = insert_str_child_factory(string_leaf)

        lpar = Leaf(token.LPAR, "(")
        insert_str_child(lpar)

        bar = Leaf(token.STRING, '"bar"')
        insert_str_child(bar)

        rpar = Leaf(token.RPAR, ")")
        insert_str_child(rpar)

        assert len(node.children) == 3
        assert node.children[0].type == token.LPAR
        assert node.children[1].type == token.STRING
        assert node.children[2].type == token.RPAR

    def test_original_leaf_is_orphaned(self) -> None:
        node = Node(264, [])
        string_leaf = Leaf(token.STRING, '"foo"')
        node.append_child(string_leaf)

        insert_str_child_factory(string_leaf)

        assert string_leaf.parent is None

    def test_children_inserted_in_order(self) -> None:
        node = Node(264, [])
        string_leaf = Leaf(token.STRING, '"original"')
        node.append_child(string_leaf)

        factory = insert_str_child_factory(string_leaf)

        for i in range(3):
            factory(Leaf(token.NAME, f"leaf{i}"))

        assert len(node.children) == 3
        assert node.children[0].value == "leaf0"
        assert node.children[1].value == "leaf1"
        assert node.children[2].value == "leaf2"
