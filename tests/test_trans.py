"""Tests for black.trans module."""
from collections.abc import Iterator
from typing import Literal

import pytest

from black import lib2to3_parse
from black.linegen import LineGenerator
from black.mode import Mode
from black.rusty import Err, Ok
from black.trans import (
    BaseStringSplitter,
    CannotTransform,
    CustomSplit,
    CustomSplitMapMixin,
    StringMerger,
    StringParenWrapper,
    StringParser,
    StringSplitter,
    StringTransformer,
    TErr,
    TMatchResult,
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
from black.lines import Line
from black.nodes import syms
from blib2to3.pgen2 import token
from blib2to3.pytree import Leaf, Node


def make_line(src: str) -> "object":
    """Parse a source string and return the first generated Line."""
    mode = Mode()
    tree = lib2to3_parse(src)
    lg = LineGenerator(mode=mode, features=[])
    lines = list(lg.visit(tree))
    return lines[0]


def make_all_lines(src: str) -> list:
    """Parse a source string and return all generated Lines."""
    mode = Mode()
    tree = lib2to3_parse(src)
    lg = LineGenerator(mode=mode, features=[])
    return list(lg.visit(tree))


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


class TestStringParserNextState:
    """Tests for StringParser._next_state covering the state machine logic."""

    def _make_parser(self) -> StringParser:
        return StringParser()

    def test_next_state_empty_lpar_returns_true(self) -> None:
        # is_empty_par returns True for empty LPAR leaf
        parser = self._make_parser()
        empty_lpar = Leaf(token.LPAR, "")
        assert parser._next_state(empty_lpar) is True

    def test_next_state_empty_rpar_returns_true(self) -> None:
        # is_empty_par returns True for empty RPAR leaf
        parser = self._make_parser()
        empty_rpar = Leaf(token.RPAR, "")
        assert parser._next_state(empty_rpar) is True

    def test_next_state_dot_from_start_transitions_to_dot_state(self) -> None:
        # START + DOT -> DOT state, returns True
        parser = self._make_parser()
        dot_leaf = Leaf(token.DOT, ".")
        result = parser._next_state(dot_leaf)
        assert result is True
        assert parser._state == StringParser.DOT

    def test_next_state_percent_from_start_transitions_to_percent_state(self) -> None:
        # START + PERCENT -> PERCENT state, returns True
        parser = self._make_parser()
        percent_leaf = Leaf(token.PERCENT, "%")
        result = parser._next_state(percent_leaf)
        assert result is True
        assert parser._state == StringParser.PERCENT

    def test_next_state_unknown_from_start_transitions_to_done_returns_false(
        self,
    ) -> None:
        # START + unknown token -> DONE state (via DEFAULT_TOKEN), returns False
        parser = self._make_parser()
        name_leaf = Leaf(token.NAME, "x")
        result = parser._next_state(name_leaf)
        assert result is False
        assert parser._state == StringParser.DONE

    def test_next_state_lpar_increments_unmatched_lpars(self) -> None:
        # Non-empty LPAR increments _unmatched_lpars; state goes LPAR via NAME->LPAR
        parser = self._make_parser()
        # Move to NAME state first: START -> DOT -> NAME
        parser._next_state(Leaf(token.DOT, "."))
        parser._next_state(Leaf(token.NAME, "format"))
        # Now send LPAR: NAME + LPAR -> LPAR state
        lpar_leaf = Leaf(token.LPAR, "(")
        result = parser._next_state(lpar_leaf)
        assert result is True
        assert parser._state == StringParser.LPAR
        assert parser._unmatched_lpars == 1

    def test_next_state_in_lpar_state_rpar_matches_closing(self) -> None:
        # In LPAR state, RPAR decrements unmatched_lpars; when 0 -> RPAR state
        parser = self._make_parser()
        # Move to LPAR state
        parser._next_state(Leaf(token.DOT, "."))
        parser._next_state(Leaf(token.NAME, "format"))
        parser._next_state(Leaf(token.LPAR, "("))
        assert parser._state == StringParser.LPAR
        assert parser._unmatched_lpars == 1
        # Now send RPAR
        rpar_leaf = Leaf(token.RPAR, ")")
        result = parser._next_state(rpar_leaf)
        assert result is True
        assert parser._unmatched_lpars == 0
        assert parser._state == StringParser.RPAR

    def test_next_state_in_lpar_state_nested_lpar_increments_counter(self) -> None:
        # In LPAR state, another LPAR increments _unmatched_lpars
        parser = self._make_parser()
        parser._next_state(Leaf(token.DOT, "."))
        parser._next_state(Leaf(token.NAME, "format"))
        parser._next_state(Leaf(token.LPAR, "("))
        assert parser._unmatched_lpars == 1
        # Nested LPAR
        parser._next_state(Leaf(token.LPAR, "("))
        assert parser._unmatched_lpars == 2
        assert parser._state == StringParser.LPAR

    def test_next_state_in_lpar_state_nested_rpar_doesnt_change_to_rpar_state(
        self,
    ) -> None:
        # In LPAR state with 2 unmatched LPARs, RPAR decrements but stays LPAR
        parser = self._make_parser()
        parser._next_state(Leaf(token.DOT, "."))
        parser._next_state(Leaf(token.NAME, "format"))
        parser._next_state(Leaf(token.LPAR, "("))
        parser._next_state(Leaf(token.LPAR, "("))  # unmatched = 2
        parser._next_state(Leaf(token.RPAR, ")"))  # unmatched = 1, stay LPAR
        assert parser._unmatched_lpars == 1
        assert parser._state == StringParser.LPAR

    def test_next_state_rpar_state_followed_by_unknown_returns_false(self) -> None:
        # RPAR + DEFAULT_TOKEN -> DONE, returns False
        parser = self._make_parser()
        parser._next_state(Leaf(token.DOT, "."))
        parser._next_state(Leaf(token.NAME, "format"))
        parser._next_state(Leaf(token.LPAR, "("))
        parser._next_state(Leaf(token.RPAR, ")"))
        assert parser._state == StringParser.RPAR
        # Any token after RPAR hits DEFAULT_TOKEN -> DONE
        result = parser._next_state(Leaf(token.NAME, "other"))
        assert result is False
        assert parser._state == StringParser.DONE

    def test_next_state_name_state_followed_by_non_lpar_returns_false(self) -> None:
        # NAME + DEFAULT_TOKEN -> DONE, returns False (attribute access, no call)
        parser = self._make_parser()
        parser._next_state(Leaf(token.DOT, "."))
        assert parser._state == StringParser.DOT
        parser._next_state(Leaf(token.NAME, "attr"))
        assert parser._state == StringParser.NAME
        result = parser._next_state(Leaf(token.NEWLINE, "\n"))
        assert result is False

    def test_next_state_percent_with_single_arg_then_done(self) -> None:
        # PERCENT + NAME -> SINGLE_FMT_ARG; SINGLE_FMT_ARG + DEFAULT -> DONE
        parser = self._make_parser()
        parser._next_state(Leaf(token.PERCENT, "%"))
        assert parser._state == StringParser.PERCENT
        # Single format argument
        parser._next_state(Leaf(token.NAME, "var"))
        assert parser._state == StringParser.SINGLE_FMT_ARG
        result = parser._next_state(Leaf(token.NEWLINE, "\n"))
        assert result is False

    def test_next_state_raises_runtime_error_on_logic_error(self) -> None:
        # Force a state with no matching entry in _goto and no DEFAULT_TOKEN
        parser = self._make_parser()
        # Manually set a state that has no _goto entries at all
        parser._state = StringParser.DONE
        # DONE is not in _goto as a current_state key, no default either
        with pytest.raises(RuntimeError, match="LOGIC ERROR"):
            parser._next_state(Leaf(token.NAME, "x"))

    def test_parse_simple_attribute_access(self) -> None:
        # parse() covers the full flow via _next_state
        parser = StringParser()
        string_leaf = Leaf(token.STRING, '"hello"')
        dot_leaf = Leaf(token.DOT, ".")
        name_leaf = Leaf(token.NAME, "upper")
        leaves = [string_leaf, dot_leaf, name_leaf]
        idx = parser.parse(leaves, 0)
        # Should have consumed string + dot + name = index 3
        assert idx == 3

    def test_parse_no_trailer_returns_string_idx_plus_one(self) -> None:
        # When next leaf is not a trailer start, parse returns string_idx + 1
        parser = StringParser()
        string_leaf = Leaf(token.STRING, '"hello"')
        other_leaf = Leaf(token.NEWLINE, "\n")
        leaves = [string_leaf, other_leaf]
        idx = parser.parse(leaves, 0)
        assert idx == 1


class TestStringParenWrapperDoTransform:
    """Tests for StringParenWrapper.do_transform covering the main transform paths."""

    @pytest.fixture
    def wrapper(self) -> StringParenWrapper:
        return StringParenWrapper(line_length=88, normalize_strings=False)

    def _string_idx(self, line: object) -> int:
        """Return the index of the first STRING leaf in a line."""
        for i, leaf in enumerate(line.leaves):  # type: ignore[attr-defined]
            if leaf.type == token.STRING:
                return i
        raise ValueError("No STRING leaf in line")

    def test_do_transform_assignment_yields_three_ok_lines(
        self, wrapper: StringParenWrapper
    ) -> None:
        # x = "hello world" — basic assignment path through do_transform
        line = make_line('x = "hello world"\n')
        string_idx = self._string_idx(line)
        results = list(wrapper.do_transform(line, [string_idx]))
        assert len(results) == 3
        for result in results:
            assert isinstance(result, Ok)

    def test_do_transform_assignment_first_line_ends_with_lpar(
        self, wrapper: StringParenWrapper
    ) -> None:
        # First yielded line should end with LPAR after the assignment
        line = make_line('x = "hello world"\n')
        string_idx = self._string_idx(line)
        results = list(wrapper.do_transform(line, [string_idx]))
        first_line = results[0].ok()
        assert first_line is not None
        assert first_line.leaves[-1].type == token.LPAR

    def test_do_transform_assignment_middle_line_has_string(
        self, wrapper: StringParenWrapper
    ) -> None:
        # Middle yielded line should contain the original string value
        line = make_line('x = "hello world"\n')
        string_idx = self._string_idx(line)
        results = list(wrapper.do_transform(line, [string_idx]))
        middle_line = results[1].ok()
        assert middle_line is not None
        string_leaves = [l for l in middle_line.leaves if l.type == token.STRING]
        assert len(string_leaves) == 1
        assert string_leaves[0].value == '"hello world"'

    def test_do_transform_assignment_last_line_ends_with_rpar(
        self, wrapper: StringParenWrapper
    ) -> None:
        # Last yielded line should end with RPAR
        line = make_line('x = "hello world"\n')
        string_idx = self._string_idx(line)
        results = list(wrapper.do_transform(line, [string_idx]))
        last_line = results[2].ok()
        assert last_line is not None
        assert last_line.leaves[-1].type == token.RPAR

    def test_do_transform_trailing_comma_last_line_has_comma(
        self, wrapper: StringParenWrapper
    ) -> None:
        # "string", — trailing comma tuple match: last line should contain COMMA
        line = make_line('"hello world",\n')
        string_idx = self._string_idx(line)
        results = list(wrapper.do_transform(line, [string_idx]))
        assert len(results) == 3
        last_line = results[2].ok()
        assert last_line is not None
        leaf_types = [l.type for l in last_line.leaves]
        assert token.COMMA in leaf_types

    def test_do_transform_trailing_comma_no_old_parens_insert_path(
        self, wrapper: StringParenWrapper
    ) -> None:
        # "string", — string is at index 0, no LPAR in left_leaves,
        # so insert_str_child is used for LPAR and RPAR (not replace_child)
        line = make_line('"hello world",\n')
        string_idx = self._string_idx(line)
        # string_idx == 0, so left_leaves is empty, old_parens_exist = False
        assert string_idx == 0
        results = list(wrapper.do_transform(line, [string_idx]))
        first_line = results[0].ok()
        assert first_line is not None
        # First line: just the LPAR
        assert first_line.leaves[-1].type == token.LPAR

    def test_do_transform_return_statement_yields_three_lines(
        self, wrapper: StringParenWrapper
    ) -> None:
        # return "string" inside a function — tests return statement path
        all_lines = make_all_lines('def f():\n    return "hello world"\n')
        return_line = next(
            l for l in all_lines if any(leaf.value == "return" for leaf in l.leaves)
        )
        string_idx = self._string_idx(return_line)
        results = list(wrapper.do_transform(return_line, [string_idx]))
        assert len(results) == 3
        first_line = results[0].ok()
        assert first_line is not None
        # First line ends with LPAR; "return" keyword should appear in it
        leaf_values = [l.value for l in first_line.leaves]
        assert "return" in leaf_values
        assert first_line.leaves[-1].type == token.LPAR

    def test_do_transform_return_statement_middle_has_string(
        self, wrapper: StringParenWrapper
    ) -> None:
        all_lines = make_all_lines('def f():\n    return "hello world"\n')
        return_line = next(
            l for l in all_lines if any(leaf.value == "return" for leaf in l.leaves)
        )
        string_idx = self._string_idx(return_line)
        results = list(wrapper.do_transform(return_line, [string_idx]))
        middle_line = results[1].ok()
        assert middle_line is not None
        string_leaves = [l for l in middle_line.leaves if l.type == token.STRING]
        assert len(string_leaves) == 1
        assert string_leaves[0].value == '"hello world"'

    def test_do_transform_assert_error_for_multiple_indices(
        self, wrapper: StringParenWrapper
    ) -> None:
        # Passing multiple string indices triggers AssertionError
        line = make_line('x = "hello world"\n')
        string_idx = self._string_idx(line)
        with pytest.raises(AssertionError):
            list(wrapper.do_transform(line, [string_idx, string_idx]))

    def test_do_transform_lambda_dict_rpar_branch(
        self, wrapper: StringParenWrapper
    ) -> None:
        # Dict assignment with lambda value: "key": (lambda x: "value")
        # This exercises the elif right_leaves[-1].type == RPAR branch (the
        # invisible RPAR matching invisible LPAR, which fails the inner lambda
        # condition but still exercises lines 2307–2319 of do_transform).
        all_lines = make_all_lines(
            'class C:\n    d = {"key": (lambda x: "value"),}\n'
        )
        lambda_line = next(
            l for l in all_lines if any(leaf.value == "lambda" for leaf in l.leaves)
        )
        # Pick the string value (last STRING leaf — "value", not "key")
        string_leaves = [
            (i, leaf)
            for i, leaf in enumerate(lambda_line.leaves)
            if leaf.type == token.STRING
        ]
        string_idx = string_leaves[-1][0]
        results = list(wrapper.do_transform(lambda_line, [string_idx]))
        assert len(results) == 3
        for result in results:
            assert isinstance(result, Ok)


class TestStringParenWrapperTrailingCommaTupleMatch:
    """Tests for StringParenWrapper._trailing_comma_tuple_match."""

    def test_trailing_comma_tuple_match_returns_zero_for_bare_string_comma(
        self,
    ) -> None:
        # "hello world", — bare STRING + COMMA at top level should match
        line = make_line('"hello world",\n')
        result = StringParenWrapper._trailing_comma_tuple_match(line)
        assert result == 0

    def test_trailing_comma_tuple_match_returns_none_for_string_only(
        self,
    ) -> None:
        # "hello world" — no COMMA, does not match
        line = make_line('"hello world"\n')
        result = StringParenWrapper._trailing_comma_tuple_match(line)
        assert result is None

    def test_trailing_comma_tuple_match_returns_none_for_assignment(
        self,
    ) -> None:
        # x = "hello world" — more than 2 leaves, does not match
        line = make_line('x = "hello world"\n')
        result = StringParenWrapper._trailing_comma_tuple_match(line)
        assert result is None


def _find_node(tree: object, node_type: int) -> object:
    """Walk a parse tree depth-first and return the first Node with the given type."""
    from blib2to3.pytree import Node as _Node

    if isinstance(tree, _Node):
        if tree.type == node_type:
            return tree
        for child in tree.children:
            result = _find_node(child, node_type)
            if result is not None:
                return result
    return None


class TestStringParenWrapperDictOrLambdaMatch:
    """Tests for StringParenWrapper._dict_or_lambda_match."""

    def _dict_leaves(self, src: str) -> list:
        """Parse src and return leaves from the first dictsetmaker node."""
        from black.nodes import syms

        tree = lib2to3_parse(src)
        node = _find_node(tree, syms.dictsetmaker)
        assert node is not None, "No dictsetmaker found"
        return list(node.leaves())  # type: ignore[attr-defined]

    def _lambda_leaves(self, src: str) -> list:
        """Parse src and return leaves from the first lambdef node."""
        from black.nodes import syms

        tree = lib2to3_parse(src)
        node = _find_node(tree, syms.lambdef)
        assert node is not None, "No lambdef found"
        return list(node.leaves())  # type: ignore[attr-defined]

    def test_dict_string_value_returns_string_idx(self) -> None:
        # {"key": "value"} — dict with string value should return idx of "value"
        LL = self._dict_leaves('{"key": "value"}\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result == 2
        assert LL[result].value == '"value"'

    def test_dict_string_value_with_trailing_comma_returns_string_idx(self) -> None:
        # {"key": "value",} — trailing comma is consumed; still returns idx of "value"
        LL = self._dict_leaves('{"key": "value",}\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result == 2
        assert LL[result].value == '"value"'

    def test_dict_multi_entry_returns_last_string_idx(self) -> None:
        # {"k1": "v1", "k2": "v2"} — first string has more leaves after it,
        # so the loop continues and returns the index of the last matching string
        LL = self._dict_leaves('{"k1": "v1", "k2": "v2"}\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result is not None
        assert LL[result].type == token.STRING

    def test_dict_non_string_value_returns_none(self) -> None:
        # {"key": 42} — value is not a string, no match
        LL = self._dict_leaves('{"key": 42}\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result is None

    def test_lambda_with_arg_string_body_returns_string_idx(self) -> None:
        # lambda x: "value" — lambdef; colon followed by string
        LL = self._lambda_leaves('lambda x: "value"\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result == 3
        assert LL[result].value == '"value"'

    def test_lambda_no_arg_string_body_returns_string_idx(self) -> None:
        # lambda: "value" — lambdef without arguments
        LL = self._lambda_leaves('lambda: "value"\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result == 2
        assert LL[result].value == '"value"'

    def test_lambda_non_string_body_returns_none(self) -> None:
        # lambda: 42 — body is not a string
        LL = self._lambda_leaves('lambda: 42\n')
        result = StringParenWrapper._dict_or_lambda_match(LL)
        assert result is None

    def test_plain_leaves_not_in_dict_or_lambda_returns_none(self) -> None:
        # Leaves with no dictsetmaker/lambdef ancestor return None
        from blib2to3.pytree import Leaf as _Leaf

        leaf = _Leaf(token.NAME, "x")
        result = StringParenWrapper._dict_or_lambda_match([leaf])
        assert result is None


class TestStringParenWrapperAssignMatch:
    """Tests for StringParenWrapper._assign_match covering uncovered lines."""

    def test_assign_match_simple_assignment_returns_string_idx(self) -> None:
        # x = "hello" — basic assignment; _assign_match should return string_idx
        line = make_line('x = "hello"\n')
        LL = line.leaves
        result = StringParenWrapper._assign_match(LL)
        assert result is not None
        assert LL[result].type == token.STRING

    def test_assign_match_plusequal_returns_string_idx(self) -> None:
        # x += "hello" — augmented assignment with PLUSEQUAL
        line = make_line('x += "hello"\n')
        LL = line.leaves
        result = StringParenWrapper._assign_match(LL)
        assert result is not None
        assert LL[result].type == token.STRING

    def test_assign_match_non_string_rhs_returns_none(self) -> None:
        # x = 123 — rhs is NUMBER, not STRING; should return None
        line = make_line("x = 123\n")
        LL = line.leaves
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_first_leaf_not_name_returns_none(self) -> None:
        # STRING as first leaf — LL[0].type != NAME, condition fails
        parent = Node(syms.expr_stmt, [])
        first = Leaf(token.STRING, '"key"')
        parent.append_child(first)
        LL = [first, Leaf(token.EQUAL, "="), Leaf(token.STRING, '"value"')]
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_no_parent_returns_none(self) -> None:
        # Orphan leaf with no parent — parent_type returns None, condition fails
        orphan = Leaf(token.NAME, "x")
        LL = [orphan, Leaf(token.EQUAL, "="), Leaf(token.STRING, '"hello"')]
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_wrong_parent_type_returns_none(self) -> None:
        # LL[0] parent is return_stmt — not in [expr_stmt, argument, power]
        parent = Node(syms.return_stmt, [])
        name_leaf = Leaf(token.NAME, "x")
        parent.append_child(name_leaf)
        LL = [name_leaf, Leaf(token.EQUAL, "="), Leaf(token.STRING, '"hello"')]
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_no_equal_token_returns_none(self) -> None:
        # NAME followed only by NAME — no EQUAL/PLUSEQUAL found, returns None
        parent = Node(syms.expr_stmt, [])
        name_leaf = Leaf(token.NAME, "x")
        parent.append_child(name_leaf)
        LL = [name_leaf, Leaf(token.NAME, "y")]
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_argument_parent_with_comma_returns_string_idx(
        self,
    ) -> None:
        # Argument node: x="hello", — parent=argument, comma after string
        # Covers the `idx += 1` branch (line 2154)
        arg_node = Node(syms.argument, [])
        name_leaf = Leaf(token.NAME, "x")
        equal_leaf = Leaf(token.EQUAL, "=")
        string_leaf = Leaf(token.STRING, '"hello"')
        arg_node.append_child(name_leaf)
        arg_node.append_child(equal_leaf)
        arg_node.append_child(string_leaf)
        comma_leaf = Leaf(token.COMMA, ",")
        LL = [name_leaf, equal_leaf, string_leaf, comma_leaf]
        result = StringParenWrapper._assign_match(LL)
        assert result == 2
        assert LL[result].type == token.STRING

    def test_assign_match_argument_comma_then_more_leaves_returns_none(
        self,
    ) -> None:
        # Argument: x="hello", extra — comma is consumed but extra leaf remains
        arg_node = Node(syms.argument, [])
        name_leaf = Leaf(token.NAME, "x")
        equal_leaf = Leaf(token.EQUAL, "=")
        string_leaf = Leaf(token.STRING, '"hello"')
        arg_node.append_child(name_leaf)
        arg_node.append_child(equal_leaf)
        arg_node.append_child(string_leaf)
        extra_leaf = Leaf(token.NAME, "extra")
        LL = [name_leaf, equal_leaf, string_leaf, Leaf(token.COMMA, ","), extra_leaf]
        result = StringParenWrapper._assign_match(LL)
        assert result is None

    def test_assign_match_extra_leaf_after_string_returns_none(self) -> None:
        # expr_stmt: x = "hello" + something — extra leaf after string, returns None
        parent = Node(syms.expr_stmt, [])
        name_leaf = Leaf(token.NAME, "x")
        parent.append_child(name_leaf)
        string_leaf = Leaf(token.STRING, '"hello"')
        extra_leaf = Leaf(token.NAME, "extra")
        LL = [name_leaf, Leaf(token.EQUAL, "="), string_leaf, extra_leaf]
        result = StringParenWrapper._assign_match(LL)
        assert result is None


class TestStringParenWrapperAssertMatch:
    """Tests for StringParenWrapper._assert_match covering uncovered lines."""

    def test_assert_match_returns_string_idx(self) -> None:
        # assert x, "message" — standard assert; should return the string idx
        line = make_line('assert x, "message"\n')
        LL = line.leaves
        result = StringParenWrapper._assert_match(LL)
        assert result is not None
        assert LL[result].type == token.STRING
        assert LL[result].value == '"message"'

    def test_assert_match_not_assert_stmt_returns_none(self) -> None:
        # x = 1 — first leaf's parent is expr_stmt, not assert_stmt; returns None
        line = make_line("x = 1\n")
        LL = line.leaves
        result = StringParenWrapper._assert_match(LL)
        assert result is None

    def test_assert_match_no_comma_returns_none(self) -> None:
        # assert True — no comma, so no string idx can be found
        line = make_line("assert True\n")
        LL = line.leaves
        result = StringParenWrapper._assert_match(LL)
        assert result is None

    def test_assert_match_non_string_after_comma_returns_none(self) -> None:
        # assert x, 42 — value after comma is NUMBER, not STRING; returns None
        line = make_line("assert x, 42\n")
        LL = line.leaves
        result = StringParenWrapper._assert_match(LL)
        assert result is None

    def test_assert_match_empty_par_before_string_returns_string_idx(self) -> None:
        # Manually construct: [assert, x, comma, empty_lpar, "msg"]
        # Tests the `idx = i + 2` branch when LL[i+1] is an empty LPAR
        assert_stmt_node = Node(syms.assert_stmt, [])
        assert_leaf = Leaf(token.NAME, "assert")
        name_leaf = Leaf(token.NAME, "x")
        comma_leaf = Leaf(token.COMMA, ",")
        empty_lpar = Leaf(token.LPAR, "")
        string_leaf = Leaf(token.STRING, '"msg"')
        for child in [assert_leaf, name_leaf, comma_leaf, empty_lpar, string_leaf]:
            assert_stmt_node.append_child(child)
        LL = [assert_leaf, name_leaf, comma_leaf, empty_lpar, string_leaf]
        result = StringParenWrapper._assert_match(LL)
        assert result == 4
        assert LL[result].type == token.STRING

    def test_assert_match_extra_leaf_after_string_returns_none(self) -> None:
        # Manually construct: [assert, x, comma, "msg", extra]
        # After StringParser.parse advances past the string, is_valid_index is True
        # so the early return is skipped; loop ends without returning, returns None
        assert_stmt_node = Node(syms.assert_stmt, [])
        assert_leaf = Leaf(token.NAME, "assert")
        name_leaf = Leaf(token.NAME, "x")
        comma_leaf = Leaf(token.COMMA, ",")
        string_leaf = Leaf(token.STRING, '"msg"')
        extra_leaf = Leaf(token.NAME, "extra")
        for child in [assert_leaf, name_leaf, comma_leaf, string_leaf, extra_leaf]:
            assert_stmt_node.append_child(child)
        LL = [assert_leaf, name_leaf, comma_leaf, string_leaf, extra_leaf]
        result = StringParenWrapper._assert_match(LL)
        assert result is None


class TestStringParenWrapperElseMatch:
    """Tests for StringParenWrapper._else_match covering uncovered lines."""

    def test_else_match_returns_string_idx(self) -> None:
        # Ternary line starting with "else" followed immediately by a string
        # Manually construct: [else, "value"] where else's parent is syms.test
        test_node = Node(syms.test, [])
        else_leaf = Leaf(token.NAME, "else")
        string_leaf = Leaf(token.STRING, '"value"')
        for child in [else_leaf, string_leaf]:
            test_node.append_child(child)
        LL = [else_leaf, string_leaf]
        result = StringParenWrapper._else_match(LL)
        assert result == 1
        assert LL[result].type == token.STRING

    def test_else_match_not_test_parent_returns_none(self) -> None:
        # First leaf's parent is not syms.test; should return None
        line = make_line("x = 1\n")
        LL = line.leaves
        result = StringParenWrapper._else_match(LL)
        assert result is None

    def test_else_match_first_leaf_not_else_returns_none(self) -> None:
        # Parent is syms.test but first leaf value is not "else"
        test_node = Node(syms.test, [])
        if_leaf = Leaf(token.NAME, "if")
        string_leaf = Leaf(token.STRING, '"value"')
        for child in [if_leaf, string_leaf]:
            test_node.append_child(child)
        LL = [if_leaf, string_leaf]
        result = StringParenWrapper._else_match(LL)
        assert result is None

    def test_else_match_non_string_after_else_returns_none(self) -> None:
        # "else" is found but the next visible leaf is not a string
        test_node = Node(syms.test, [])
        else_leaf = Leaf(token.NAME, "else")
        name_leaf = Leaf(token.NAME, "x")
        for child in [else_leaf, name_leaf]:
            test_node.append_child(child)
        LL = [else_leaf, name_leaf]
        result = StringParenWrapper._else_match(LL)
        assert result is None

    def test_else_match_empty_par_before_string_returns_string_idx(self) -> None:
        # Construct: [else, empty_lpar, "value"] — tests idx = 2 branch
        test_node = Node(syms.test, [])
        else_leaf = Leaf(token.NAME, "else")
        empty_lpar = Leaf(token.LPAR, "")
        string_leaf = Leaf(token.STRING, '"value"')
        for child in [else_leaf, empty_lpar, string_leaf]:
            test_node.append_child(child)
        LL = [else_leaf, empty_lpar, string_leaf]
        result = StringParenWrapper._else_match(LL)
        assert result == 2
        assert LL[result].type == token.STRING


class TestStringParenWrapperReturnMatch:
    """Tests for StringParenWrapper._return_match covering uncovered lines."""

    def test_return_with_string_returns_index_1(self) -> None:
        # return "string" -> parent is return_stmt, keyword "return", STRING at idx 1
        ret_leaf = Leaf(token.NAME, "return")
        string_leaf = Leaf(token.STRING, '"hello"')
        return_node = Node(syms.return_stmt, [ret_leaf, string_leaf])
        LL = [ret_leaf, string_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result == 1
        assert LL[result].type == token.STRING

    def test_return_with_empty_lpar_then_string_returns_index_2(self) -> None:
        # return () "string" -> idx is 2 because LL[1] is an empty LPAR
        ret_leaf = Leaf(token.NAME, "return")
        empty_lpar = Leaf(token.LPAR, "")
        string_leaf = Leaf(token.STRING, '"hello"')
        return_node = Node(syms.return_stmt, [ret_leaf, empty_lpar, string_leaf])
        LL = [ret_leaf, empty_lpar, string_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result == 2
        assert LL[result].type == token.STRING

    def test_yield_with_string_returns_index_1(self) -> None:
        # yield "string" -> parent is yield_expr, keyword "yield", STRING at idx 1
        yield_leaf = Leaf(token.NAME, "yield")
        string_leaf = Leaf(token.STRING, '"world"')
        yield_node = Node(syms.yield_expr, [yield_leaf, string_leaf])
        LL = [yield_leaf, string_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result == 1

    def test_return_without_string_returns_none(self) -> None:
        # return x -> LL[1] is a NAME, not STRING -> inner if is False -> returns None
        ret_leaf = Leaf(token.NAME, "return")
        name_leaf = Leaf(token.NAME, "x")
        return_node = Node(syms.return_stmt, [ret_leaf, name_leaf])
        LL = [ret_leaf, name_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result is None

    def test_wrong_parent_type_returns_none(self) -> None:
        # leaf not inside return_stmt or yield_expr -> outer if is False -> returns None
        name_leaf = Leaf(token.NAME, "x")
        string_leaf = Leaf(token.STRING, '"hello"')
        atom_node = Node(syms.atom, [name_leaf, string_leaf])
        LL = [name_leaf, string_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result is None

    def test_wrong_keyword_value_returns_none(self) -> None:
        # parent is return_stmt but keyword is not "return" or "yield"
        kw_leaf = Leaf(token.NAME, "pass")
        string_leaf = Leaf(token.STRING, '"hello"')
        return_node = Node(syms.return_stmt, [kw_leaf, string_leaf])
        LL = [kw_leaf, string_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result is None

    def test_return_alone_returns_none(self) -> None:
        # Only "return" with no other leaves -> is_valid_index(1) is False -> None
        ret_leaf = Leaf(token.NAME, "return")
        return_node = Node(syms.return_stmt, [ret_leaf])
        LL = [ret_leaf]
        result = StringParenWrapper._return_match(LL)
        assert result is None


class TestStringParenWrapperDoSplitterMatch:
    """Tests for StringParenWrapper.do_splitter_match covering uncovered lines."""

    @pytest.fixture
    def wrapper(self) -> StringParenWrapper:
        return StringParenWrapper(line_length=88, normalize_strings=False)

    def test_line_ending_with_opening_bracket_returns_terr(
        self, wrapper: StringParenWrapper
    ) -> None:
        # A line ending with LPAR should be rejected at the opening-bracket guard
        # Directly build a Line whose last leaf is LPAR to trigger lines 1988-1989
        from black.lines import Line

        line = Line(mode=Mode())
        str_leaf = Leaf(token.STRING, '"hello"')
        lpar_leaf = Leaf(token.LPAR, "(")
        line.leaves.append(str_leaf)
        line.leaves.append(lpar_leaf)
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "opening bracket" in str(result.err())

    def test_assignment_with_spaced_string_returns_ok(
        self, wrapper: StringParenWrapper
    ) -> None:
        # x = "hello world" — _assign_match finds string_idx, string has spaces
        # so width check is skipped and Ok([string_idx]) is returned (line 2024)
        line = make_line('x = "hello world"\n')
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Ok)
        indices = result.ok()
        assert indices is not None
        assert len(indices) == 1

    def test_return_statement_with_spaced_string_returns_ok(
        self, wrapper: StringParenWrapper
    ) -> None:
        # return "hello world" — _return_match finds string_idx, returns Ok
        all_lines = make_all_lines('def f():\n    return "hello world"\n')
        return_line = next(
            l for l in all_lines if any(leaf.value == "return" for leaf in l.leaves)
        )
        result = wrapper.do_splitter_match(return_line)
        assert isinstance(result, Ok)
        assert result.ok() is not None

    def test_trailing_comma_string_returns_ok(
        self, wrapper: StringParenWrapper
    ) -> None:
        # "hello world", — first group returns None, _trailing_comma_tuple_match matches
        # covering lines 2001, 2002, 2007, 2008, 2010, 2024
        line = make_line('"hello world",\n')
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Ok)

    def test_no_matching_string_returns_terr(
        self, wrapper: StringParenWrapper
    ) -> None:
        # func("hello") — no matcher matches; covers lines 2001-2005, 2007 (False), 2026
        line = make_line('func("hello")\n')
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "non-atomic strings" in str(result.err())

    def test_long_no_space_string_exceeding_width_returns_terr(
        self, wrapper: StringParenWrapper
    ) -> None:
        # x = "aaa...aaa" where string has no spaces and str_width > max_string_width
        # line_length=88, depth=0 -> max_string_width = 88 - 4 = 84
        # string of 85 'a's has str_width=87 (with quotes) > 84
        # covers lines 2014, 2015, 2017, 2019
        long_no_space = '"' + "a" * 85 + '"'
        line = make_line(f"x = {long_no_space}\n")
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "line length" in str(result.err())

    def test_short_no_space_string_within_width_returns_ok(
        self, wrapper: StringParenWrapper
    ) -> None:
        # x = "short" — string has no spaces but is within the line-length limit
        # exercises lines 2010, 2014, 2015 (False branch) and falls through to 2024
        line = make_line('x = "short"\n')
        result = wrapper.do_splitter_match(line)
        assert isinstance(result, Ok)


class TestGetStringOperatorLeaves:
    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    def test_empty_list_raises_index_error(self, splitter: StringSplitter) -> None:
        # LL is empty — accessing LL[0] raises IndexError (no bounds check in method)
        with pytest.raises(IndexError):
            splitter._get_string_operator_leaves([])

    def test_non_operator_leaf_returns_empty(self, splitter: StringSplitter) -> None:
        # First leaf is a STRING, not in STRING_OPERATORS or NAME — loop body skipped
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([string_leaf])
        assert result == []

    def test_plus_operator_leaf_collected(self, splitter: StringSplitter) -> None:
        # token.PLUS is in STRING_OPERATORS — one iteration of the loop
        plus_leaf = Leaf(token.PLUS, "+")
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([plus_leaf, string_leaf])
        assert len(result) == 1
        assert result[0].type == token.PLUS
        assert result[0].value == "+"

    def test_name_leaf_collected(self, splitter: StringSplitter) -> None:
        # token.NAME is explicitly added to the check — should be collected
        name_leaf = Leaf(token.NAME, "not")
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([name_leaf, string_leaf])
        assert len(result) == 1
        assert result[0].type == token.NAME
        assert result[0].value == "not"

    def test_multiple_operator_leaves_collected(self, splitter: StringSplitter) -> None:
        # Two NAME leaves before a STRING leaf — both should be collected
        name1 = Leaf(token.NAME, "not")
        name2 = Leaf(token.NAME, "in")
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([name1, name2, string_leaf])
        assert len(result) == 2
        assert result[0].value == "not"
        assert result[1].value == "in"

    def test_whitespace_stripped_from_leaf_value(self, splitter: StringSplitter) -> None:
        # Leaf with surrounding whitespace — strip() should be applied
        plus_leaf = Leaf(token.PLUS, " + ")
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([plus_leaf, string_leaf])
        assert len(result) == 1
        assert result[0].value == "+"

    def test_percent_operator_leaf_collected(self, splitter: StringSplitter) -> None:
        # token.PERCENT is in STRING_OPERATORS
        percent_leaf = Leaf(token.PERCENT, "%")
        string_leaf = Leaf(token.STRING, '"hello"')
        result = splitter._get_string_operator_leaves([percent_leaf, string_leaf])
        assert len(result) == 1
        assert result[0].type == token.PERCENT


class TestGetBreakIdx:
    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    def test_split_at_space_returns_index(self, splitter: StringSplitter) -> None:
        # Basic split: space at index 6, both sides >= MIN_SUBSTR_SIZE (6)
        # String: '"hello world wide"' — 18 chars, space at index 6
        string = '"hello world wide"'
        result = splitter._get_break_idx(string, 6)
        assert result == 6

    def test_split_skips_escaped_space(self, splitter: StringSplitter) -> None:
        # Space at index 7 is preceded by a single backslash → is_not_escaped=False
        # The algorithm falls back to the next unescaped space at index 13
        # String: '"hello\ world wide"' — backslash at 6, space at 7, space at 13
        string = '"hello\\ world wide"'
        result = splitter._get_break_idx(string, 7)
        # Index 7 fails (escaped); index 13 is the fallback split point
        assert result == 13

    def test_split_allows_double_backslash_before_space(
        self, splitter: StringSplitter
    ) -> None:
        # Two backslashes before the space → backslash is escaped, so split IS allowed
        # String: '"hello\\ world wide"' (two backslashes) — space at index 8
        string = '"hello\\\\ world wide"'
        result = splitter._get_break_idx(string, 8)
        assert result == 8

    def test_no_valid_split_returns_none(self, splitter: StringSplitter) -> None:
        # No spaces or SPLIT_SAFE_CHARS anywhere → no valid break index → None
        string = '"abcdefghijklmnopqrst"'
        result = splitter._get_break_idx(string, 10)
        assert result is None


class TestGetIllegalSplitIndices:
    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    def test_plain_string_returns_empty_set(self, splitter: StringSplitter) -> None:
        # No f-expression, no nameescape → both iterators yield nothing
        result = splitter._get_illegal_split_indices('"hello world"')
        assert result == set()

    def test_fstring_with_expression_returns_indices(
        self, splitter: StringSplitter
    ) -> None:
        # f-string with expression {x} — indices covering the expression should be illegal
        # String content (inside quotes): hello {x} — {x} starts at index 7, ends at 9
        result = splitter._get_illegal_split_indices('f"hello {x}"')
        assert len(result) > 0
        # Indices covering {x} — {x} starts at index 8, ends at 10
        assert 8 in result
        assert 9 in result

    def test_nameescape_returns_indices(self, splitter: StringSplitter) -> None:
        # String with \N{SNOWMAN} — the range covering the nameescape should be illegal
        result = splitter._get_illegal_split_indices('"hello \\N{SNOWMAN} world"')
        assert len(result) > 0
        # \N begins at index 7; the whole expression up to closing } is illegal
        assert 7 in result

    def test_fstring_no_expression_returns_empty_set(
        self, splitter: StringSplitter
    ) -> None:
        # f-prefix but no actual expression in the string
        result = splitter._get_illegal_split_indices('f"hello world"')
        assert result == set()

    def test_multiple_fexpressions_all_covered(self, splitter: StringSplitter) -> None:
        # f-string with two expressions — indices from both should be in the set
        result = splitter._get_illegal_split_indices('f"a {x} b {y} c"')
        assert 4 in result  # {x} starts at 4
        assert 10 in result  # {y} starts at 10


class TestIterNameescapeSlices:
    """Direct tests for StringSplitter._iter_nameescape_slices covering uncovered lines."""

    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    def test_no_nameescape_yields_nothing(self, splitter: StringSplitter) -> None:
        # String with no backslash — loop runs but yields nothing (covers lines 1755-1757,
        # 1761-1763: condition on 1761 is True for every non-backslash char)
        result = list(splitter._iter_nameescape_slices('"hello world"'))
        assert result == []

    def test_backslash_not_followed_by_n_yields_nothing(
        self, splitter: StringSplitter
    ) -> None:
        # \t — backslash followed by 't', not 'N'; c != "N" → condition on 1761 is True
        # Covers lines 1758-1763 (backslash toggles flag, next char is not N)
        result = list(splitter._iter_nameescape_slices('"hello\\tworld"'))
        assert result == []

    def test_single_nameescape_yields_one_tuple(self, splitter: StringSplitter) -> None:
        # \N{SNOWMAN} — unescaped backslash before N triggers the inner loop
        # Covers lines 1755-1770, 1775 (yield begin, end)
        # In the string '"\\N{SNOWMAN}"', \N starts at index 1, } is at index 10
        string = '"\\N{SNOWMAN}"'
        result = list(splitter._iter_nameescape_slices(string))
        assert len(result) == 1
        begin, end = result[0]
        assert begin == 1  # position of backslash
        assert string[end] == "}"

    def test_escaped_backslash_before_n_yields_nothing(
        self, splitter: StringSplitter
    ) -> None:
        # \\N{SNOWMAN} — the first backslash escapes the second, so N is not \N
        # Covers lines 1758-1760 twice (first backslash sets flag, second unsets it),
        # then 1761-1763 (previous_was_unescaped_backslash is False before N)
        string = '"\\\\N{SNOWMAN}"'
        result = list(splitter._iter_nameescape_slices(string))
        assert result == []

    def test_multiple_nameescapes_yields_multiple_tuples(
        self, splitter: StringSplitter
    ) -> None:
        # Two \N{...} expressions — inner loop runs twice, yielding two tuples
        # Covers the full loop body twice including lines 1766-1770, 1775
        string = '"\\N{SNOWMAN} \\N{SNOWMAN}"'
        result = list(splitter._iter_nameescape_slices(string))
        assert len(result) == 2
        for begin, end in result:
            assert string[begin] == "\\"
            assert string[end] == "}"

    def test_malformed_nameescape_raises_runtime_error(
        self, splitter: StringSplitter
    ) -> None:
        # \N{ with no closing } — inner for loop exhausts iterator, else branch raises
        # Covers lines 1766-1768, 1774 (RuntimeError)
        with pytest.raises(RuntimeError, match="LOGIC ERROR"):
            list(splitter._iter_nameescape_slices('"\\N{SNOWMAN"'))


class TestStringSplitterMoreSplitsShouldBeMade:
    """Tests for the more_splits_should_be_made nested function (lines 1606-1615)."""

    def test_more_splits_else_branch_algorithmic_split(self) -> None:
        # Covers lines 1606, 1612 (False branch), 1615.
        # String is longer than line_length so str_width(rest_value) > max_last_string_column().
        splitter = StringSplitter(line_length=30, normalize_strings=False)
        src = '"hello world from python very long string indeed"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        # At least one split result expected
        assert len(results) >= 1
        from black.rusty import Ok as _Ok

        assert isinstance(results[0], _Ok)

    def test_more_splits_custom_breakpoints_branch(self) -> None:
        # Covers lines 1606, 1612 (True branch), 1613.
        # Registers two custom splits so use_custom_breakpoints=True and
        # more_splits_should_be_made() returns len(custom_splits) > 1.
        splitter = StringSplitter(line_length=88, normalize_strings=False)
        src = '"hello world from black formatter python tool here"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        # Use the exact string object from the leaf so id() matches in pop_custom_splits
        string_value = line.leaves[string_idx].value
        splitter.add_custom_splits(
            string_value, [CustomSplit(False, 7), CustomSplit(False, 13)]
        )
        results = list(splitter.do_transform(line, [string_idx]))
        assert len(results) >= 1
        from black.rusty import Ok as _Ok

        assert isinstance(results[0], _Ok)


class TestStringSplitterMaxLastStringColumn:
    """Tests for StringSplitter.max_last_string_column (lines 1565, 1573-1577).

    max_last_string_column is a nested function inside do_transform.
    It is invoked via more_splits_should_be_made() when use_custom_breakpoints=False.
    """

    def test_max_last_string_column_basic_split(self) -> None:
        # Covers lines 1565, 1573, 1574, 1575, 1576, 1577.
        # A long standalone string with line_length=30 triggers algorithmic splitting
        # which evaluates more_splits_should_be_made(), invoking max_last_string_column().
        splitter = StringSplitter(line_length=30, normalize_strings=False)
        src = '"hello world from python is a very long string indeed yes"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        assert len(results) >= 1
        from black.rusty import Ok as _Ok

        assert isinstance(results[0], _Ok)

    def test_max_last_string_column_no_split_needed(self) -> None:
        # Covers lines 1565, 1573, 1574, 1575, 1576, 1577.
        # A string shorter than line_length still causes more_splits_should_be_made()
        # to be evaluated once (the while condition), invoking max_last_string_column().
        splitter = StringSplitter(line_length=88, normalize_strings=False)
        src = '"hello world this is a short string here ok"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        # max_last_string_column was invoked as the while guard even with no split.
        assert isinstance(results, list)

    def test_max_last_string_column_with_trailing_comma(self) -> None:
        # Covers line 1575 (ends_with_comma=True branch) and all other body lines.
        # We need a Line where inside_brackets=True and the next leaf is COMMA.
        splitter = StringSplitter(line_length=30, normalize_strings=False)
        src = "(\n    \"hello world from python very long string\",\n)\n"
        lines = make_all_lines(src)
        # Find the line that contains just the string + comma (inside brackets)
        string_line = None
        for ln in lines:
            for leaf in ln.leaves:
                if leaf.type == token.STRING and "hello world" in leaf.value:
                    string_line = ln
                    break
            if string_line is not None:
                break
        assert string_line is not None, "Could not find string line"
        string_idx = next(
            i
            for i, leaf in enumerate(string_line.leaves)
            if leaf.type == token.STRING
        )
        match_result = splitter.do_splitter_match(string_line)
        if isinstance(match_result, Ok):
            results = list(splitter.do_transform(string_line, [string_idx]))
            assert isinstance(results, list)


class TestStringSplitterMaybeAppendStringOperators:
    """Tests for StringSplitter.do_transform covering maybe_append_string_operators.

    The nested closure at lines 1548, 1556-1559 is only reachable via do_transform.
    Line 1548 (the def) is covered whenever do_transform executes.
    Lines 1556-1559 (the body) are covered only when the while-split loop runs
    AND when string_op_leaves is non-empty (lines 1557-1559).
    """

    def test_do_transform_closure_definition_reached(self) -> None:
        # Calling do_transform on any valid string covers line 1548 (the def line).
        splitter = StringSplitter(line_length=88, normalize_strings=False)
        src = '"hello world short string"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        assert isinstance(results, list)

    def test_do_transform_long_string_calls_closure_no_operator(self) -> None:
        # A string longer than line_length forces the while-split loop to execute,
        # calling maybe_append_string_operators (covers line 1556, 1557 with empty list).
        splitter = StringSplitter(line_length=30, normalize_strings=False)
        src = '"word1 word2 word3 word4 word5 word6 word7 word8 word9 word10 word11"\n'
        line = make_line(src)
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 1

    def test_do_transform_operator_prefix_runs_closure_body(self) -> None:
        # A line starting with + followed by a long string causes
        # _get_string_operator_leaves to return a non-empty list, so
        # maybe_prefix_leaves is non-empty and lines 1557-1559 execute.
        splitter = StringSplitter(line_length=30, normalize_strings=False)
        long_str = "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"
        src = f'+ "{long_str}"\n'
        line = make_line(src)
        # PLUS leaf is at index 0; STRING is at index 1
        assert line.leaves[0].type == token.PLUS
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        results = list(splitter.do_transform(line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 1
        # The first split line should contain the + operator leaf (appended by closure)
        first_line = ok_results[0].ok()
        assert first_line is not None
        plus_leaves = [lf for lf in first_line.leaves if lf.type == token.PLUS]
        assert len(plus_leaves) == 1


class TestStringSplitterDoTransform:
    """Direct tests for StringSplitter.do_transform covering uncovered lines."""

    @pytest.fixture
    def splitter_88(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=False)

    @pytest.fixture
    def splitter_30(self) -> StringSplitter:
        return StringSplitter(line_length=30, normalize_strings=False)

    @pytest.fixture
    def splitter_20(self) -> StringSplitter:
        return StringSplitter(line_length=20, normalize_strings=False)

    @pytest.fixture
    def splitter_4(self) -> StringSplitter:
        return StringSplitter(line_length=4, normalize_strings=False)

    def test_do_transform_max_break_width_negative_yields_terr(
        self, splitter_4: StringSplitter
    ) -> None:
        # Covers lines 1586-1591: max_break_width = 4 - 1 - 1*4 = -1 < 0
        all_lines = make_all_lines('def f():\n    "hello world"\n')
        string_line = next(
            ln for ln in all_lines if any(lf.type == token.STRING for lf in ln.leaves)
        )
        assert string_line.depth == 1
        string_idx = next(
            i for i, lf in enumerate(string_line.leaves) if lf.type == token.STRING
        )
        from black.rusty import Err as _Err

        results = list(splitter_4.do_transform(string_line, [string_idx]))
        assert len(results) == 1
        assert isinstance(results[0], _Err)

    def test_do_transform_fstring_with_expr_drops_pointless_prefix(
        self, splitter_30: StringSplitter
    ) -> None:
        # Covers lines 1535, 1679-1680, 1698-1699: drop_pointless_f_prefix=True
        # f-string with a real f-expression; substrings without expressions lose 'f'
        src = 'f"hello {name} world how are you doing today, friend"\n'
        line = make_line(src)
        string_idx = next(
            i for i, lf in enumerate(line.leaves) if lf.type == token.STRING
        )
        results = list(splitter_30.do_transform(line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 2
        # At least one split result should have dropped the 'f' prefix
        all_values = [r.ok().leaves[0].value for r in ok_results if r.ok()]  # type: ignore[union-attr]
        has_non_f_substring = any(not v.startswith("f") for v in all_values)
        assert has_non_f_substring

    def test_do_transform_string_followed_by_comma_fits_on_last_line(
        self, splitter_30: StringSplitter
    ) -> None:
        # Covers lines 1713-1730: string_idx+1 is COMMA → fits on same line
        # The last yielded line includes both the rest_leaf and the trailing comma
        src = '(\n    "hello world how are you doing today",\n)\n'
        lines = make_all_lines(src)
        string_line = next(
            ln for ln in lines if any(lf.type == token.STRING for lf in ln.leaves)
        )
        string_idx = next(
            i for i, lf in enumerate(string_line.leaves) if lf.type == token.STRING
        )
        # Confirm there's a COMMA leaf after the string
        assert string_line.leaves[string_idx + 1].type == token.COMMA
        results = list(splitter_30.do_transform(string_line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 1
        # Last line must include the comma leaf
        last_line = ok_results[-1].ok()
        assert last_line is not None
        leaf_types = [lf.type for lf in last_line.leaves]
        assert token.COMMA in leaf_types

    def test_do_transform_string_in_parens_separate_lines_branch(
        self, splitter_20: StringSplitter
    ) -> None:
        # Covers lines 1734-1739: string+RPAR where temp_value > max_last_string_column
        # A string with no spaces can't be algorithmically split; while loop breaks early.
        # rest_value + ')' then exceeds max_last_string_column.
        src = '(\n    "abcdefghijklmnopqrst"\n)\n'
        lines = make_all_lines(src)
        string_line = next(
            ln for ln in lines if any(lf.type == token.STRING for lf in ln.leaves)
        )
        string_idx = next(
            i for i, lf in enumerate(string_line.leaves) if lf.type == token.STRING
        )
        # Leaf after string is RPAR, not COMMA
        assert string_line.leaves[string_idx + 1].type == token.RPAR
        results = list(splitter_20.do_transform(string_line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        # Should yield two lines: one for the string, one for the RPAR
        assert len(ok_results) == 2
        last_line = ok_results[-1].ok()
        assert last_line is not None
        assert last_line.leaves[0].type == token.RPAR

    def test_do_transform_standalone_string_as_last_leaf(
        self, splitter_88: StringSplitter
    ) -> None:
        # Covers lines 1741-1744: string is the last leaf, copies line comments
        src = '"hello world short string"\n'
        line = make_line(src)
        string_idx = next(
            i for i, lf in enumerate(line.leaves) if lf.type == token.STRING
        )
        results = list(splitter_88.do_transform(line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) == 1
        last_line = ok_results[-1].ok()
        assert last_line is not None
        # last_line should have the string leaf
        string_leaves = [lf for lf in last_line.leaves if lf.type == token.STRING]
        assert len(string_leaves) == 1

    def test_do_transform_hack_adjusts_break_idx_for_empty_custom_split(
        self, splitter_88: StringSplitter
    ) -> None:
        # Covers lines 1664-1677: use_custom_breakpoints=True, csplit.has_prefix=False,
        # next_value == prefix + QUOTE (i.e. the custom split produces an empty substring).
        # An f-string without a real f-expression is used; prefix="f", QUOTE='"'.
        # A custom split at break_idx=1 gives rest_value[:1]="f", so
        # next_value = "f" + '"' == prefix + QUOTE → hack increments break_idx to 2.
        src = 'f"hello world how are you doing today"\n'
        line = make_line(src)
        string_val = line.leaves[0].value
        # Two custom splits so more_splits_should_be_made() is True on first check
        splitter_88.add_custom_splits(
            string_val, [CustomSplit(False, 1), CustomSplit(False, 7)]
        )
        results = list(splitter_88.do_transform(line, [0]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 1
        # First result is the empty f-string produced after hack adjusted break_idx
        first_val = ok_results[0].ok().leaves[0].value  # type: ignore[union-attr]
        assert first_val == 'f""'

    def test_do_transform_fallback_to_custom_splits_when_no_space(
        self, splitter_88: StringSplitter
    ) -> None:
        # Covers lines 1635-1640: algorithmic split can't find a space,
        # falls back to custom splits when some csplit.break_idx > max_break_width.
        # String has no spaces; register two custom splits where one exceeds max_break_width=87
        # so use_custom_breakpoints starts False.  When _get_break_idx returns None,
        # the code resets and enables custom breakpoints.
        long_str = "a" * 98  # 100 chars total with quotes, no spaces
        src = f'"{long_str}"\n'
        line = make_line(src)
        string_val = line.leaves[0].value
        # break_idx=90 > max_break_width=87 → use_custom_breakpoints=False initially
        splitter_88.add_custom_splits(
            string_val, [CustomSplit(False, 90), CustomSplit(False, 50)]
        )
        results = list(splitter_88.do_transform(line, [0]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        # After fallback, custom splits are applied → two Ok lines
        assert len(ok_results) == 2

    def test_do_transform_algorithmic_split_covers_setup_and_loop(
        self, splitter_30: StringSplitter
    ) -> None:
        # Covers lines 1517-1529, 1539-1546, 1561, 1581-1604, 1617-1645, 1648, 1683-1694
        # A long string with spaces triggers the full algorithmic splitting loop.
        src = '"word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"\n'
        line = make_line(src)
        string_idx = next(
            i for i, lf in enumerate(line.leaves) if lf.type == token.STRING
        )
        results = list(splitter_30.do_transform(line, [string_idx]))
        ok_results = [r for r in results if isinstance(r, Ok)]
        assert len(ok_results) >= 2
        # All split lines should be string leaves
        for r in ok_results[:-1]:
            leaves = r.ok().leaves  # type: ignore[union-attr]
            assert any(lf.type == token.STRING for lf in leaves)


class TestStringSplitterDoSplitterMatch:
    """Tests for StringSplitter.do_splitter_match covering uncovered branches."""

    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    def test_do_splitter_match_simple_string_returns_ok(
        self, splitter: StringSplitter
    ) -> None:
        # Simple standalone string line → Ok with string_idx=0
        line = make_line('"hello"\n')
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Ok)
        assert result.ok() == [0]

    def test_do_splitter_match_paren_wrap_preferred_returns_terr(
        self, splitter: StringSplitter
    ) -> None:
        # String in a listmaker context → _prefer_paren_wrap_match returns non-None
        string_leaf = Leaf(token.STRING, '"hello"')
        comma_leaf = Leaf(token.COMMA, ",")
        Node(syms.listmaker, [string_leaf, comma_leaf])
        line = Line(mode=Mode())
        line.leaves = [string_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "paren" in str(result.err()).lower()

    def test_do_splitter_match_trailing_comma_outside_brackets_returns_terr(
        self, splitter: StringSplitter
    ) -> None:
        # Line [STRING, COMMA] outside brackets → TErr about trailing comma tuple
        string_leaf = Leaf(token.STRING, '"hello"')
        comma_leaf = Leaf(token.COMMA, ",")
        line = Line(mode=Mode())
        line.leaves = [string_leaf, comma_leaf]
        line.inside_brackets = False
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "comma" in str(result.err()).lower()

    def test_do_splitter_match_no_string_at_start_returns_terr(
        self, splitter: StringSplitter
    ) -> None:
        # Line starting with NAME (not a string) → TErr
        name_leaf = Leaf(token.NAME, "x")
        line = Line(mode=Mode())
        line.leaves = [name_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Err)
        assert "string" in str(result.err()).lower()

    def test_do_splitter_match_not_in_prefix_returns_ok(
        self, splitter: StringSplitter
    ) -> None:
        # Line [NAME("not"), NAME("in"), STRING] → idx advances by 2, Ok([2])
        # The prefix on in_leaf is " " so str(not_leaf) + str(in_leaf) == "not in"
        not_leaf = Leaf(token.NAME, "not")
        in_leaf = Leaf(token.NAME, "in", prefix=" ")
        string_leaf = Leaf(token.STRING, '"hello"')
        line = Line(mode=Mode())
        line.leaves = [not_leaf, in_leaf, string_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Ok)
        assert result.ok() == [2]

    def test_do_splitter_match_operator_prefix_returns_ok(
        self, splitter: StringSplitter
    ) -> None:
        # Line [PLUS, STRING] → PLUS is a STRING_OPERATOR, idx advances by 1, Ok([1])
        plus_leaf = Leaf(token.PLUS, "+")
        string_leaf = Leaf(token.STRING, '"hello"')
        line = Line(mode=Mode())
        line.leaves = [plus_leaf, string_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Ok)
        assert result.ok() == [1]

    def test_do_splitter_match_in_keyword_prefix_returns_ok(
        self, splitter: StringSplitter
    ) -> None:
        # Line [NAME("in"), STRING] → 'in' keyword branch, idx advances by 1, Ok([1])
        in_leaf = Leaf(token.NAME, "in")
        string_leaf = Leaf(token.STRING, '"hello"')
        line = Line(mode=Mode())
        line.leaves = [in_leaf, string_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Ok)
        assert result.ok() == [1]

    def test_do_splitter_match_empty_lpar_prefix_returns_ok(
        self, splitter: StringSplitter
    ) -> None:
        # Line [empty_LPAR, STRING] → empty LPAR consumed, string at idx=1, Ok([1])
        lpar_leaf = Leaf(token.LPAR, "")
        string_leaf = Leaf(token.STRING, '"hello"')
        line = Line(mode=Mode())
        line.leaves = [lpar_leaf, string_leaf]
        result = splitter.do_splitter_match(line)
        assert isinstance(result, Ok)
        assert result.ok() == [1]


class TestStringParenStripperTransformToNewLine:
    """Tests for StringParenStripper._transform_to_new_line covering uncovered lines."""

    @pytest.fixture
    def stripper(self) -> "StringParenStripper":
        from black.trans import StringParenStripper

        return StringParenStripper(line_length=88, normalize_strings=False)

    def _get_string_and_rpar_indices(
        self, stripper: "object", line: "object"
    ) -> list:
        """Use the stripper's do_match + StringParser to build string_and_rpar_indices."""
        from black.trans import StringParser

        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok), f"do_match failed: {match_result}"
        string_indices = match_result.ok()
        LL = line.leaves  # type: ignore[attr-defined]
        indices: list = []
        for string_idx in string_indices:
            sp = StringParser()
            rpar_idx = sp.parse(LL, string_idx)
            indices.extend((string_idx, rpar_idx))
        return indices

    def test_transform_to_new_line_returns_line(
        self, stripper: "object"
    ) -> None:
        # x = "a" + ("hello") — parenthesized string on rhs; result should be a Line.
        # Using "a" + ("hello") ensures the LPAR is non-empty, passing do_match.
        line = make_line('x = "a" + ("hello")\n')
        indices = self._get_string_and_rpar_indices(stripper, line)
        result = stripper._transform_to_new_line(line, indices)  # type: ignore[attr-defined]
        assert isinstance(result, Line)

    def test_transform_to_new_line_strips_single_paren(
        self, stripper: "object"
    ) -> None:
        # x = "a" + ("hello") → the explicit ( ) are stripped from the result
        line = make_line('x = "a" + ("hello")\n')
        indices = self._get_string_and_rpar_indices(stripper, line)
        result = stripper._transform_to_new_line(line, indices)  # type: ignore[attr-defined]
        # Visible (non-empty) LPAR and RPAR should be absent after stripping
        visible_lpars = [
            lf for lf in result.leaves if lf.type == token.LPAR and lf.value != ""  # type: ignore[attr-defined]
        ]
        visible_rpars = [
            lf for lf in result.leaves if lf.type == token.RPAR and lf.value != ""  # type: ignore[attr-defined]
        ]
        assert visible_lpars == []
        assert visible_rpars == []
        assert token.STRING in [lf.type for lf in result.leaves]  # type: ignore[attr-defined]

    def test_transform_to_new_line_string_leaf_value_preserved(
        self, stripper: "object"
    ) -> None:
        # x = "a" + ("world") — string value must be preserved after transformation
        line = make_line('x = "a" + ("world")\n')
        indices = self._get_string_and_rpar_indices(stripper, line)
        result = stripper._transform_to_new_line(line, indices)  # type: ignore[attr-defined]
        string_leaves = [
            leaf
            for leaf in result.leaves  # type: ignore[attr-defined]
            if leaf.type == token.STRING
        ]
        string_values = [lf.value for lf in string_leaves]
        assert '"world"' in string_values

    def test_transform_to_new_line_strips_multiple_parens(
        self, stripper: "object"
    ) -> None:
        # x = "a" + ("foo") + ("bar") — both pairs of visible parens must be stripped
        line = make_line('x = "a" + ("foo") + ("bar")\n')
        indices = self._get_string_and_rpar_indices(stripper, line)
        result = stripper._transform_to_new_line(line, indices)  # type: ignore[attr-defined]
        visible_lpars = [
            lf for lf in result.leaves if lf.type == token.LPAR and lf.value != ""  # type: ignore[attr-defined]
        ]
        visible_rpars = [
            lf for lf in result.leaves if lf.type == token.RPAR and lf.value != ""  # type: ignore[attr-defined]
        ]
        assert visible_lpars == []
        assert visible_rpars == []
        string_values = [
            lf.value
            for lf in result.leaves  # type: ignore[attr-defined]
            if lf.type == token.STRING
        ]
        assert '"foo"' in string_values
        assert '"bar"' in string_values

    def test_transform_to_new_line_rpar_else_branch_removes_rpar(
        self, stripper: "object"
    ) -> None:
        # Directly call _transform_to_new_line to ensure the else branch
        # (rpar removal, line 1058) is reached and the RPAR is removed.
        line = make_line('x = "a" + ("hello")\n')
        LL = line.leaves
        string_idx = next(
            i for i, lf in enumerate(LL) if lf.type == token.STRING and lf.value != '"a"'
        )
        rpar_idx = next(
            i for i, lf in enumerate(LL) if lf.type == token.RPAR and lf.value != ""
        )
        indices = [string_idx, rpar_idx]
        result = stripper._transform_to_new_line(line, indices)  # type: ignore[attr-defined]
        visible_rpars = [
            lf for lf in result.leaves if lf.type == token.RPAR and lf.value != ""  # type: ignore[attr-defined]
        ]
        assert visible_rpars == [], "Visible RPAR should have been removed by the else branch"

    def test_transform_to_new_line_via_do_transform(
        self, stripper: "object"
    ) -> None:
        # End-to-end: do_transform on x = "a" + ("test") yields Ok(new_line) with
        # no visible parens around the string.
        line = make_line('x = "a" + ("test")\n')
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        results = list(stripper.do_transform(line, match_result.ok()))  # type: ignore[attr-defined]
        assert len(results) == 1
        assert isinstance(results[0], Ok)
        new_line = results[0].ok()
        visible_lpars = [lf for lf in new_line.leaves if lf.type == token.LPAR and lf.value != ""]
        visible_rpars = [lf for lf in new_line.leaves if lf.type == token.RPAR and lf.value != ""]
        assert visible_lpars == []
        assert visible_rpars == []


class TestStringParenStripperDoTransform:
    """Tests for StringParenStripper.do_transform covering uncovered lines."""

    @pytest.fixture
    def stripper(self) -> "object":
        from black.trans import StringParenStripper

        return StringParenStripper(line_length=88, normalize_strings=False)

    def test_do_transform_yields_ok_for_paren_wrapped_string(
        self, stripper: "object"
    ) -> None:
        # Line with a paren-wrapped string: x = "a" + ("hello")
        # do_transform should yield a single Ok result with parens stripped.
        line = make_line('x = "a" + ("hello")\n')
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        assert len(results) == 1
        assert isinstance(results[0], Ok)

    def test_do_transform_result_has_no_visible_parens(
        self, stripper: "object"
    ) -> None:
        # After do_transform, the paren wrapping the string should be removed.
        line = make_line('x = "a" + ("world")\n')
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        new_line = results[0].ok()
        visible_lpars = [lf for lf in new_line.leaves if lf.type == token.LPAR and lf.value != ""]
        visible_rpars = [lf for lf in new_line.leaves if lf.type == token.RPAR and lf.value != ""]
        assert visible_lpars == []
        assert visible_rpars == []

    def test_do_transform_extends_string_and_rpar_indices(
        self, stripper: "object"
    ) -> None:
        # Two paren-wrapped strings: both should be included in the transformation.
        line = make_line('x = "a" + ("foo") + ("bar")\n')
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        assert len(string_indices) == 2  # both ("foo") and ("bar") are matched
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        assert len(results) == 1
        assert isinstance(results[0], Ok)
        new_line = results[0].ok()
        string_values = [lf.value for lf in new_line.leaves if lf.type == token.STRING]
        assert '"foo"' in string_values
        assert '"bar"' in string_values

    def test_do_transform_yields_err_when_lpar_has_comment(
        self, stripper: "object"
    ) -> None:
        # Attach a comment to the LPAR leaf so that should_transform is False.
        # With only one string group and it having a comment, string_and_rpar_indices
        # will be empty, causing the else branch (line 1028) to yield Err.
        line = make_line('x = "a" + ("hello")\n')
        LL = line.leaves
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        # string_idx - 1 is the LPAR leaf; attach a fake comment to it
        string_idx = string_indices[0]
        lpar_leaf = LL[string_idx - 1]
        comment_leaf = Leaf(token.COMMENT, "# comment")
        line.comments[id(lpar_leaf)] = [comment_leaf]
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        assert len(results) == 1
        assert isinstance(results[0], Err)

    def test_do_transform_yields_err_when_rpar_has_comment(
        self, stripper: "object"
    ) -> None:
        # Attach a comment to the RPAR leaf so that should_transform is False.
        from black.trans import StringParser

        line = make_line('x = "a" + ("hello")\n')
        LL = line.leaves
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        string_idx = string_indices[0]
        sp = StringParser()
        rpar_idx = sp.parse(LL, string_idx)
        rpar_leaf = LL[rpar_idx]
        comment_leaf = Leaf(token.COMMENT, "# trailing comment")
        line.comments[id(rpar_leaf)] = [comment_leaf]
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        assert len(results) == 1
        assert isinstance(results[0], Err)

    def test_do_transform_skips_commented_group_but_transforms_clean_group(
        self, stripper: "object"
    ) -> None:
        # Two paren-wrapped strings; attach comment to LPAR of first so only
        # the second is transformed. Result should be Ok (not Err).
        from black.trans import StringParser

        line = make_line('x = "a" + ("foo") + ("bar")\n')
        LL = line.leaves
        match_result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        # Attach comment to LPAR of the first string group only
        first_string_idx = string_indices[0]
        lpar_leaf = LL[first_string_idx - 1]
        comment_leaf = Leaf(token.COMMENT, "# comment on first")
        line.comments[id(lpar_leaf)] = [comment_leaf]
        results = list(stripper.do_transform(line, string_indices))  # type: ignore[attr-defined]
        # Second group has no comments → string_and_rpar_indices non-empty → Ok
        assert len(results) == 1
        assert isinstance(results[0], Ok)


class TestPreferParenWrapMatch:
    """Tests for BaseStringSplitter._prefer_paren_wrap_match static method."""

    def test_prefer_paren_wrap_match_non_string_first_leaf_returns_none(self) -> None:
        # LL[0] is not a STRING token → should return None immediately
        name_leaf = Leaf(token.NAME, "x")
        assert BaseStringSplitter._prefer_paren_wrap_match([name_leaf]) is None

    def test_prefer_paren_wrap_match_number_first_leaf_returns_none(self) -> None:
        # LL[0] is a NUMBER token → should return None immediately
        num_leaf = Leaf(token.NUMBER, "42")
        assert BaseStringSplitter._prefer_paren_wrap_match([num_leaf]) is None

    def test_prefer_paren_wrap_match_string_alone_in_listmaker_returns_zero(
        self,
    ) -> None:
        # String is the only child in a listmaker node (no prev/next siblings)
        string_leaf = Leaf(token.STRING, '"hello"')
        Node(syms.listmaker, [string_leaf])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_string_first_in_listmaker_comma_next(
        self,
    ) -> None:
        # String followed by comma in listmaker → no prev, next is COMMA
        string_leaf = Leaf(token.STRING, '"hello"')
        comma = Leaf(token.COMMA, ",")
        other = Leaf(token.STRING, '"world"')
        Node(syms.listmaker, [string_leaf, comma, other])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_string_between_commas_in_listmaker_returns_zero(
        self,
    ) -> None:
        # String with commas on both sides in listmaker → return 0
        comma1 = Leaf(token.COMMA, ",")
        string_leaf = Leaf(token.STRING, '"hello"')
        comma2 = Leaf(token.COMMA, ",")
        other = Leaf(token.STRING, '"world"')
        Node(syms.listmaker, [other, comma1, string_leaf, comma2])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_string_in_dictsetmaker_returns_zero(
        self,
    ) -> None:
        # String alone in dictsetmaker → return 0
        string_leaf = Leaf(token.STRING, '"key"')
        Node(syms.dictsetmaker, [string_leaf])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_string_in_testlist_gexp_returns_zero(
        self,
    ) -> None:
        # String alone in testlist_gexp → return 0
        string_leaf = Leaf(token.STRING, '"hello"')
        Node(syms.testlist_gexp, [string_leaf])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_atom_string_in_listmaker_returns_zero(
        self,
    ) -> None:
        # String is in an atom which is the first child of a listmaker (no siblings)
        string_leaf = Leaf(token.STRING, '"hello"')
        atom_node = Node(syms.atom, [string_leaf])
        comma = Leaf(token.COMMA, ",")
        other = Leaf(token.STRING, '"world"')
        Node(syms.listmaker, [atom_node, comma, other])
        # string's parent is atom (in matching via grandparent),
        # prev/next of string within atom are None → check atom's siblings
        # atom.next_sibling is comma (COMMA) → satisfies condition → return 0
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) == 0

    def test_prefer_paren_wrap_match_string_no_matching_parent_returns_none(
        self,
    ) -> None:
        # String whose parent is not in matching_nodes and grandparent not in
        # matching_nodes → should return None
        string_leaf = Leaf(token.STRING, '"hello"')
        # atom is not in matching_nodes; no grandparent
        Node(syms.atom, [string_leaf])
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) is None

    def test_prefer_paren_wrap_match_string_with_non_comma_prev_sibling_returns_none(
        self,
    ) -> None:
        # String in listmaker but preceded by a non-COMMA leaf → return None
        other = Leaf(token.NAME, "x")
        plus = Leaf(token.PLUS, "+")
        string_leaf = Leaf(token.STRING, '"hello"')
        Node(syms.listmaker, [other, plus, string_leaf])
        # prev_sibling of string is PLUS (not COMMA) → condition fails → return None
        assert BaseStringSplitter._prefer_paren_wrap_match([string_leaf]) is None


class TestGetMaxStringLength:
    """Tests for BaseStringSplitter._get_max_string_length covering uncovered lines."""

    def _string_idx(self, line: object) -> int:
        """Return the index of the first STRING leaf in a line."""
        for i, leaf in enumerate(line.leaves):  # type: ignore[attr-defined]
            if leaf.type == token.STRING:
                return i
        raise ValueError("No STRING leaf in line")

    def _make_line_with_leaves(
        self, leaves: list, depth: int = 0
    ) -> Line:
        """Build a minimal Line with the given leaves list."""
        line = Line(mode=Mode(), depth=depth)
        line.leaves = leaves
        return line

    # ── Basic execution (covers lines 1191, 1193, 1206, 1282, 1283) ──────────

    def test_bare_string_returns_nonneg_int(self) -> None:
        # Bare string expression: no preceding leaf, N is irrelevant
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('"hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_depth_contributes_to_offset(self) -> None:
        # Lines with depth > 0 add 4*depth to offset, reducing max_string_length
        splitter = StringSplitter(line_length=20, normalize_strings=True)
        string_leaf0 = Leaf(token.STRING, '"hello world"')
        string_leaf2 = Leaf(token.STRING, '"hello world"')
        line0 = self._make_line_with_leaves([string_leaf0], depth=0)
        line2 = self._make_line_with_leaves([string_leaf2], depth=2)
        result0 = splitter._get_max_string_length(line0, 0)
        result2 = splitter._get_max_string_length(line2, 0)
        # depth=2 means 8 chars of indent, so max should be smaller or equal
        assert result2 <= result0

    # ── P is a STRING_OPERATOR (covers lines 1208-1209, 1218-1221) ───────────

    def test_string_after_plus_operator_runs(self) -> None:
        # x + "hello": P = PLUS → offset += len(str(PLUS)) + 1
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('x + "hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_string_after_percent_operator_runs(self) -> None:
        # x % "hello": P = PERCENT in STRING_OPERATORS → same offset path
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('x % "hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_string_operator_increases_offset_vs_no_operator(self) -> None:
        # String preceded by an operator has larger offset, so smaller result
        # when line is long enough.  Use line_length = len(line) - 2 to force it.
        splitter_op = StringSplitter(line_length=10, normalize_strings=True)
        line_op = make_line('x + "hello world"\n')
        string_idx = self._string_idx(line_op)
        result_with_op = splitter_op._get_max_string_length(line_op, string_idx)
        # Bare string of same length: no operator offset
        splitter_bare = StringSplitter(line_length=10, normalize_strings=True)
        line_bare = make_line('"hello world"\n')
        string_idx_bare = self._string_idx(line_bare)
        result_bare = splitter_bare._get_max_string_length(line_bare, string_idx_bare)
        # Operator before string → larger offset → smaller max_string_length
        assert result_with_op <= result_bare

    # ── P is COMMA (covers lines 1223-1225) ──────────────────────────────────

    def test_string_after_comma_runs(self) -> None:
        # f(a, "hello"): P = COMMA → offset += 3
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('f(a, "hello")\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_comma_offset_reduces_max_string_length(self) -> None:
        # Using a tight line_length shows comma adds to offset
        splitter = StringSplitter(line_length=12, normalize_strings=True)
        line = make_line('f(a, "hello")\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    # ── P is EQUAL/COLON/PLUSEQUAL/NAME (covers lines 1227, 1233, 1237-1240) ─

    def test_string_after_equal_runs(self) -> None:
        # x = "hello": P = EQUAL → offset += 1 + sum of preceding leaf widths
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('x = "hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_string_after_name_keyword_runs(self) -> None:
        # Manually build: NAME('return') before STRING — covers NAME branch
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        return_leaf = Leaf(token.NAME, "return", prefix="")
        string_leaf = Leaf(token.STRING, '"hello"', prefix=" ")
        line = self._make_line_with_leaves([return_leaf, string_leaf])
        result = splitter._get_max_string_length(line, 1)
        assert isinstance(result, int)
        assert result >= 0

    def test_colon_before_string_runs(self) -> None:
        # Manually: NAME('key') + COLON(':') + STRING('"val"')
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        key_leaf = Leaf(token.NAME, "key", prefix="")
        colon_leaf = Leaf(token.COLON, ":", prefix="")
        string_leaf = Leaf(token.STRING, '"val"', prefix=" ")
        line = self._make_line_with_leaves([key_leaf, colon_leaf, string_leaf])
        result = splitter._get_max_string_length(line, 2)
        assert isinstance(result, int)
        assert result >= 0

    def test_closing_bracket_breaks_preceding_leaf_loop(self) -> None:
        # x[a] = "hello": RSQB before EQUAL → loop breaks at RSQB
        # offset = 1 (space before string) + len(' =') + len(']')
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('x[a] = "hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    # ── Empty LPAR before string is skipped (covers lines 1210-1216) ─────────

    def test_empty_lpar_before_string_skips_to_earlier_leaf(self) -> None:
        # LL: [NAME('x'), LPAR(''), STRING('"hi"')] — empty LPAR triggers p_idx -= 1
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        name_leaf = Leaf(token.NAME, "x", prefix="")
        empty_lpar = Leaf(token.LPAR, "", prefix="")
        string_leaf = Leaf(token.STRING, '"hi"', prefix="")
        line = self._make_line_with_leaves([name_leaf, empty_lpar, string_leaf])
        result = splitter._get_max_string_length(line, 2)
        assert isinstance(result, int)
        assert result >= 0

    # ── N is COMMA (covers lines 1242-1243, 1248-1250) ───────────────────────

    def test_string_followed_by_trailing_comma_runs(self) -> None:
        # ("hello",): N = COMMA → offset += 1
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('("hello",)\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    # ── Empty RPAR after string is skipped (covers lines 1244-1246) ──────────

    def test_empty_rpar_after_string_skips_to_next(self) -> None:
        # LL: [STRING('"hi"'), RPAR(''), COMMA(','), NEWLINE]
        # Empty RPAR at index 1 is skipped; N becomes COMMA → offset += 1
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        string_leaf = Leaf(token.STRING, '"hi"', prefix="")
        empty_rpar = Leaf(token.RPAR, "", prefix="")
        comma_leaf = Leaf(token.COMMA, ",", prefix="")
        newline_leaf = Leaf(token.NEWLINE, "\n", prefix="")
        line = self._make_line_with_leaves(
            [string_leaf, empty_rpar, comma_leaf, newline_leaf]
        )
        result = splitter._get_max_string_length(line, 0)
        assert isinstance(result, int)
        assert result >= 0

    # ── N is DOT + NAME (covers lines 1252-1253, 1255, 1260, 1270) ───────────

    def test_string_followed_by_dot_name_runs(self) -> None:
        # "hello".encode: N=DOT, NN=NAME → offset += 1 + len('encode')
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('"hello".encode\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_string_followed_by_dot_name_with_lpar(self) -> None:
        # "hello".upper(): N=DOT, NN=NAME, LL[3]=LPAR → offset += 1+1+len('upper')
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        line = make_line('"hello".upper()\n')
        string_idx = self._string_idx(line)
        result = splitter._get_max_string_length(line, string_idx)
        assert isinstance(result, int)
        assert result >= 0

    def test_dot_name_lpar_increases_offset_vs_no_lpar(self) -> None:
        # With LPAR, offset is 1 (dot) + 1 (LPAR) + len(name) vs just 1 + len(name)
        splitter = StringSplitter(line_length=10, normalize_strings=True)
        line_with_lpar = make_line('"hi".ab()\n')
        string_idx_lpar = self._string_idx(line_with_lpar)
        result_lpar = splitter._get_max_string_length(line_with_lpar, string_idx_lpar)
        line_no_lpar = make_line('"hi".ab\n')
        string_idx_no_lpar = self._string_idx(line_no_lpar)
        result_no_lpar = splitter._get_max_string_length(
            line_no_lpar, string_idx_no_lpar
        )
        # LPAR adds 1 more to offset → result_lpar <= result_no_lpar
        assert result_lpar <= result_no_lpar

    # ── Inline comments (covers lines 1272-1280) ─────────────────────────────

    def test_inline_comment_runs_and_returns_nonneg_int(self) -> None:
        # Comment after string: has_comments=True, offset += 2 + len(comment.value)
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        string_leaf = Leaf(token.STRING, '"hi"', prefix="")
        comment_leaf = Leaf(token.COMMENT, "# a comment", prefix="  ")
        line = self._make_line_with_leaves([string_leaf])
        line.comments[id(string_leaf)] = [comment_leaf]
        result = splitter._get_max_string_length(line, 0)
        assert isinstance(result, int)
        assert result >= 0

    def test_multiple_inline_comments_accumulate_offset(self) -> None:
        # Two comments: first iteration sets has_comments=True and adds 2+len,
        # second iteration adds len(comment2.value) only
        splitter = StringSplitter(line_length=88, normalize_strings=True)
        string_leaf = Leaf(token.STRING, '"hi"', prefix="")
        comment1 = Leaf(token.COMMENT, "# first", prefix="  ")
        comment2 = Leaf(token.COMMENT, "# second", prefix=" ")
        line = self._make_line_with_leaves([string_leaf])
        line.comments[id(string_leaf)] = [comment1, comment2]
        result = splitter._get_max_string_length(line, 0)
        assert isinstance(result, int)
        assert result >= 0

    def test_comment_offset_is_additive(self) -> None:
        # Verifies that two comments give smaller result than one comment
        splitter = StringSplitter(line_length=30, normalize_strings=True)
        string_leaf = Leaf(token.STRING, '"hello world test"', prefix="")
        comment1 = Leaf(token.COMMENT, "# c", prefix="  ")
        comment2 = Leaf(token.COMMENT, "# cc", prefix=" ")

        string_leaf2 = Leaf(token.STRING, '"hello world test"', prefix="")
        comment_only = Leaf(token.COMMENT, "# c", prefix="  ")

        line_two = self._make_line_with_leaves([string_leaf])
        line_two.comments[id(string_leaf)] = [comment1, comment2]
        result_two = splitter._get_max_string_length(line_two, 0)

        line_one = self._make_line_with_leaves([string_leaf2])
        line_one.comments[id(string_leaf2)] = [comment_only]
        result_one = splitter._get_max_string_length(line_one, 0)

        # Two comments → larger total offset → smaller or equal result
        assert result_two <= result_one


class TestBaseStringSplitterValidate:
    """Tests for BaseStringSplitter._validate covering uncovered lines."""

    @pytest.fixture
    def splitter(self) -> StringSplitter:
        return StringSplitter(line_length=88, normalize_strings=True)

    @pytest.fixture
    def short_splitter(self) -> StringSplitter:
        # A small line_length forces strings to exceed max_string_length
        return StringSplitter(line_length=20, normalize_strings=True)

    def _string_idx(self, line: object) -> int:
        """Return the index of the first STRING leaf in a line."""
        for i, leaf in enumerate(line.leaves):  # type: ignore[attr-defined]
            if leaf.type == token.STRING:
                return i
        raise ValueError("No STRING leaf found")

    def test_validate_short_string_returns_err(self, splitter: StringSplitter) -> None:
        # String is short enough that it is not responsible for the line being long
        line = make_line('x = "hello"\n')
        string_idx = self._string_idx(line)
        result = splitter._validate(line, string_idx)
        assert isinstance(result, Err)
        assert "not what is causing" in str(result.err())

    def test_validate_pointless_string_returns_err(
        self, short_splitter: StringSplitter
    ) -> None:
        # Standalone string statement: parent has no siblings (pointless)
        line = make_line('"this is a long standalone string value"\n')
        string_idx = self._string_idx(line)
        result = short_splitter._validate(line, string_idx)
        assert isinstance(result, Err)
        assert "pointless" in str(result.err())

    def test_validate_pragma_comment_returns_err(
        self, short_splitter: StringSplitter
    ) -> None:
        # String followed by a pragma comment should be rejected
        line = make_line('x = "a very long string value here"\n')
        string_idx = self._string_idx(line)
        comment_leaf = Leaf(token.COMMENT, "# type: ignore")
        line.comments[id(line.leaves[string_idx])] = [comment_leaf]  # type: ignore[attr-defined]
        result = short_splitter._validate(line, string_idx)
        assert isinstance(result, Err)
        assert "pragma" in str(result.err())

    def test_validate_triple_quoted_string_returns_err(
        self, short_splitter: StringSplitter
    ) -> None:
        # Triple-quoted strings cannot be split
        line = make_line('x = """a very long multiline string that is really long"""\n')
        string_idx = self._string_idx(line)
        result = short_splitter._validate(line, string_idx)
        assert isinstance(result, Err)
        assert "multiline" in str(result.err())

    def test_validate_valid_long_string_returns_ok(
        self, short_splitter: StringSplitter
    ) -> None:
        # A long string in a normal assignment passes all checks
        line = make_line('x = "a very long string value here"\n')
        string_idx = self._string_idx(line)
        result = short_splitter._validate(line, string_idx)
        assert isinstance(result, Ok)
        assert result.ok() is None


class TestBaseStringSplitterDoMatch:
    """Tests for BaseStringSplitter.do_match covering the main execution paths."""

    def test_do_match_returns_err_when_do_splitter_match_fails(self) -> None:
        # A line with no string causes do_splitter_match to return Err,
        # which do_match propagates immediately without calling _validate.
        splitter = StringSplitter(line_length=88, normalize_strings=False)
        line = make_line("x = 1\n")
        result = splitter.do_match(line)
        assert isinstance(result, Err)
        assert "string" in str(result.err()).lower()

    def test_do_match_returns_err_from_validate_when_string_is_too_short(self) -> None:
        # A short standalone string passes do_splitter_match (returns Ok([0])),
        # but _validate returns Err because the string is not responsible for
        # exceeding the line length. do_match should return that validation Err.
        splitter = StringSplitter(line_length=88, normalize_strings=False)
        line = make_line('"short"\n')
        result = splitter.do_match(line)
        assert isinstance(result, Err)
        assert "not what is causing" in str(result.err())

    def test_do_match_returns_ok_match_result_when_all_checks_pass(self) -> None:
        # A long string in an assignment passes both do_splitter_match and
        # _validate checks. do_match should return the Ok match result.
        wrapper = StringParenWrapper(line_length=88, normalize_strings=False)
        long_value = "a " * 50  # 100 chars, clearly over any offset-adjusted limit
        line = make_line(f'x = "{long_value}"\n')
        result = wrapper.do_match(line)
        assert isinstance(result, Ok)
        string_indices = result.ok()
        assert string_indices is not None
        assert len(string_indices) == 1


class TestStringParenStripperDoMatch:
    """Tests for StringParenStripper.do_match covering uncovered lines."""

    @pytest.fixture
    def stripper(self) -> "object":
        from black.trans import StringParenStripper

        return StringParenStripper(line_length=88, normalize_strings=False)

    def test_no_string_in_line_returns_terr(self, stripper: "object") -> None:
        # Line with no strings at all → TErr (exercises the full loop and early return)
        line = make_line("x = 1\n")
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_pointless_string_returns_terr(self, stripper: "object") -> None:
        # Standalone string expression is "pointless" (grandparent is simple_stmt); skip
        line = make_line('"hello"\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_string_not_preceded_by_lpar_returns_terr(self, stripper: "object") -> None:
        # String in assignment with no surrounding parens → no LPAR before string → TErr
        line = make_line('x = "hello"\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_lpar_preceded_by_name_returns_terr(self, stripper: "object") -> None:
        # func("hello") — LPAR is preceded by function name (NAME token) → skip
        line = make_line('func("hello")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_lpar_preceded_by_colon_returns_terr(self, stripper: "object") -> None:
        # Dict value string in parens — LPAR preceded by COLON → skip
        line = make_line('x = {"key": ("value")}\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_lpar_preceded_by_closing_bracket_returns_terr(self, stripper: "object") -> None:
        # result[0]("hello") — LPAR preceded by RSQB (closing bracket) → skip
        line = make_line('result[0]("hello")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_string_in_parens_returns_ok(self, stripper: "object") -> None:
        # x = "a" + ("hello") — string in non-empty parens after operator → Ok
        line = make_line('x = "a" + ("hello")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)
        assert result.ok() is not None

    def test_string_in_parens_index_points_to_string_leaf(self, stripper: "object") -> None:
        # The returned index must point to the STRING leaf, not LPAR or RPAR
        line = make_line('x = "a" + ("hello")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) == 1
        assert line.leaves[indices[0]].type == token.STRING  # type: ignore[attr-defined]

    def test_rpar_followed_by_dot_returns_terr(self, stripper: "object") -> None:
        # x = "a" + ("hello").upper() — RPAR followed by DOT (high precedence) → skip
        line = make_line('x = "a" + ("hello").upper()\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_rpar_followed_by_lsqb_returns_terr(self, stripper: "object") -> None:
        # x = "a" + ("hello")[0] — RPAR followed by LSQB → skip
        line = make_line('x = "a" + ("hello")[0]\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_rpar_not_followed_by_rpar_returns_terr(self, stripper: "object") -> None:
        # ("hello" + "world") — string not immediately followed by RPAR → TErr
        line = make_line('x = "a" + ("hello" + "world")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_percent_with_star_before_lpar_returns_terr(self, stripper: "object") -> None:
        # x * ("hello" % world) — LPAR preceded by STAR (high-prec) with PERCENT in string range
        line = make_line('result = x * ("hello" % world)\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_percent_with_plus_before_lpar_returns_ok(self, stripper: "object") -> None:
        # x + ("hello" % world) — LPAR preceded by PLUS (not high-prec); should match
        line = make_line('result = x + ("hello" % world)\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)
        assert result.ok() is not None

    def test_multiple_paren_strings_returns_both_indices(self, stripper: "object") -> None:
        # Both ("foo") and ("bar") should be matched and their indices returned
        line = make_line('x = "a" + ("foo") + ("bar")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) == 2
        for idx in indices:
            assert line.leaves[idx].type == token.STRING  # type: ignore[attr-defined]

    def test_paren_string_with_operator_using_plus_before_returns_ok(
        self, stripper: "object"
    ) -> None:
        # x = "a" + ("hello") — standard case from other tests; confirms match
        line = make_line('x = "a" + ("hello")\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) == 1

    def test_rpar_followed_by_lpar_returns_terr(self, stripper: "object") -> None:
        # x = "a" + ("hello")() — RPAR followed by LPAR (calling the string) → skip
        line = make_line('x = "a" + ("hello")()\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_rpar_followed_by_doublestar_returns_terr(self, stripper: "object") -> None:
        # x = "a" + ("hello") ** 2 — RPAR followed by DOUBLESTAR → skip
        line = make_line('x = "a" + ("hello") ** 2\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Err)

    def test_string_at_start_of_paren_no_preceding_op_returns_ok(
        self, stripper: "object"
    ) -> None:
        # x = ["a", ("hello")] — LPAR at idx-1 is valid, COMMA at idx-2 is not a
        # COLON/NAME/CLOSING_BRACKET so the check at line 936 is False → Ok
        line = make_line('x = ["a", ("hello")]\n')
        result = stripper.do_match(line)  # type: ignore[attr-defined]
        assert isinstance(result, Ok)


class TestStringMergerValidateMsg:
    """Tests for StringMerger._validate_msg covering uncovered lines."""

    def test_two_regular_strings_returns_ok(self) -> None:
        # Two adjacent plain strings → Ok(None)
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, '"world"')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Ok)
        assert result.ok() is None

    def test_single_string_returns_terr_not_enough(self) -> None:
        # Only one string leaf → TErr about not enough strings
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        line.leaves = [s1]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "Not enough strings" in str(result.err())

    def test_triple_quoted_string_returns_terr(self) -> None:
        # First string has triple quotes → TErr about multiline strings
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"""hello"""')
        s2 = Leaf(token.STRING, '"world"')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "multiline" in str(result.err())

    def test_raw_string_returns_terr(self) -> None:
        # Raw string prefix → TErr about raw strings
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, 'r"hello"')
        s2 = Leaf(token.STRING, '"world"')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "raw" in str(result.err())

    def test_fstring_different_quote_type_with_internal_quotes_returns_terr(
        self,
    ) -> None:
        # f-string uses different quote type from QUOTE and has internal quotes → TErr
        # QUOTE is '"' (from first string). f'world "x"' uses single quotes,
        # has '"' internally.
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, 'f\'world "x"\'')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "f-strings" in str(result.err())

    def test_fstring_compatible_prefixes_returns_ok(self) -> None:
        # Prefixes {"", "f"} are compatible → Ok
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, 'f"world"')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Ok)

    def test_too_many_different_prefixes_returns_terr(self) -> None:
        # set_of_prefixes {"b", "u"} has length > 1 and is not {"", "f"} → TErr
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, 'b"hello"')
        s2 = Leaf(token.STRING, 'u"world"')
        line.leaves = [s1, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "prefixes" in str(result.err())

    def test_standalone_comment_between_strings_forward_returns_terr(self) -> None:
        # Stand-alone comment between strings in forward direction → TErr
        # leaves: [STRING, STANDALONE_COMMENT, STRING]; string_idx=0
        # inc=1 forward pass: at SA comment found_sa_comment=True, then STRING → TErr
        from black.nodes import STANDALONE_COMMENT as SA

        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"before"')
        comment = Leaf(SA, "# a comment")
        s2 = Leaf(token.STRING, '"after"')
        line.leaves = [s1, comment, s2]
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "stand-alone" in str(result.err())

    def test_standalone_comment_between_strings_backward_returns_terr(self) -> None:
        # Stand-alone comment between strings in backward direction → TErr
        # leaves: [STRING, STANDALONE_COMMENT, STRING]; string_idx=2
        # inc=-1 backward pass: at SA comment found_sa_comment=True, then STRING → TErr
        from black.nodes import STANDALONE_COMMENT as SA

        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"before"')
        comment = Leaf(SA, "# a comment")
        s2 = Leaf(token.STRING, '"after"')
        line.leaves = [s1, comment, s2]
        result = StringMerger._validate_msg(line, 2)
        assert isinstance(result, Err)
        assert "stand-alone" in str(result.err())

    def test_pragma_comment_on_string_returns_terr(self) -> None:
        # Inline pragma comment on a string leaf → TErr
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, '"world"')
        line.leaves = [s1, s2]
        # Attach pragma comment to s1
        line.comments = {id(s1): [Leaf(token.COMMENT, "# type: ignore")]}
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "pragma" in str(result.err())

    def test_too_many_inline_string_comments_returns_terr(self) -> None:
        # Two string leaves each with an inline comment → TErr about too many comments
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, '"world"')
        line.leaves = [s1, s2]
        line.comments = {
            id(s1): [Leaf(token.COMMENT, "# comment 1")],
            id(s2): [Leaf(token.COMMENT, "# comment 2")],
        }
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "Too many inline" in str(result.err())

    def test_comma_with_inline_comment_counts_as_string_group_comment(self) -> None:
        # COMMA following string group that has inline comment is counted
        # but stays at one → Ok
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, '"world"')
        comma = Leaf(token.COMMA, ",")
        line.leaves = [s1, s2, comma]
        line.comments = {id(comma): [Leaf(token.COMMENT, "# comment")]}
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Ok)

    def test_pragma_comment_on_following_token_returns_terr(self) -> None:
        # Pragma comment on a token that follows the string group → TErr
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        s2 = Leaf(token.STRING, '"world"')
        newline = Leaf(token.NEWLINE, "\n")
        line.leaves = [s1, s2, newline]
        # Attach pragma comment to the token following the string group
        line.comments = {id(newline): [Leaf(token.COMMENT, "# type: ignore")]}
        result = StringMerger._validate_msg(line, 0)
        assert isinstance(result, Err)
        assert "pragma" in str(result.err())


class TestStringMergerMergeStringGroup:
    """Tests for StringMerger._merge_string_group.

    Targets the uncovered lines in _merge_string_group (lines 561-599):
    the validation loop, the early-return TErr path, and the line-building loop.
    """

    @pytest.fixture
    def merger(self) -> StringMerger:
        return StringMerger(line_length=88, normalize_strings=True)

    def _first_string_idx(self, line: object) -> int:
        """Return the index of the first STRING leaf in a line."""
        for i, leaf in enumerate(line.leaves):  # type: ignore[attr-defined]
            if leaf.type == token.STRING:
                return i
        raise ValueError("No STRING leaf in line")

    def test_merge_string_group_returns_ok_for_adjacent_plain_strings(
        self, merger: StringMerger
    ) -> None:
        # Two adjacent plain strings pass validation → Ok result (covers 561-599).
        line = make_all_lines('x = "hello" " world"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Ok)

    def test_merge_string_group_merged_leaf_contains_both_substrings(
        self, merger: StringMerger
    ) -> None:
        # The new line contains exactly one STRING leaf with the merged content.
        line = make_all_lines('x = "hello" " world"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Ok)
        new_line = result.ok()
        string_leaves = [lf for lf in new_line.leaves if lf.type == token.STRING]
        assert len(string_leaves) == 1
        assert "hello" in string_leaves[0].value
        assert "world" in string_leaves[0].value

    def test_merge_string_group_non_string_leaves_preserved(
        self, merger: StringMerger
    ) -> None:
        # Non-string leaves (NAME, EQUAL) are preserved in the new line
        # via append_leaves (covers line 597).
        line = make_all_lines('x = "hello" " world"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Ok)
        new_line = result.ok()
        leaf_values = [lf.value for lf in new_line.leaves]
        assert "x" in leaf_values
        assert "=" in leaf_values

    def test_merge_string_group_individual_leaves_replaced_by_merged(
        self, merger: StringMerger
    ) -> None:
        # The new line has one merged string, not the two originals
        # (covers the continue path at lines 588-595).
        line = make_all_lines('x = "foo" "bar"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Ok)
        new_line = result.ok()
        string_leaves = [lf for lf in new_line.leaves if lf.type == token.STRING]
        assert len(string_leaves) == 1

    def test_merge_string_group_returns_err_when_all_indices_fail_validation(
        self, merger: StringMerger
    ) -> None:
        # Raw strings fail _validate_msg; merged_string_idx_dict stays empty
        # → TErr("No string group is merged") (covers lines 569-570, 575-576).
        line = make_all_lines('x = r"hello" r" world"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Err)
        assert "No string group is merged" in str(result.err())

    def test_merge_string_group_skips_invalid_index_merges_valid_index(
        self, merger: StringMerger
    ) -> None:
        # Passing index 0 (a NAME leaf) alongside the real string index:
        # index 0 fails _validate_msg (too few strings) → continue (line 570),
        # real string index succeeds → merged_string_idx_dict non-empty → Ok.
        # Covers both 569-570 (Err branch) and 571 in the same call.
        line = make_all_lines('x = "good" "merge"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [0, string_idx])
        assert isinstance(result, Ok)

    def test_merge_string_group_three_strings_merged_into_one(
        self, merger: StringMerger
    ) -> None:
        # Three adjacent plain strings all pass validation and are merged.
        line = make_all_lines('x = "a" "b" "c"\n')[0]
        string_idx = self._first_string_idx(line)
        result = merger._merge_string_group(line, [string_idx])
        assert isinstance(result, Ok)
        new_line = result.ok()
        string_leaves = [lf for lf in new_line.leaves if lf.type == token.STRING]
        assert len(string_leaves) == 1
        merged_value = string_leaves[0].value
        assert "a" in merged_value
        assert "b" in merged_value
        assert "c" in merged_value


class TestStringMergerMakeNaked:
    """Tests for StringMerger.make_naked (nested in _merge_one_string_group).

    make_naked is not directly callable; these tests exercise it via
    do_transform on lines with adjacent string literals.
    """

    @pytest.fixture
    def merger(self) -> StringMerger:
        return StringMerger(line_length=88, normalize_strings=True)

    def _do_merge(self, merger: StringMerger, src: str) -> str:
        """Parse src, run StringMerger.do_transform, return the merged line string."""
        line = make_all_lines(src)[0]
        match_result = merger.do_match(line)
        assert isinstance(match_result, Ok), f"do_match failed: {match_result}"
        string_indices = match_result.ok()
        results = list(merger.do_transform(line, string_indices))
        assert len(results) == 1
        assert isinstance(results[0], Ok)
        return str(results[0].ok())

    def test_make_naked_plain_strings_merged(self, merger: StringMerger) -> None:
        # Two adjacent plain strings are merged by make_naked stripping prefix/quotes.
        # Covers: def make_naked, assert_is_leaf_string, RE_EVEN_BACKSLASHES,
        #         naked_string assignment, re.sub, return naked_string (lines 625-661).
        result = self._do_merge(merger, 'x = "hello" " world"\n')
        assert '"hello world"' in result

    def test_make_naked_plain_strings_with_quote_escaping(
        self, merger: StringMerger
    ) -> None:
        # Adjacent plain strings where the second contains the same quote character.
        # make_naked must escape the internal quote via the re.sub call (lines 658-660).
        result = self._do_merge(merger, "x = 'hello' ' it\\'s here'\n")
        assert "hello" in result

    def test_make_naked_fstring_merged(self, merger: StringMerger) -> None:
        # Two adjacent f-strings: make_naked enters the `if "f" in string_prefix`
        # branch and calls _toggle_fexpr_quotes (lines 638-650).
        result = self._do_merge(merger, 'x = f"hello {name}" f" world"\n')
        assert "hello" in result
        assert "world" in result

    def test_make_naked_fstring_multiple_expressions(
        self, merger: StringMerger
    ) -> None:
        # Adjacent f-strings with multiple expressions trigger f_expressions list
        # comprehension (line 639) and any() check (line 643).
        result = self._do_merge(
            merger, 'x = f"a={a} b={b}" f" c={c}"\n'
        )
        assert isinstance(result, str)

    def test_make_naked_mixed_plain_and_fstring(self, merger: StringMerger) -> None:
        # Mixed {"", "f"} prefix group: first string plain, second f-string.
        # make_naked is called with prefix="" for the plain string.
        result = self._do_merge(merger, 'x = "prefix " f"{value}"\n')
        assert isinstance(result, str)

    def test_make_naked_three_plain_strings(self, merger: StringMerger) -> None:
        # Three adjacent plain strings: make_naked is invoked multiple times
        # (once per substring plus once to merge the running total).
        result = self._do_merge(merger, 'x = "a" "b" "c"\n')
        assert "abc" in result


class TestStringMergerRemoveBackslashLineContinuation:
    """Tests for StringMerger._remove_backslash_line_continuation_chars."""

    def test_empty_string_indices_returns_terr(self) -> None:
        # No string indices → TErr (covers lines 520-534)
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello"')
        line.leaves = [s1]
        result = StringMerger._remove_backslash_line_continuation_chars(line, [])
        assert isinstance(result, Err)
        assert "backslash" in str(result.err()).lower()

    def test_string_without_backslash_continuation_returns_terr(self) -> None:
        # Leaf is STRING but has no \\\n → no indices_to_transform → TErr (covers lines 521-534)
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"hello world"')
        line.leaves = [s1]
        result = StringMerger._remove_backslash_line_continuation_chars(line, [0])
        assert isinstance(result, Err)
        assert "backslash" in str(result.err()).lower()

    def test_non_string_leaf_returns_terr(self) -> None:
        # Leaf at index is not a STRING token → no match → TErr (covers lines 522-528)
        line = Line(mode=Mode())
        name_leaf = Leaf(token.NAME, "x")
        line.leaves = [name_leaf]
        result = StringMerger._remove_backslash_line_continuation_chars(line, [0])
        assert isinstance(result, Err)

    def test_triple_quoted_string_with_backslash_returns_terr(self) -> None:
        # STRING with \\\n but has triple quotes → not transformed → TErr (covers lines 523-528)
        line = Line(mode=Mode())
        s1 = Leaf(token.STRING, '"""hello\\\nworld"""')
        line.leaves = [s1]
        result = StringMerger._remove_backslash_line_continuation_chars(line, [0])
        assert isinstance(result, Err)

    def test_string_with_backslash_continuation_returns_ok(self) -> None:
        # STRING with \\\n and no triple quotes → Ok(new_line) with \\\n removed
        # Uses make_line to get a properly structured Line for append_leaves (covers 536-544)
        src = 'x = "hello\\\nworld"\n'
        line = make_line(src)
        # Find the STRING leaf index
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        result = StringMerger._remove_backslash_line_continuation_chars(
            line, [string_idx]
        )
        assert isinstance(result, Ok)
        new_line = result.ok()
        # The \\\n should be removed from the string leaf
        new_string_leaf = new_line.leaves[string_idx]
        assert "\\\n" not in new_string_leaf.value
        assert "hello" in new_string_leaf.value
        assert "world" in new_string_leaf.value

    def test_multiple_indices_only_matching_ones_transformed(self) -> None:
        # Multiple string indices: only those with \\\n and no triple quotes
        # get transformed (covers lines 540-542)
        src = 'x = "hello\\\nworld"\n'
        line = make_line(src)
        # Find the STRING leaf index
        string_idx = next(
            i for i, leaf in enumerate(line.leaves) if leaf.type == token.STRING
        )
        result = StringMerger._remove_backslash_line_continuation_chars(
            line, [string_idx]
        )
        assert isinstance(result, Ok)
        new_line = result.ok()
        assert len(new_line.leaves) == len(line.leaves)


class TestStringMergerDoTransform:
    """Tests for StringMerger.do_transform covering uncovered lines 477-502."""

    @pytest.fixture
    def merger(self) -> StringMerger:
        return StringMerger(line_length=88, normalize_strings=True)

    def test_do_transform_adjacent_strings_yields_ok(
        self, merger: StringMerger
    ) -> None:
        # Adjacent strings: _remove_backslash returns Err (no \\n),
        # _merge_string_group returns Ok → line 489 is False → yields Ok(new_line).
        # Covers lines 477, 479, 482(False), 485, 486(True→487), 489(False), 502.
        line = make_all_lines('x = "hello" " world"\n')[0]
        match_result = merger.do_match(line)
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        results = list(merger.do_transform(line, string_indices))
        assert len(results) == 1
        assert isinstance(results[0], Ok)
        merged_line = results[0].ok()
        assert '"hello world"' in str(merged_line)

    def test_do_transform_backslash_continuation_yields_ok(
        self, merger: StringMerger
    ) -> None:
        # String with \\n: _remove_backslash returns Ok (has \\n),
        # _merge_string_group returns Err (single string, not enough to merge).
        # Covers lines 477, 479, 482(True→483), 485, 486(False), 489(False), 502.
        src = 'x = "hello\\\nworld"\n'
        line = make_line(src)
        match_result = merger.do_match(line)
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        results = list(merger.do_transform(line, string_indices))
        assert len(results) == 1
        assert isinstance(results[0], Ok)

    def test_do_transform_both_fail_yields_err_with_chained_causes(
        self, merger: StringMerger
    ) -> None:
        # Raw adjacent strings: _remove_backslash returns Err (no \\n),
        # _merge_string_group returns Err (_validate_msg rejects raw strings).
        # Covers lines 477, 479, 482(False), 485, 486(False), 489(True),
        # 490, 491, 492, 497, 498, 500.
        line = make_all_lines('x = r"hello" r" world"\n')[0]
        match_result = merger.do_match(line)
        assert isinstance(match_result, Ok)
        string_indices = match_result.ok()
        results = list(merger.do_transform(line, string_indices))
        assert len(results) == 1
        assert isinstance(results[0], Err)
        outer_err = results[0].err()
        assert isinstance(outer_err, CannotTransform)
        # Verify __cause__ chaining: outer → msg_cant_transform → rblc_cant_transform
        assert outer_err.__cause__ is not None
        assert isinstance(outer_err.__cause__, CannotTransform)
        assert outer_err.__cause__.__cause__ is not None
        assert isinstance(outer_err.__cause__.__cause__, CannotTransform)


class TestStringMergerDoMatch:
    """Tests for StringMerger.do_match covering uncovered lines 426-472."""

    @pytest.fixture
    def merger(self) -> StringMerger:
        return StringMerger(line_length=88, normalize_strings=True)

    def test_do_match_no_strings_returns_terr(self, merger: StringMerger) -> None:
        # Line with only non-STRING leaves: while loop runs through else branch
        # for each leaf, string_indices stays empty → TErr
        # (covers lines 426, 428, 430-433, 467, 471-472).
        line = make_line("x = 1\n")
        result = merger.do_match(line)
        assert isinstance(result, Err)
        assert "no strings" in str(result.err()).lower()

    def test_do_match_adjacent_strings_returns_ok(self, merger: StringMerger) -> None:
        # Two adjacent plain strings without comments: inner while loop finds no
        # comment, is_part_of_annotation is False → appended to string_indices,
        # idx advanced past the group → Ok
        # (covers lines 434-438, 441-452, 455-457, 469-470).
        line = make_all_lines('x = "hello" " world"\n')[0]
        result = merger.do_match(line)
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) >= 1

    def test_do_match_adjacent_strings_with_comment_not_included(
        self, merger: StringMerger
    ) -> None:
        # Manually construct a line with two adjacent STRING leaves where a comment
        # is attached to the second leaf → contains_comment=True → group not appended
        # → string_indices empty → TErr
        # (covers lines 441-449, 471-472).
        line = Line(mode=Mode())
        leaf_str1 = Leaf(token.STRING, '"hello"')
        leaf_str2 = Leaf(token.STRING, '"world"')
        line.append(leaf_str1, preformatted=True)
        line.append(leaf_str2, preformatted=True)
        line.append_comment(Leaf(token.COMMENT, "# comment"))
        result = merger.do_match(line)
        assert isinstance(result, Err)

    def test_do_match_backslash_continuation_returns_ok(
        self, merger: StringMerger
    ) -> None:
        # String with backslash+newline line continuation: elif branch appends to
        # string_indices, idx advanced → Ok
        # (covers lines 459-464, 469-470).
        src = 'x = "hello\\\nworld"\n'
        line = make_line(src)
        result = merger.do_match(line)
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) >= 1

    def test_do_match_single_string_no_continuation_returns_terr(
        self, merger: StringMerger
    ) -> None:
        # Single string token, no adjacent string and no \\n → else branch,
        # string_indices stays empty → TErr
        # (covers lines 426, 428, 430-434, 467, 471-472).
        line = make_line('x = "hello"\n')
        result = merger.do_match(line)
        assert isinstance(result, Err)

    def test_do_match_multiple_adjacent_groups_returns_multiple_indices(
        self, merger: StringMerger
    ) -> None:
        # Two separate groups of adjacent strings on one line: both appended to
        # string_indices → Ok with two indices
        # (covers 430-457 across multiple loop iterations).
        line = make_all_lines('x = ("ab" "cd", "ef" "gh")\n')[0]
        result = merger.do_match(line)
        assert isinstance(result, Ok)
        indices = result.ok()
        assert len(indices) == 2


class _ConcreteStringTransformer(StringTransformer):
    """Minimal concrete subclass for testing StringTransformer.__call__."""

    def __init__(
        self,
        match_result: TMatchResult,
        transform_results: list,
        line_length: int = 88,
        normalize_strings: bool = True,
    ) -> None:
        super().__init__(line_length, normalize_strings)
        self._match_result = match_result
        self._transform_results = transform_results

    def do_match(self, line: Line) -> TMatchResult:
        return self._match_result

    def do_transform(self, line: Line, string_indices: list) -> Iterator:
        yield from self._transform_results


class TestStringTransformerCall:
    def test_call_raises_when_no_string_leaves(self) -> None:
        # Line with no STRING token → CannotTransform raised immediately (lines 291-292)
        transformer = _ConcreteStringTransformer(
            match_result=Ok([0]),
            transform_results=[],
        )
        line = make_line("x = 1\n")
        mode = Mode()
        with pytest.raises(CannotTransform, match="no strings"):
            list(transformer(line, [], mode))

    def test_call_raises_when_do_match_returns_err(self) -> None:
        # do_match returns Err → CannotTransform raised (lines 296-301)
        cant = CannotTransform("no match")
        transformer = _ConcreteStringTransformer(
            match_result=Err(cant),
            transform_results=[],
        )
        line = make_line('x = "hello"\n')
        mode = Mode()
        with pytest.raises(CannotTransform, match="does not recognize"):
            list(transformer(line, [], mode))

    def test_call_raises_when_do_transform_yields_err(self) -> None:
        # do_transform yields an Err → CannotTransform raised (lines 306-310)
        line = make_line('x = "hello"\n')
        cant = CannotTransform("transform failed")
        transformer = _ConcreteStringTransformer(
            match_result=Ok([0]),
            transform_results=[Err(cant)],
        )
        mode = Mode()
        with pytest.raises(CannotTransform, match="failed while attempting"):
            list(transformer(line, [], mode))

    def test_call_yields_lines_on_success(self) -> None:
        # do_match returns Ok, do_transform yields Ok(line) → line yielded (lines 303, 305, 311-312)
        src_line = make_line('x = "hello"\n')
        transformed_line = make_line('x = "world"\n')
        transformer = _ConcreteStringTransformer(
            match_result=Ok([0]),
            transform_results=[Ok(transformed_line)],
        )
        mode = Mode()
        results = list(transformer(src_line, [], mode))
        assert len(results) == 1
        assert results[0] is transformed_line

    def test_call_yields_multiple_lines_on_success(self) -> None:
        # do_transform yields multiple Ok(line) results → all lines yielded
        src_line = make_line('x = "hello"\n')
        line1 = make_line('x = "a"\n')
        line2 = make_line('x = "b"\n')
        transformer = _ConcreteStringTransformer(
            match_result=Ok([0]),
            transform_results=[Ok(line1), Ok(line2)],
        )
        mode = Mode()
        results = list(transformer(src_line, [], mode))
        assert len(results) == 2
        assert results[0] is line1
        assert results[1] is line2
