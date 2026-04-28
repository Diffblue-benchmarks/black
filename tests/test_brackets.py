"""Unit tests for black/brackets.py"""

import pytest
from blib2to3.pytree import Leaf, Node
from blib2to3.pgen2 import token

from black.brackets import (
    BracketTracker,
    BracketMatchError,
    is_split_after_delimiter,
    is_split_before_delimiter,
    max_delimiter_priority_in_atom,
    get_leaves_inside_matching_brackets,
    COMMA_PRIORITY,
    DOT_PRIORITY,
    COMPREHENSION_PRIORITY,
    TERNARY_PRIORITY,
    LOGIC_PRIORITY,
    STRING_PRIORITY,
    COMPARATOR_PRIORITY,
    MATH_PRIORITIES,
)
from black.nodes import syms, OPENING_BRACKETS, CLOSING_BRACKETS


def make_leaf(leaf_type: int, value: str, parent_type: int | None = None) -> Leaf:
    """Helper to create a Leaf, optionally with a parent Node."""
    leaf = Leaf(leaf_type, value)
    if parent_type is not None:
        node = Node(parent_type, [leaf])
    return leaf


class TestBracketTrackerMark:
    def test_mark_comment_returns_early(self):
        bt = BracketTracker()
        leaf = Leaf(token.COMMENT, "# comment")
        bt.mark(leaf)
        # Should return early - nothing changes
        assert bt.depth == 0
        assert not bt.delimiters
        assert bt.previous is None

    def test_mark_opening_bracket_increments_depth(self):
        bt = BracketTracker()
        leaf = Leaf(token.LPAR, "(")
        bt.mark(leaf)
        assert bt.depth == 1
        assert bt.previous is leaf

    def test_mark_closing_bracket_decrements_depth(self):
        bt = BracketTracker()
        open_leaf = Leaf(token.LPAR, "(")
        close_leaf = Leaf(token.RPAR, ")")
        bt.mark(open_leaf)
        bt.mark(close_leaf)
        assert bt.depth == 0
        assert close_leaf.opening_bracket is open_leaf

    def test_mark_closing_bracket_without_match_raises(self):
        bt = BracketTracker()
        # First mark an opening bracket so depth > 0, then try mismatched close
        open_leaf = Leaf(token.LPAR, "(")
        bt.mark(open_leaf)
        # Try to close with wrong bracket type
        close_leaf = Leaf(token.RSQB, "]")
        with pytest.raises(BracketMatchError):
            bt.mark(close_leaf)

    def test_mark_unmatched_closing_at_depth_zero_returns_early(self):
        bt = BracketTracker()
        # Closing bracket at depth 0 with no match in bracket_match returns early
        close_leaf = Leaf(token.RPAR, ")")
        bt.mark(close_leaf)
        # Should have returned early without modifying state
        assert bt.depth == 0
        assert bt.previous is None

    def test_mark_comma_records_delimiter(self):
        bt = BracketTracker()
        comma = Leaf(token.COMMA, ",")
        bt.mark(comma)
        assert id(comma) in bt.delimiters
        assert bt.delimiters[id(comma)] == COMMA_PRIORITY

    def test_mark_sets_bracket_depth(self):
        bt = BracketTracker()
        leaf = Leaf(token.NAME, "x")
        bt.mark(leaf)
        assert leaf.bracket_depth == 0

    def test_mark_invisible_leaf_tracked(self):
        bt = BracketTracker()
        # invisible leaf has empty value
        leaf = Leaf(token.LPAR, "")
        bt.mark(leaf)
        assert leaf in bt.invisible

    def test_mark_updates_previous(self):
        bt = BracketTracker()
        leaf1 = Leaf(token.NAME, "a")
        leaf2 = Leaf(token.NAME, "b")
        bt.mark(leaf1)
        bt.mark(leaf2)
        assert bt.previous is leaf2

    def test_mark_for_keyword_increments_for_loop_depth(self):
        bt = BracketTracker()
        for_leaf = Leaf(token.NAME, "for")
        bt.mark(for_leaf)
        assert bt._for_loop_depths

    def test_mark_in_keyword_decrements_for_loop_depth(self):
        bt = BracketTracker()
        for_leaf = Leaf(token.NAME, "for")
        bt.mark(for_leaf)
        depth_after_for = bt.depth
        in_leaf = Leaf(token.NAME, "in")
        bt.mark(in_leaf)
        assert bt.depth == depth_after_for - 1
        assert not bt._for_loop_depths

    def test_mark_lambda_keyword_increments_lambda_depth(self):
        bt = BracketTracker()
        lambda_leaf = Leaf(token.NAME, "lambda")
        bt.mark(lambda_leaf)
        assert bt._lambda_argument_depths

    def test_mark_colon_after_lambda_decrements_lambda_depth(self):
        bt = BracketTracker()
        lambda_leaf = Leaf(token.NAME, "lambda")
        bt.mark(lambda_leaf)
        colon_leaf = Leaf(token.COLON, ":")
        bt.mark(colon_leaf)
        assert not bt._lambda_argument_depths

    def test_mark_is_split_before_delimiter_sets_previous(self):
        bt = BracketTracker()
        name_leaf = Leaf(token.NAME, "and")
        name_leaf2 = Leaf(token.NAME, "x")
        # 'and' is a logic operator - need a parent for it to be recognized
        node = Node(syms.test, [name_leaf, name_leaf2])
        bt.mark(name_leaf)
        # The leaf becomes 'previous'
        assert bt.previous is name_leaf


class TestBracketTrackerAnyOpenForOrLambda:
    def test_returns_false_initially(self):
        bt = BracketTracker()
        assert bt.any_open_for_or_lambda() is False

    def test_returns_true_after_for(self):
        bt = BracketTracker()
        for_leaf = Leaf(token.NAME, "for")
        bt.mark(for_leaf)
        assert bt.any_open_for_or_lambda() is True

    def test_returns_true_after_lambda(self):
        bt = BracketTracker()
        lambda_leaf = Leaf(token.NAME, "lambda")
        bt.mark(lambda_leaf)
        assert bt.any_open_for_or_lambda() is True


class TestBracketTrackerAnyOpenBrackets:
    def test_returns_false_initially(self):
        bt = BracketTracker()
        assert bt.any_open_brackets() is False

    def test_returns_true_after_opening_bracket(self):
        bt = BracketTracker()
        open_leaf = Leaf(token.LPAR, "(")
        bt.mark(open_leaf)
        assert bt.any_open_brackets() is True

    def test_returns_false_after_closed_bracket(self):
        bt = BracketTracker()
        bt.mark(Leaf(token.LPAR, "("))
        bt.mark(Leaf(token.RPAR, ")"))
        assert bt.any_open_brackets() is False


class TestBracketTrackerMaxDelimiterPriority:
    def test_raises_on_no_delimiters(self):
        bt = BracketTracker()
        with pytest.raises(ValueError):
            bt.max_delimiter_priority()

    def test_returns_max_priority(self):
        bt = BracketTracker()
        bt.mark(Leaf(token.COMMA, ","))
        assert bt.max_delimiter_priority() == COMMA_PRIORITY

    def test_excludes_given_leaf_id(self):
        bt = BracketTracker()
        comma = Leaf(token.COMMA, ",")
        bt.mark(comma)
        # Excluding the only delimiter should raise ValueError
        with pytest.raises(ValueError):
            bt.max_delimiter_priority(exclude=[id(comma)])


class TestBracketTrackerDelimiterCountWithPriority:
    def test_returns_zero_with_no_delimiters(self):
        bt = BracketTracker()
        assert bt.delimiter_count_with_priority() == 0

    def test_counts_commas(self):
        bt = BracketTracker()
        bt.mark(Leaf(token.COMMA, ","))
        bt.mark(Leaf(token.COMMA, ","))
        assert bt.delimiter_count_with_priority(COMMA_PRIORITY) == 2

    def test_defaults_to_max_priority(self):
        bt = BracketTracker()
        bt.mark(Leaf(token.COMMA, ","))
        # With priority=0, it should default to max priority
        assert bt.delimiter_count_with_priority() == 1


class TestBracketTrackerMaybeIncrementForLoopVariable:
    def test_increments_on_for(self):
        bt = BracketTracker()
        leaf = Leaf(token.NAME, "for")
        result = bt.maybe_increment_for_loop_variable(leaf)
        assert result is True
        assert len(bt._for_loop_depths) == 1
        assert bt.depth == 1

    def test_no_increment_on_other_name(self):
        bt = BracketTracker()
        leaf = Leaf(token.NAME, "x")
        result = bt.maybe_increment_for_loop_variable(leaf)
        assert result is False
        assert not bt._for_loop_depths
        assert bt.depth == 0

    def test_no_increment_on_non_name(self):
        bt = BracketTracker()
        leaf = Leaf(token.COMMA, ",")
        result = bt.maybe_increment_for_loop_variable(leaf)
        assert result is False


class TestBracketTrackerMaybeDecrementAfterForLoopVariable:
    def test_decrements_on_in_after_for(self):
        bt = BracketTracker()
        for_leaf = Leaf(token.NAME, "for")
        bt.maybe_increment_for_loop_variable(for_leaf)
        in_leaf = Leaf(token.NAME, "in")
        result = bt.maybe_decrement_after_for_loop_variable(in_leaf)
        assert result is True
        assert bt.depth == 0
        assert not bt._for_loop_depths

    def test_no_decrement_without_for(self):
        bt = BracketTracker()
        in_leaf = Leaf(token.NAME, "in")
        result = bt.maybe_decrement_after_for_loop_variable(in_leaf)
        assert result is False

    def test_no_decrement_on_depth_mismatch(self):
        bt = BracketTracker()
        # Add a for loop depth at depth 1
        bt.maybe_increment_for_loop_variable(Leaf(token.NAME, "for"))
        # Now increment depth manually so depths don't match
        bt.depth += 1
        in_leaf = Leaf(token.NAME, "in")
        result = bt.maybe_decrement_after_for_loop_variable(in_leaf)
        assert result is False

    def test_no_decrement_on_other_name(self):
        bt = BracketTracker()
        bt.maybe_increment_for_loop_variable(Leaf(token.NAME, "for"))
        leaf = Leaf(token.NAME, "x")
        result = bt.maybe_decrement_after_for_loop_variable(leaf)
        assert result is False


class TestBracketTrackerMaybeIncrementLambdaArguments:
    def test_increments_on_lambda(self):
        bt = BracketTracker()
        leaf = Leaf(token.NAME, "lambda")
        result = bt.maybe_increment_lambda_arguments(leaf)
        assert result is True
        assert len(bt._lambda_argument_depths) == 1
        assert bt.depth == 1

    def test_no_increment_on_other_name(self):
        bt = BracketTracker()
        leaf = Leaf(token.NAME, "x")
        result = bt.maybe_increment_lambda_arguments(leaf)
        assert result is False

    def test_no_increment_on_non_name(self):
        bt = BracketTracker()
        leaf = Leaf(token.COLON, ":")
        result = bt.maybe_increment_lambda_arguments(leaf)
        assert result is False


class TestBracketTrackerMaybeDecrementAfterLambdaArguments:
    def test_decrements_on_colon_after_lambda(self):
        bt = BracketTracker()
        bt.maybe_increment_lambda_arguments(Leaf(token.NAME, "lambda"))
        colon = Leaf(token.COLON, ":")
        result = bt.maybe_decrement_after_lambda_arguments(colon)
        assert result is True
        assert bt.depth == 0
        assert not bt._lambda_argument_depths

    def test_no_decrement_without_lambda(self):
        bt = BracketTracker()
        colon = Leaf(token.COLON, ":")
        result = bt.maybe_decrement_after_lambda_arguments(colon)
        assert result is False

    def test_no_decrement_on_depth_mismatch(self):
        bt = BracketTracker()
        bt.maybe_increment_lambda_arguments(Leaf(token.NAME, "lambda"))
        bt.depth += 1
        colon = Leaf(token.COLON, ":")
        result = bt.maybe_decrement_after_lambda_arguments(colon)
        assert result is False

    def test_no_decrement_on_non_colon(self):
        bt = BracketTracker()
        bt.maybe_increment_lambda_arguments(Leaf(token.NAME, "lambda"))
        leaf = Leaf(token.NAME, "x")
        result = bt.maybe_decrement_after_lambda_arguments(leaf)
        assert result is False


class TestBracketTrackerGetOpenLsqb:
    def test_returns_none_when_no_open_bracket(self):
        bt = BracketTracker()
        assert bt.get_open_lsqb() is None

    def test_returns_lsqb_when_open(self):
        bt = BracketTracker()
        lsqb = Leaf(token.LSQB, "[")
        bt.mark(lsqb)
        result = bt.get_open_lsqb()
        assert result is lsqb

    def test_returns_none_for_lpar(self):
        bt = BracketTracker()
        lpar = Leaf(token.LPAR, "(")
        bt.mark(lpar)
        # LPAR is not LSQB, so get_open_lsqb returns None
        result = bt.get_open_lsqb()
        assert result is None


class TestIsSplitAfterDelimiter:
    def test_comma_returns_comma_priority(self):
        leaf = Leaf(token.COMMA, ",")
        assert is_split_after_delimiter(leaf) == COMMA_PRIORITY

    def test_non_comma_returns_zero(self):
        leaf = Leaf(token.NAME, "x")
        assert is_split_after_delimiter(leaf) == 0

    def test_colon_returns_zero(self):
        leaf = Leaf(token.COLON, ":")
        assert is_split_after_delimiter(leaf) == 0

    def test_lpar_returns_zero(self):
        leaf = Leaf(token.LPAR, "(")
        assert is_split_after_delimiter(leaf) == 0


class TestIsSplitBeforeDelimiter:
    def test_name_and_returns_logic_priority(self):
        leaf = Leaf(token.NAME, "and")
        node = Node(syms.test, [leaf])
        assert is_split_before_delimiter(leaf) == LOGIC_PRIORITY

    def test_name_or_returns_logic_priority(self):
        leaf = Leaf(token.NAME, "or")
        node = Node(syms.test, [leaf])
        assert is_split_before_delimiter(leaf) == LOGIC_PRIORITY

    def test_name_if_in_ternary_returns_ternary_priority(self):
        leaf = Leaf(token.NAME, "if")
        node = Node(syms.test, [leaf])
        assert is_split_before_delimiter(leaf) == TERNARY_PRIORITY

    def test_name_else_in_ternary_returns_ternary_priority(self):
        leaf = Leaf(token.NAME, "else")
        node = Node(syms.test, [leaf])
        assert is_split_before_delimiter(leaf) == TERNARY_PRIORITY

    def test_name_is_returns_comparator_priority(self):
        leaf = Leaf(token.NAME, "is")
        assert is_split_before_delimiter(leaf) == COMPARATOR_PRIORITY

    def test_name_in_comp_op_returns_comparator_priority(self):
        leaf = Leaf(token.NAME, "in")
        node = Node(syms.comp_op, [leaf])
        assert is_split_before_delimiter(leaf) == COMPARATOR_PRIORITY

    def test_name_not_in_comp_op_returns_comparator_priority(self):
        leaf = Leaf(token.NAME, "not")
        node = Node(syms.comp_op, [leaf])
        assert is_split_before_delimiter(leaf) == COMPARATOR_PRIORITY

    def test_name_for_in_comp_for_returns_comprehension_priority(self):
        leaf = Leaf(token.NAME, "for")
        node = Node(syms.comp_for, [leaf])
        assert is_split_before_delimiter(leaf) == COMPREHENSION_PRIORITY

    def test_name_if_in_comp_if_returns_comprehension_priority(self):
        leaf = Leaf(token.NAME, "if")
        node = Node(syms.comp_if, [leaf])
        assert is_split_before_delimiter(leaf) == COMPREHENSION_PRIORITY

    def test_string_after_string_returns_string_priority(self):
        prev = Leaf(token.STRING, "'hello'")
        leaf = Leaf(token.STRING, "'world'")
        assert is_split_before_delimiter(leaf, prev) == STRING_PRIORITY

    def test_comparator_token_returns_comparator_priority(self):
        from black.nodes import COMPARATORS
        # Use a token that is in COMPARATORS
        comp_token = next(iter(COMPARATORS))
        leaf = Leaf(comp_token, "==")
        assert is_split_before_delimiter(leaf) == COMPARATOR_PRIORITY

    def test_math_operator_returns_math_priority(self):
        leaf = Leaf(token.PLUS, "+")
        node = Node(syms.arith_expr, [leaf])
        priority = is_split_before_delimiter(leaf)
        assert priority == MATH_PRIORITIES[token.PLUS]

    def test_unknown_name_returns_zero(self):
        leaf = Leaf(token.NAME, "xyz_unknown")
        assert is_split_before_delimiter(leaf) == 0

    def test_dot_with_previous_closing_returns_dot_priority(self):
        prev = Leaf(token.RPAR, ")")
        leaf = Leaf(token.DOT, ".")
        node = Node(syms.trailer, [leaf])
        assert is_split_before_delimiter(leaf, prev) == DOT_PRIORITY

    def test_async_returns_comprehension_priority(self):
        leaf = Leaf(token.ASYNC, "async")
        node = Node(syms.comp_for, [leaf])
        assert is_split_before_delimiter(leaf) == COMPREHENSION_PRIORITY


class TestMaxDelimiterPriorityInAtom:
    def test_non_atom_returns_zero(self):
        leaf = Leaf(token.NAME, "x")
        node = Node(syms.test, [leaf])
        assert max_delimiter_priority_in_atom(node) == 0

    def test_atom_without_parens_returns_zero(self):
        # atom with LSQB/RSQB, not LPAR/RPAR
        lsqb = Leaf(token.LSQB, "[")
        rsqb = Leaf(token.RSQB, "]")
        node = Node(syms.atom, [lsqb, rsqb])
        assert max_delimiter_priority_in_atom(node) == 0

    def test_atom_with_parens_and_comma_returns_priority(self):
        lpar = Leaf(token.LPAR, "(")
        comma = Leaf(token.COMMA, ",")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, comma, rpar])
        result = max_delimiter_priority_in_atom(node)
        assert result == COMMA_PRIORITY

    def test_atom_with_parens_no_delimiters_returns_zero(self):
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, name, rpar])
        result = max_delimiter_priority_in_atom(node)
        assert result == 0

    def test_atom_with_nested_node_inside(self):
        lpar = Leaf(token.LPAR, "(")
        inner_leaf = Leaf(token.COMMA, ",")
        inner_node = Node(syms.test, [inner_leaf])
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, inner_node, rpar])
        result = max_delimiter_priority_in_atom(node)
        assert result == COMMA_PRIORITY

    def test_leaf_node_returns_zero(self):
        leaf = Leaf(token.NAME, "x")
        assert max_delimiter_priority_in_atom(leaf) == 0


class TestGetLeavesInsideMatchingBrackets:
    def test_empty_sequence_returns_empty(self):
        result = get_leaves_inside_matching_brackets([])
        assert result == set()

    def test_no_opening_brackets_returns_empty(self):
        leaves = [Leaf(token.NAME, "x"), Leaf(token.NAME, "y")]
        result = get_leaves_inside_matching_brackets(leaves)
        assert result == set()

    def test_matched_parens_returns_ids(self):
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        leaves = [lpar, name, rpar]
        result = get_leaves_inside_matching_brackets(leaves)
        assert id(lpar) in result
        assert id(name) in result
        assert id(rpar) in result

    def test_unmatched_closing_before_opening_ignored(self):
        rpar = Leaf(token.RPAR, ")")
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        rpar2 = Leaf(token.RPAR, ")")
        leaves = [rpar, lpar, name, rpar2]
        result = get_leaves_inside_matching_brackets(leaves)
        # Only the matching pair lpar..rpar2 should be included
        assert id(lpar) in result
        assert id(name) in result
        assert id(rpar2) in result
        assert id(rpar) not in result

    def test_matched_square_brackets_returns_ids(self):
        lsqb = Leaf(token.LSQB, "[")
        name = Leaf(token.NAME, "x")
        rsqb = Leaf(token.RSQB, "]")
        leaves = [lsqb, name, rsqb]
        result = get_leaves_inside_matching_brackets(leaves)
        assert id(lsqb) in result
        assert id(rsqb) in result

    def test_mismatched_brackets_stops_early(self):
        lpar = Leaf(token.LPAR, "(")
        rsqb = Leaf(token.RSQB, "]")  # mismatched close
        leaves = [lpar, rsqb]
        result = get_leaves_inside_matching_brackets(leaves)
        # Mismatch should stop iteration - no pairs completed
        assert result == set()

    def test_nested_brackets(self):
        lpar = Leaf(token.LPAR, "(")
        lsqb = Leaf(token.LSQB, "[")
        name = Leaf(token.NAME, "x")
        rsqb = Leaf(token.RSQB, "]")
        rpar = Leaf(token.RPAR, ")")
        leaves = [lpar, lsqb, name, rsqb, rpar]
        result = get_leaves_inside_matching_brackets(leaves)
        assert id(lpar) in result
        assert id(lsqb) in result
        assert id(name) in result
        assert id(rsqb) in result
        assert id(rpar) in result
