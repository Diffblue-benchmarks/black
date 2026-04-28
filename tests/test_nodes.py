"""Unit tests for black/nodes.py"""

import pytest
from blib2to3.pgen2 import token
from blib2to3.pytree import Leaf, Node

from black.mode import Mode
from black.nodes import (
    MATH_OPERATORS,
    OPENING_BRACKETS,
    VARARGS_PARENTS,
    UNPACKING_PARENTS,
    Visitor,
    whitespace,
    child_towards,
    container_of,
    fstring_tstring_to_string,
    ensure_visible,
    first_leaf,
    first_leaf_of,
    furthest_ancestor_with_last_leaf,
    get_annotation_type,
    has_sibling_with_type,
    is_arith_like,
    is_async_stmt_or_funcdef,
    is_atom_with_invisible_parens,
    is_docstring,
    is_empty_lpar,
    is_empty_par,
    is_empty_rpar,
    is_empty_tuple,
    is_fstring,
    is_generator,
    is_import,
    is_multiline_string,
    is_name_token,
    is_lpar_token,
    is_number_token,
    is_one_sequence_between,
    is_one_tuple,
    is_parent_function_or_class,
    is_part_of_annotation,
    is_rpar_token,
    is_simple_decorator_expression,
    is_simple_decorator_trailer,
    is_simple_exponentiation,
    is_stub_body,
    is_stub_suite,
    is_tuple,
    is_tuple_containing_star,
    is_tuple_containing_walrus,
    is_type_comment,
    is_type_comment_string,
    is_type_ignore_comment,
    is_type_ignore_comment_string,
    is_vararg,
    is_walrus_assignment,
    is_with_or_async_with_stmt,
    is_yield,
    last_leaf,
    make_simple_prefix,
    parent_type,
    preceding_leaf,
    prev_siblings_are,
    replace_child,
    syms,
    unwrap_singleton_parenthesis,
    wrap_in_parentheses,
    is_number_token,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def make_leaf(leaf_type: int, value: str) -> Leaf:
    return Leaf(leaf_type, value)


def make_node(node_type: int, children: list) -> Node:
    return Node(node_type, children)


# ---------------------------------------------------------------------------
# Visitor
# ---------------------------------------------------------------------------

class ConcreteVisitor(Visitor[int]):
    """A simple visitor that yields 1 for each NAME leaf."""

    def visit_NAME(self, node) -> "Iterator[int]":
        yield 1


class TestVisitor:
    def test_visit_leaf_with_dedicated_method(self):
        v = ConcreteVisitor()
        leaf = Leaf(token.NAME, "x")
        results = list(v.visit(leaf))
        assert results == [1]

    def test_visit_leaf_falls_back_to_visit_default(self):
        v = ConcreteVisitor()
        leaf = Leaf(token.NUMBER, "42")
        results = list(v.visit(leaf))
        assert results == []

    def test_visit_node_uses_type_repr(self):
        v = ConcreteVisitor()
        # A Node whose type >= 256 goes through type_repr path
        child = Leaf(token.NAME, "foo")
        node = Node(syms.expr_stmt, [child])
        results = list(v.visit(node))
        assert results == [1]

    def test_visit_default_recurses_into_children(self):
        v = ConcreteVisitor()
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        node = Node(syms.expr_stmt, [a, b])
        results = list(v.visit_default(node))
        assert results == [1]

    def test_visit_default_leaf_returns_nothing(self):
        v = ConcreteVisitor()
        leaf = Leaf(token.NUMBER, "1")
        results = list(v.visit_default(leaf))
        assert results == []


# ---------------------------------------------------------------------------
# make_simple_prefix
# ---------------------------------------------------------------------------

class TestMakeSimplePrefix:
    def test_no_form_feed(self):
        assert make_simple_prefix(3, False) == "\n\n\n"

    def test_with_form_feed(self):
        result = make_simple_prefix(3, True)
        assert result == "\n\n\f\n"

    def test_zero_newlines_no_form_feed(self):
        assert make_simple_prefix(0, False) == ""

    def test_one_newline_with_form_feed(self):
        result = make_simple_prefix(1, True)
        assert result == "\f\n"

    def test_custom_empty_line(self):
        assert make_simple_prefix(2, False, empty_line="\r\n") == "\r\n\r\n"


# ---------------------------------------------------------------------------
# preceding_leaf
# ---------------------------------------------------------------------------

class TestPrecedingLeaf:
    def test_returns_none_for_isolated_leaf(self):
        leaf = Leaf(token.NAME, "x")
        assert preceding_leaf(leaf) is None

    def test_returns_none_for_none(self):
        assert preceding_leaf(None) is None

    def test_preceding_leaf_is_leaf_sibling(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        node = Node(syms.expr_stmt, [a, b])
        assert preceding_leaf(b) is a

    def test_preceding_leaf_from_node_sibling(self):
        a = Leaf(token.NAME, "a")
        inner = Node(syms.expr_stmt, [a])
        b = Leaf(token.NAME, "b")
        outer = Node(syms.simple_stmt, [inner, b])
        result = preceding_leaf(b)
        assert result is a

    def test_preceding_leaf_empty_node_sibling(self):
        # Node with no leaves as prev_sibling – should return None from that branch
        inner = Node(syms.expr_stmt, [])
        b = Leaf(token.NAME, "b")
        outer = Node(syms.simple_stmt, [inner, b])
        result = preceding_leaf(b)
        assert result is None


# ---------------------------------------------------------------------------
# prev_siblings_are
# ---------------------------------------------------------------------------

class TestPrevSiblingsAre:
    def test_empty_tokens_returns_true(self):
        leaf = Leaf(token.NAME, "x")
        assert prev_siblings_are(leaf, []) is True

    def test_none_sentinel_with_none_node(self):
        assert prev_siblings_are(None, [None]) is True

    def test_none_sentinel_with_non_none_node(self):
        leaf = Leaf(token.NAME, "x")
        assert prev_siblings_are(leaf, [None]) is False

    def test_node_is_none_but_tokens_remain(self):
        assert prev_siblings_are(None, [token.NAME]) is False

    def test_type_mismatch_returns_false(self):
        leaf = Leaf(token.NUMBER, "1")
        assert prev_siblings_are(leaf, [token.NAME]) is False

    def test_single_match(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        Node(syms.expr_stmt, [a, b])
        assert prev_siblings_are(b, [token.NAME, token.NUMBER]) is True

    def test_anchored_match(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        Node(syms.expr_stmt, [a, b])
        # anchored: None must match the first element (prev_sibling of a is None)
        assert prev_siblings_are(b, [None, token.NAME, token.NUMBER]) is True


# ---------------------------------------------------------------------------
# parent_type
# ---------------------------------------------------------------------------

class TestParentType:
    def test_none_node(self):
        assert parent_type(None) is None

    def test_node_without_parent(self):
        leaf = Leaf(token.NAME, "x")
        assert parent_type(leaf) is None

    def test_node_with_parent(self):
        leaf = Leaf(token.NAME, "x")
        parent = Node(syms.expr_stmt, [leaf])
        assert parent_type(leaf) == syms.expr_stmt


# ---------------------------------------------------------------------------
# child_towards
# ---------------------------------------------------------------------------

class TestChildTowards:
    def test_direct_child(self):
        child = Leaf(token.NAME, "x")
        ancestor = Node(syms.expr_stmt, [child])
        assert child_towards(ancestor, child) is child

    def test_indirect_descendant(self):
        leaf = Leaf(token.NAME, "x")
        inner = Node(syms.atom, [leaf])
        outer = Node(syms.expr_stmt, [inner])
        assert child_towards(outer, leaf) is inner

    def test_not_descendant_returns_none(self):
        orphan = Leaf(token.NAME, "y")
        ancestor = Node(syms.expr_stmt, [Leaf(token.NAME, "x")])
        result = child_towards(ancestor, orphan)
        assert result is None


# ---------------------------------------------------------------------------
# replace_child
# ---------------------------------------------------------------------------

class TestReplaceChild:
    def test_no_parent_does_nothing(self):
        old = Leaf(token.NAME, "old")
        new = Leaf(token.NAME, "new")
        replace_child(old, new)  # should not raise
        assert new.parent is None

    def test_replaces_child_in_parent(self):
        old = Leaf(token.NAME, "old")
        new = Leaf(token.NAME, "new")
        parent = Node(syms.expr_stmt, [old])
        replace_child(old, new)
        assert new in parent.children
        assert old not in parent.children


# ---------------------------------------------------------------------------
# container_of
# ---------------------------------------------------------------------------

class TestContainerOf:
    def test_returns_leaf_if_topmost(self):
        leaf = Leaf(token.NAME, "x")
        result = container_of(leaf)
        assert result is leaf

    def test_stops_at_file_input(self):
        leaf = Leaf(token.NAME, "x")
        Node(syms.file_input, [leaf])
        result = container_of(leaf)
        assert result is leaf

    def test_multiple_levels(self):
        leaf = Leaf(token.NAME, "x")
        inner = Node(syms.atom, [leaf])
        outer = Node(syms.expr_stmt, [inner])
        result = container_of(leaf)
        # should ascend since leaf is first child of inner is first child of outer
        assert result is outer


# ---------------------------------------------------------------------------
# first_leaf_of / first_leaf / last_leaf
# ---------------------------------------------------------------------------

class TestFirstLastLeaf:
    def test_first_leaf_of_leaf(self):
        leaf = Leaf(token.NAME, "x")
        assert first_leaf_of(leaf) is leaf

    def test_first_leaf_of_empty_node(self):
        node = Node(syms.expr_stmt, [])
        assert first_leaf_of(node) is None

    def test_first_leaf_of_node_with_children(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        node = Node(syms.expr_stmt, [a, b])
        assert first_leaf_of(node) is a

    def test_first_leaf_returns_leaf_directly(self):
        leaf = Leaf(token.NAME, "x")
        assert first_leaf(leaf) is leaf

    def test_first_leaf_empty_node(self):
        node = Node(syms.expr_stmt, [])
        assert first_leaf(node) is None

    def test_first_leaf_nested(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        inner = Node(syms.atom, [a, b])
        outer = Node(syms.expr_stmt, [inner])
        assert first_leaf(outer) is a

    def test_last_leaf_returns_leaf_directly(self):
        leaf = Leaf(token.NAME, "x")
        assert last_leaf(leaf) is leaf

    def test_last_leaf_empty_node(self):
        node = Node(syms.expr_stmt, [])
        assert last_leaf(node) is None

    def test_last_leaf_nested(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        node = Node(syms.expr_stmt, [a, b])
        assert last_leaf(node) is b


# ---------------------------------------------------------------------------
# is_arith_like
# ---------------------------------------------------------------------------

class TestIsArithLike:
    def test_arith_expr(self):
        node = Node(syms.arith_expr, [])
        assert is_arith_like(node) is True

    def test_shift_expr(self):
        node = Node(syms.shift_expr, [])
        assert is_arith_like(node) is True

    def test_xor_expr(self):
        node = Node(syms.xor_expr, [])
        assert is_arith_like(node) is True

    def test_and_expr(self):
        node = Node(syms.and_expr, [])
        assert is_arith_like(node) is True

    def test_not_arith(self):
        leaf = Leaf(token.NAME, "x")
        assert is_arith_like(leaf) is False


# ---------------------------------------------------------------------------
# is_simple_exponentiation
# ---------------------------------------------------------------------------

class TestIsSimpleExponentiation:
    def test_simple_power(self):
        base = Leaf(token.NAME, "x")
        op = Leaf(token.DOUBLESTAR, "**")
        exp = Leaf(token.NUMBER, "2")
        node = Node(syms.power, [base, op, exp])
        assert is_simple_exponentiation(node) is True

    def test_not_power_node(self):
        node = Node(syms.arith_expr, [])
        assert is_simple_exponentiation(node) is False

    def test_power_too_few_children(self):
        base = Leaf(token.NAME, "x")
        op = Leaf(token.DOUBLESTAR, "**")
        node = Node(syms.power, [base, op])
        assert is_simple_exponentiation(node) is False

    def test_power_without_doublestar_penultimate(self):
        a = Leaf(token.NAME, "x")
        b = Leaf(token.PLUS, "+")
        c = Leaf(token.NUMBER, "2")
        node = Node(syms.power, [a, b, c])
        assert is_simple_exponentiation(node) is False

    def test_complex_power_not_simple(self):
        # base is a call (trailer), so is_simple returns False
        name = Leaf(token.NAME, "f")
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        trailer = Node(syms.trailer, [lpar, rpar])
        op = Leaf(token.DOUBLESTAR, "**")
        exp = Leaf(token.NUMBER, "2")
        node = Node(syms.power, [name, trailer, op, exp])
        assert is_simple_exponentiation(node) is False


# ---------------------------------------------------------------------------
# is_empty_tuple / is_one_tuple / is_tuple
# ---------------------------------------------------------------------------

class TestIsTupleFunctions:
    def _make_empty_tuple(self):
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        return Node(syms.atom, [lpar, rpar])

    def test_is_empty_tuple_true(self):
        assert is_empty_tuple(self._make_empty_tuple()) is True

    def test_is_empty_tuple_false_wrong_type(self):
        node = Node(syms.expr_stmt, [])
        assert is_empty_tuple(node) is False

    def test_is_empty_tuple_false_non_empty(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, x, rpar])
        assert is_empty_tuple(node) is False

    def _make_one_tuple_atom(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        gexp = Node(syms.testlist_gexp, [x, comma])
        rpar = Leaf(token.RPAR, ")")
        return Node(syms.atom, [lpar, gexp, rpar])

    def test_is_one_tuple_atom(self):
        assert is_one_tuple(self._make_one_tuple_atom()) is True

    def test_is_one_tuple_implicit(self):
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        node = Node(syms.testlist, [x, comma])
        assert is_one_tuple(node) is True

    def test_is_one_tuple_false(self):
        node = Node(syms.expr_stmt, [])
        assert is_one_tuple(node) is False

    def _make_two_element_tuple(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        y = Leaf(token.NAME, "y")
        gexp = Node(syms.testlist_gexp, [x, comma, y])
        rpar = Leaf(token.RPAR, ")")
        return Node(syms.atom, [lpar, gexp, rpar])

    def test_is_tuple_true(self):
        assert is_tuple(self._make_two_element_tuple()) is True

    def test_is_tuple_false_wrong_type(self):
        assert is_tuple(Node(syms.expr_stmt, [])) is False

    def test_is_tuple_false_no_singleton(self):
        # atom but not wrapped
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, x, rpar])
        assert is_tuple(node) is False


# ---------------------------------------------------------------------------
# is_tuple_containing_walrus / is_tuple_containing_star / is_generator
# ---------------------------------------------------------------------------

class TestTupleContaining:
    def _make_atom_with_gexp(self, gexp_children):
        lpar = Leaf(token.LPAR, "(")
        gexp = Node(syms.testlist_gexp, gexp_children)
        rpar = Leaf(token.RPAR, ")")
        return Node(syms.atom, [lpar, gexp, rpar])

    def test_tuple_containing_walrus_true(self):
        inner = Leaf(token.NAME, "x")
        walrus_node = Node(syms.namedexpr_test, [inner])
        atom = self._make_atom_with_gexp([walrus_node])
        assert is_tuple_containing_walrus(atom) is True

    def test_tuple_containing_walrus_false(self):
        x = Leaf(token.NAME, "x")
        atom = self._make_atom_with_gexp([x])
        assert is_tuple_containing_walrus(atom) is False

    def test_tuple_containing_walrus_non_atom(self):
        assert is_tuple_containing_walrus(Node(syms.expr_stmt, [])) is False

    def test_tuple_containing_star_true(self):
        star = Node(syms.star_expr, [Leaf(token.STAR, "*")])
        atom = self._make_atom_with_gexp([star])
        assert is_tuple_containing_star(atom) is True

    def test_tuple_containing_star_false(self):
        x = Leaf(token.NAME, "x")
        atom = self._make_atom_with_gexp([x])
        assert is_tuple_containing_star(atom) is False

    def test_tuple_containing_star_non_atom(self):
        assert is_tuple_containing_star(Node(syms.expr_stmt, [])) is False

    def test_is_generator_true(self):
        comp = Node(syms.old_comp_for, [Leaf(token.NAME, "x")])
        atom = self._make_atom_with_gexp([comp])
        assert is_generator(atom) is True

    def test_is_generator_false_no_comp(self):
        x = Leaf(token.NAME, "x")
        atom = self._make_atom_with_gexp([x])
        assert is_generator(atom) is False

    def test_is_generator_non_atom(self):
        assert is_generator(Node(syms.expr_stmt, [])) is False


# ---------------------------------------------------------------------------
# is_walrus_assignment
# ---------------------------------------------------------------------------

class TestIsWalrusAssignment:
    def test_walrus_true(self):
        inner = Node(syms.namedexpr_test, [Leaf(token.NAME, "x")])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, inner, rpar])
        assert is_walrus_assignment(node) is True

    def test_walrus_false(self):
        x = Leaf(token.NAME, "x")
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, x, rpar])
        assert is_walrus_assignment(node) is False


# ---------------------------------------------------------------------------
# is_simple_decorator_trailer / is_simple_decorator_expression
# ---------------------------------------------------------------------------

class TestDecoratorHelpers:
    def test_simple_decorator_trailer_dot_name(self):
        dot = Leaf(token.DOT, ".")
        name = Leaf(token.NAME, "foo")
        trailer = Node(syms.trailer, [dot, name])
        assert is_simple_decorator_trailer(trailer) is True

    def test_simple_decorator_trailer_parens_last(self):
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        trailer = Node(syms.trailer, [lpar, rpar])
        assert is_simple_decorator_trailer(trailer, last=True) is True

    def test_simple_decorator_trailer_false_not_trailer(self):
        node = Node(syms.expr_stmt, [])
        assert is_simple_decorator_trailer(node) is False

    def test_simple_decorator_expression_name(self):
        leaf = Leaf(token.NAME, "decorator")
        assert is_simple_decorator_expression(leaf) is True

    def test_simple_decorator_expression_power(self):
        name = Leaf(token.NAME, "a")
        dot = Leaf(token.DOT, ".")
        b = Leaf(token.NAME, "b")
        trailer = Node(syms.trailer, [dot, b])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        call_trailer = Node(syms.trailer, [lpar, rpar])
        node = Node(syms.power, [name, trailer, call_trailer])
        assert is_simple_decorator_expression(node) is True

    def test_simple_decorator_expression_false(self):
        node = Node(syms.arith_expr, [])
        assert is_simple_decorator_expression(node) is False


# ---------------------------------------------------------------------------
# is_yield
# ---------------------------------------------------------------------------

class TestIsYield:
    def test_yield_expr_node(self):
        node = Node(syms.yield_expr, [Leaf(token.NAME, "yield")])
        assert is_yield(node) is True

    def test_yield_name_leaf(self):
        leaf = Leaf(token.NAME, "yield")
        assert is_yield(leaf) is True

    def test_not_yield_name_leaf(self):
        leaf = Leaf(token.NAME, "return")
        assert is_yield(leaf) is False

    def test_yield_in_parens(self):
        yield_leaf = Leaf(token.NAME, "yield")
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, yield_leaf, rpar])
        assert is_yield(node) is True

    def test_not_yield_wrong_type(self):
        node = Node(syms.expr_stmt, [])
        assert is_yield(node) is False

    def test_not_yield_atom_wrong_children_count(self):
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, rpar])
        assert is_yield(node) is False

    def test_not_yield_atom_wrong_bracket_types(self):
        lbrace = Leaf(token.LBRACE, "{")
        x = Leaf(token.NAME, "yield")
        rbrace = Leaf(token.RBRACE, "}")
        node = Node(syms.atom, [lbrace, x, rbrace])
        assert is_yield(node) is False


# ---------------------------------------------------------------------------
# is_vararg
# ---------------------------------------------------------------------------

class TestIsVararg:
    def test_star_in_arglist(self):
        star = Leaf(token.STAR, "*")
        Node(syms.arglist, [star])
        assert is_vararg(star, within=VARARGS_PARENTS) is True

    def test_doublestar_in_arglist(self):
        ds = Leaf(token.DOUBLESTAR, "**")
        Node(syms.arglist, [ds])
        assert is_vararg(ds, within=VARARGS_PARENTS) is True

    def test_not_vararg_wrong_type(self):
        name = Leaf(token.NAME, "x")
        assert is_vararg(name, within=VARARGS_PARENTS) is False

    def test_not_vararg_no_parent(self):
        star = Leaf(token.STAR, "*")
        assert is_vararg(star, within=VARARGS_PARENTS) is False

    def test_star_in_star_expr_checks_parent(self):
        star = Leaf(token.STAR, "*")
        child = Leaf(token.NAME, "x")
        star_expr = Node(syms.star_expr, [star, child])
        Node(syms.arglist, [star_expr])
        # star_expr with parent arglist -> should be in VARARGS_PARENTS
        assert is_vararg(star, within=VARARGS_PARENTS) is True

    def test_star_in_star_expr_no_parent_of_star_expr(self):
        star = Leaf(token.STAR, "*")
        child = Leaf(token.NAME, "x")
        Node(syms.star_expr, [star, child])
        # star_expr has no parent
        assert is_vararg(star, within=VARARGS_PARENTS) is False


# ---------------------------------------------------------------------------
# is_fstring / is_multiline_string
# ---------------------------------------------------------------------------

class TestFstring:
    def test_is_fstring_true(self):
        node = Node(syms.fstring, [])
        assert is_fstring(node) is True

    def test_is_fstring_false(self):
        node = Node(syms.atom, [])
        assert is_fstring(node) is False

    def test_is_multiline_string_triple_quote_with_newline(self):
        leaf = Leaf(token.STRING, '"""hello\nworld"""')
        assert is_multiline_string(leaf) is True

    def test_is_multiline_string_single_line(self):
        leaf = Leaf(token.STRING, '"hello"')
        assert is_multiline_string(leaf) is False

    def test_is_multiline_string_triple_no_newline(self):
        leaf = Leaf(token.STRING, '"""hello"""')
        assert is_multiline_string(leaf) is False

    def test_is_multiline_string_non_leaf_non_fstring(self):
        node = Node(syms.expr_stmt, [])
        assert is_multiline_string(node) is False

    def test_fstring_tstring_to_string_basic(self):
        # Create a simple fstring Node: f"hello" with no prefix
        start = Leaf(token.FSTRING_START, 'f"')
        middle = Leaf(token.FSTRING_MIDDLE, "hello")
        end = Leaf(token.FSTRING_END, '"')
        node = Node(syms.fstring, [start, middle, end])

        result = fstring_tstring_to_string(node)

        assert isinstance(result, Leaf)
        assert result.type == token.STRING
        assert result.value == 'f"hello"'
        assert result.prefix == ""
        assert result.lineno == 0

    def test_fstring_tstring_to_string_with_prefix(self):
        # Create a fstring Node with a whitespace prefix
        start = Leaf(token.FSTRING_START, 'f"', prefix="    ")
        middle = Leaf(token.FSTRING_MIDDLE, "world")
        end = Leaf(token.FSTRING_END, '"')
        node = Node(syms.fstring, [start, middle, end])

        result = fstring_tstring_to_string(node)

        assert result.type == token.STRING
        # The prefix should be preserved on the new leaf
        assert result.prefix == "    "
        # The value should not include the prefix
        assert result.value == 'f"world"'

    def test_fstring_tstring_to_string_lineno_propagated(self):
        # When children have a lineno, the result should inherit it
        start = Leaf(
            token.FSTRING_START, 'f"', context=("", (5, 0))
        )
        middle = Leaf(token.FSTRING_MIDDLE, "x")
        end = Leaf(token.FSTRING_END, '"')
        node = Node(syms.fstring, [start, middle, end])

        result = fstring_tstring_to_string(node)

        assert result.lineno == 5


# ---------------------------------------------------------------------------
# is_empty_par / is_empty_lpar / is_empty_rpar
# ---------------------------------------------------------------------------

class TestEmptyPar:
    def test_empty_lpar(self):
        leaf = Leaf(token.LPAR, "")
        assert is_empty_lpar(leaf) is True

    def test_not_empty_lpar(self):
        leaf = Leaf(token.LPAR, "(")
        assert is_empty_lpar(leaf) is False

    def test_empty_rpar(self):
        leaf = Leaf(token.RPAR, "")
        assert is_empty_rpar(leaf) is True

    def test_not_empty_rpar(self):
        leaf = Leaf(token.RPAR, ")")
        assert is_empty_rpar(leaf) is False

    def test_empty_par_lpar(self):
        leaf = Leaf(token.LPAR, "")
        assert is_empty_par(leaf) is True

    def test_empty_par_rpar(self):
        leaf = Leaf(token.RPAR, "")
        assert is_empty_par(leaf) is True

    def test_not_empty_par(self):
        leaf = Leaf(token.NAME, "x")
        assert is_empty_par(leaf) is False


# ---------------------------------------------------------------------------
# is_atom_with_invisible_parens
# ---------------------------------------------------------------------------

class TestIsAtomWithInvisibleParens:
    def test_true(self):
        lpar = Leaf(token.LPAR, "")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, "")
        node = Node(syms.atom, [lpar, x, rpar])
        assert is_atom_with_invisible_parens(node) is True

    def test_false_leaf(self):
        leaf = Leaf(token.NAME, "x")
        assert is_atom_with_invisible_parens(leaf) is False

    def test_false_wrong_type(self):
        node = Node(syms.expr_stmt, [])
        assert is_atom_with_invisible_parens(node) is False

    def test_false_visible_parens(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, x, rpar])
        assert is_atom_with_invisible_parens(node) is False


# ---------------------------------------------------------------------------
# is_name_token / is_lpar_token / is_rpar_token / is_number_token
# ---------------------------------------------------------------------------

class TestTokenTypeGuards:
    def test_is_name_token_true(self):
        assert is_name_token(Leaf(token.NAME, "x")) is True

    def test_is_name_token_false(self):
        assert is_name_token(Leaf(token.NUMBER, "1")) is False

    def test_is_lpar_token_true(self):
        assert is_lpar_token(Leaf(token.LPAR, "(")) is True

    def test_is_lpar_token_false(self):
        assert is_lpar_token(Leaf(token.RPAR, ")")) is False

    def test_is_rpar_token_true(self):
        assert is_rpar_token(Leaf(token.RPAR, ")")) is True

    def test_is_rpar_token_false(self):
        assert is_rpar_token(Leaf(token.LPAR, "(")) is False

    def test_is_number_token_true(self):
        assert is_number_token(Leaf(token.NUMBER, "42")) is True

    def test_is_number_token_false(self):
        assert is_number_token(Leaf(token.NAME, "x")) is False


# ---------------------------------------------------------------------------
# is_type_comment / is_type_comment_string / is_type_ignore_comment / is_type_ignore_comment_string
# ---------------------------------------------------------------------------

class TestTypeComments:
    def _mode(self):
        return Mode()

    def test_is_type_comment_string_true(self):
        assert is_type_comment_string("# type: int", self._mode()) is True

    def test_is_type_comment_string_false(self):
        assert is_type_comment_string("# regular comment", self._mode()) is False

    def test_is_type_comment_true(self):
        leaf = Leaf(token.COMMENT, "# type: int")
        assert is_type_comment(leaf, self._mode()) is True

    def test_is_type_comment_false_wrong_type(self):
        leaf = Leaf(token.NAME, "x")
        assert is_type_comment(leaf, self._mode()) is False

    def test_is_type_ignore_comment_string_true(self):
        assert is_type_ignore_comment_string("# type: ignore", self._mode()) is True

    def test_is_type_ignore_comment_string_true_with_code(self):
        assert is_type_ignore_comment_string("# type: ignore[misc]", self._mode()) is True

    def test_is_type_ignore_comment_string_false_not_ignore(self):
        assert is_type_ignore_comment_string("# type: int", self._mode()) is False

    def test_is_type_ignore_comment_true(self):
        leaf = Leaf(token.COMMENT, "# type: ignore")
        assert is_type_ignore_comment(leaf, self._mode()) is True

    def test_is_type_ignore_comment_false(self):
        leaf = Leaf(token.COMMENT, "# type: int")
        assert is_type_ignore_comment(leaf, self._mode()) is False


# ---------------------------------------------------------------------------
# wrap_in_parentheses / unwrap_singleton_parenthesis / ensure_visible
# ---------------------------------------------------------------------------

class TestParenthesisHelpers:
    def test_wrap_in_parentheses_visible(self):
        child = Leaf(token.NAME, "x")
        parent = Node(syms.expr_stmt, [child])
        wrap_in_parentheses(parent, child, visible=True)
        new_child = parent.children[0]
        assert new_child.type == syms.atom
        assert new_child.children[0].value == "("
        assert new_child.children[2].value == ")"

    def test_wrap_in_parentheses_invisible(self):
        child = Leaf(token.NAME, "x")
        parent = Node(syms.expr_stmt, [child])
        wrap_in_parentheses(parent, child, visible=False)
        new_child = parent.children[0]
        assert new_child.children[0].value == ""
        assert new_child.children[2].value == ""

    def test_unwrap_singleton_parenthesis_success(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, x, rpar])
        result = unwrap_singleton_parenthesis(node)
        assert result is x

    def test_unwrap_singleton_parenthesis_wrong_count(self):
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, rpar])
        assert unwrap_singleton_parenthesis(node) is None

    def test_unwrap_singleton_parenthesis_wrong_brackets(self):
        lsqb = Leaf(token.LSQB, "[")
        x = Leaf(token.NAME, "x")
        rsqb = Leaf(token.RSQB, "]")
        node = Node(syms.atom, [lsqb, x, rsqb])
        assert unwrap_singleton_parenthesis(node) is None

    def test_ensure_visible_lpar(self):
        leaf = Leaf(token.LPAR, "")
        ensure_visible(leaf)
        assert leaf.value == "("

    def test_ensure_visible_rpar(self):
        leaf = Leaf(token.RPAR, "")
        ensure_visible(leaf)
        assert leaf.value == ")"

    def test_ensure_visible_other(self):
        leaf = Leaf(token.NAME, "x")
        ensure_visible(leaf)
        assert leaf.value == "x"


# ---------------------------------------------------------------------------
# is_with_or_async_with_stmt / is_async_stmt_or_funcdef
# ---------------------------------------------------------------------------

class TestAsyncWith:
    def test_is_with_stmt_true(self):
        leaf = Leaf(token.NAME, "with")
        Node(syms.with_stmt, [leaf])
        assert is_with_or_async_with_stmt(leaf) is True

    def test_is_with_stmt_false_wrong_value(self):
        leaf = Leaf(token.NAME, "for")
        Node(syms.with_stmt, [leaf])
        assert is_with_or_async_with_stmt(leaf) is False

    def test_is_async_with_stmt_true(self):
        with_stmt = Node(syms.with_stmt, [Leaf(token.NAME, "with")])
        async_leaf = Leaf(token.ASYNC, "async")
        Node(syms.async_stmt, [async_leaf, with_stmt])
        assert is_with_or_async_with_stmt(async_leaf) is True

    def test_is_async_stmt_or_funcdef_true(self):
        async_leaf = Leaf(token.ASYNC, "async")
        Node(syms.async_stmt, [async_leaf])
        assert is_async_stmt_or_funcdef(async_leaf) is True

    def test_is_async_stmt_or_funcdef_false(self):
        leaf = Leaf(token.NAME, "async")
        assert is_async_stmt_or_funcdef(leaf) is False


# ---------------------------------------------------------------------------
# is_import
# ---------------------------------------------------------------------------

class TestIsImport:
    def test_import_name(self):
        leaf = Leaf(token.NAME, "import")
        Node(syms.import_name, [leaf])
        assert is_import(leaf) is True

    def test_from_import(self):
        leaf = Leaf(token.NAME, "from")
        Node(syms.import_from, [leaf])
        assert is_import(leaf) is True

    def test_not_import(self):
        leaf = Leaf(token.NAME, "x")
        Node(syms.expr_stmt, [leaf])
        assert is_import(leaf) is False


# ---------------------------------------------------------------------------
# furthest_ancestor_with_last_leaf
# ---------------------------------------------------------------------------

class TestFurthestAncestorWithLastLeaf:
    def test_leaf_with_no_parent(self):
        leaf = Leaf(token.NAME, "x")
        result = furthest_ancestor_with_last_leaf(leaf)
        assert result is leaf

    def test_leaf_is_last_child(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        parent = Node(syms.expr_stmt, [a, b])
        result = furthest_ancestor_with_last_leaf(b)
        assert result is parent

    def test_leaf_not_last_child(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        Node(syms.expr_stmt, [a, b])
        result = furthest_ancestor_with_last_leaf(a)
        assert result is a


# ---------------------------------------------------------------------------
# has_sibling_with_type
# ---------------------------------------------------------------------------

class TestHasSiblingWithType:
    def test_has_sibling_before(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        Node(syms.expr_stmt, [a, b])
        assert has_sibling_with_type(b, token.NAME) is True

    def test_has_sibling_after(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        Node(syms.expr_stmt, [a, b])
        assert has_sibling_with_type(a, token.NUMBER) is True

    def test_no_sibling(self):
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NUMBER, "1")
        Node(syms.expr_stmt, [a, b])
        assert has_sibling_with_type(a, token.COMMA) is False

    def test_no_parent(self):
        leaf = Leaf(token.NAME, "x")
        assert has_sibling_with_type(leaf, token.NAME) is False


# ---------------------------------------------------------------------------
# is_docstring
# ---------------------------------------------------------------------------

class TestIsDocstring:
    def test_non_string_leaf(self):
        leaf = Leaf(token.NUMBER, "42")
        assert is_docstring(leaf) is False

    def test_bytes_string_not_docstring(self):
        leaf = Leaf(token.STRING, 'b"hello"')
        assert is_docstring(leaf) is False

    def test_fstring_not_docstring(self):
        leaf = Leaf(token.STRING, 'f"hello"')
        assert is_docstring(leaf) is False

    def test_string_in_file_input(self):
        string_leaf = Leaf(token.STRING, '"docstring"')
        simple_stmt = Node(syms.simple_stmt, [string_leaf, Leaf(token.NEWLINE, "\n")])
        Node(syms.file_input, [simple_stmt])
        assert is_docstring(string_leaf) is True

    def test_string_not_in_docstring_position(self):
        string_leaf = Leaf(token.STRING, '"not a docstring"')
        Node(syms.expr_stmt, [string_leaf])
        assert is_docstring(string_leaf) is False


# ---------------------------------------------------------------------------
# is_one_sequence_between
# ---------------------------------------------------------------------------

class TestIsOneSequenceBetween:
    def _make_leaves_with_brackets(self):
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        lpar.bracket_depth = 0
        x.bracket_depth = 1
        rpar.bracket_depth = 0
        return lpar, x, rpar

    def test_wrong_bracket_types(self):
        lpar = Leaf(token.LSQB, "[")
        rpar = Leaf(token.RSQB, "]")
        assert is_one_sequence_between(lpar, rpar, [lpar, rpar]) is False

    def test_opening_not_in_leaves(self):
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        lpar.bracket_depth = 0
        rpar.bracket_depth = 0
        # lpar not in leaves list
        assert is_one_sequence_between(lpar, rpar, [rpar]) is False

    def test_one_sequence_no_commas(self):
        lpar, x, rpar = self._make_leaves_with_brackets()
        assert is_one_sequence_between(lpar, rpar, [lpar, x, rpar]) is True

    def test_one_comma_no_special_parent(self):
        # Comma at correct depth but no arglist/typedargslist parent: commas==1 < 2
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        y = Leaf(token.NAME, "y")
        rpar = Leaf(token.RPAR, ")")
        lpar.bracket_depth = 0
        x.bracket_depth = 1
        comma.bracket_depth = 1
        y.bracket_depth = 1
        rpar.bracket_depth = 0
        # comma has no parent, so only one comma counted
        assert is_one_sequence_between(lpar, rpar, [lpar, x, comma, y, rpar]) is True

    def test_comma_with_arglist_parent_returns_false(self):
        # Comma whose parent is syms.arglist triggers the extra commas += 1 and break
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        y = Leaf(token.NAME, "y")
        rpar = Leaf(token.RPAR, ")")
        lpar.bracket_depth = 0
        x.bracket_depth = 1
        comma.bracket_depth = 1
        y.bracket_depth = 1
        rpar.bracket_depth = 0
        Node(syms.arglist, [x, comma, y])
        assert is_one_sequence_between(lpar, rpar, [lpar, x, comma, y, rpar]) is False

    def test_comma_with_typedargslist_parent_returns_false(self):
        # Comma whose parent is syms.typedargslist triggers the extra commas += 1 and break
        lpar = Leaf(token.LPAR, "(")
        x = Leaf(token.NAME, "x")
        comma = Leaf(token.COMMA, ",")
        y = Leaf(token.NAME, "y")
        rpar = Leaf(token.RPAR, ")")
        lpar.bracket_depth = 0
        x.bracket_depth = 1
        comma.bracket_depth = 1
        y.bracket_depth = 1
        rpar.bracket_depth = 0
        Node(syms.typedargslist, [x, comma, y])
        assert is_one_sequence_between(lpar, rpar, [lpar, x, comma, y, rpar]) is False


# ---------------------------------------------------------------------------
# get_annotation_type / is_part_of_annotation
# ---------------------------------------------------------------------------

class TestAnnotationType:
    def test_no_parent_returns_none(self):
        leaf = Leaf(token.NAME, "int")
        # No parent chain at all
        result = get_annotation_type(leaf)
        assert result is None

    def test_return_annotation(self):
        # Simulating: -> int
        rarrow = Leaf(55, "->")  # RARROW = 55
        int_leaf = Leaf(token.NAME, "int")
        inner = Node(syms.atom, [int_leaf])
        # rarrow is prev_sibling of inner in the parent
        Node(syms.expr_stmt, [rarrow, inner])
        result = get_annotation_type(int_leaf)
        assert result == "return"

    def test_is_part_of_annotation_false(self):
        leaf = Leaf(token.NAME, "x")
        Node(syms.expr_stmt, [leaf])
        assert is_part_of_annotation(leaf) is False


# ---------------------------------------------------------------------------
# is_stub_body / is_stub_suite
# ---------------------------------------------------------------------------

class TestStubBody:
    def _make_ellipsis_atom(self):
        from blib2to3.pytree import Leaf as L
        d1 = L(token.DOT, ".")
        d2 = L(token.DOT, ".")
        d3 = L(token.DOT, ".")
        return Node(syms.atom, [d1, d2, d3])

    def test_is_stub_body_true(self):
        ellipsis = self._make_ellipsis_atom()
        newline = Leaf(token.NEWLINE, "\n")
        simple_stmt = Node(syms.simple_stmt, [ellipsis, newline])
        assert is_stub_body(simple_stmt) is True

    def test_is_stub_body_false_wrong_type(self):
        leaf = Leaf(token.NAME, "x")
        assert is_stub_body(leaf) is False

    def test_is_stub_body_false_wrong_child_count(self):
        x = Leaf(token.NAME, "x")
        simple_stmt = Node(syms.simple_stmt, [x])
        assert is_stub_body(simple_stmt) is False

    def test_is_stub_suite_true(self):
        ellipsis = self._make_ellipsis_atom()
        newline_tok = Leaf(token.NEWLINE, "\n")
        simple_stmt = Node(syms.simple_stmt, [ellipsis, newline_tok])

        newline = Leaf(token.NEWLINE, "\n")
        indent = Leaf(token.INDENT, "    ")
        dedent = Leaf(token.DEDENT, "")
        suite = Node(syms.suite, [newline, indent, simple_stmt, dedent])
        Node(syms.funcdef, [suite])
        assert is_stub_suite(suite) is True

    def test_is_stub_suite_false_wrong_parent(self):
        newline = Leaf(token.NEWLINE, "\n")
        indent = Leaf(token.INDENT, "    ")
        x = Leaf(token.NAME, "x")
        simple_stmt = Node(syms.simple_stmt, [x])
        dedent = Leaf(token.DEDENT, "")
        suite = Node(syms.suite, [newline, indent, simple_stmt, dedent])
        Node(syms.for_stmt, [suite])
        assert is_stub_suite(suite) is False


# ---------------------------------------------------------------------------
# is_parent_function_or_class
# ---------------------------------------------------------------------------

class TestIsParentFunctionOrClass:
    def test_funcdef_parent(self):
        stmt = Node(syms.simple_stmt, [Leaf(token.NAME, "x")])
        Node(syms.funcdef, [stmt])
        assert is_parent_function_or_class(stmt) is True

    def test_classdef_parent(self):
        stmt = Node(syms.simple_stmt, [Leaf(token.NAME, "x")])
        Node(syms.classdef, [stmt])
        assert is_parent_function_or_class(stmt) is True

    def test_other_parent(self):
        stmt = Node(syms.simple_stmt, [Leaf(token.NAME, "x")])
        Node(syms.for_stmt, [stmt])
        assert is_parent_function_or_class(stmt) is False


# ---------------------------------------------------------------------------
# whitespace
# ---------------------------------------------------------------------------

class TestWhitespace:
    """Tests for the whitespace() function."""

    def test_always_no_space_rpar(self):
        # RPAR is in CLOSING_BRACKETS ⊂ ALWAYS_NO_SPACE → returns ""
        leaf = Leaf(token.RPAR, ")")
        result = whitespace(leaf, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_always_no_space_comma(self):
        # COMMA is in ALWAYS_NO_SPACE → returns ""
        leaf = Leaf(token.COMMA, ",")
        result = whitespace(leaf, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_always_no_space_rsqb(self):
        # RSQB is in CLOSING_BRACKETS ⊂ ALWAYS_NO_SPACE → returns ""
        leaf = Leaf(token.RSQB, "]")
        result = whitespace(leaf, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_comment_returns_doublespace(self):
        # COMMENT always gets DOUBLESPACE prefix
        name = Leaf(token.NAME, "x")
        comment = Leaf(token.COMMENT, "# hi")
        Node(syms.simple_stmt, [name, comment])
        result = whitespace(comment, complex_subscript=False, mode=Mode())
        assert result == "  "

    def test_colon_outside_subscript_returns_empty(self):
        # COLON in expr_stmt (not subscript/subscriptlist/sliceop) → NO
        name = Leaf(token.NAME, "x")
        colon = Leaf(token.COLON, ":")
        Node(syms.expr_stmt, [name, colon])
        result = whitespace(colon, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_prev_is_opening_bracket_returns_empty(self):
        # prev sibling is LPAR → NO
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        Node(syms.atom, [lpar, name, rpar])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_prev_is_bang_returns_empty(self):
        # prev sibling is BANG → NO
        bang = Leaf(token.BANG, "!")
        name = Leaf(token.NAME, "x")
        Node(syms.expr_stmt, [bang, name])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_parameters_no_prev_returns_empty(self):
        # p.type == parameters, no prev (first child) → NO
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        name = Leaf(token.NAME, "x")
        # Build: funcdef( "def", NAME, parameters( LPAR, NAME, RPAR ) )
        parameters = Node(syms.parameters, [lpar, name, rpar])
        Node(syms.funcdef, [Leaf(token.NAME, "def"), Leaf(token.NAME, "f"), parameters])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_parameters_prev_not_comma_returns_empty(self):
        # p.type == parameters, prev is STAR (not COMMA) → NO
        lpar = Leaf(token.LPAR, "(")
        star = Leaf(token.STAR, "*")
        name = Leaf(token.NAME, "x")
        rpar = Leaf(token.RPAR, ")")
        parameters = Node(syms.parameters, [lpar, star, name, rpar])
        Node(syms.funcdef, [Leaf(token.NAME, "def"), Leaf(token.NAME, "f"), parameters])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_arglist_prev_comma_returns_space(self):
        # p.type == arglist, prev is COMMA → falls through → SPACE
        a = Leaf(token.NAME, "a")
        comma = Leaf(token.COMMA, ",")
        b = Leaf(token.NAME, "b")
        Node(syms.arglist, [a, comma, b])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == " "

    def test_varargslist_prev_comma_returns_empty(self):
        # p.type == varargslist, prev exists and is not COMMA means return NO
        # but prev IS comma: do NOT return NO, fall through → SPACE
        star = Leaf(token.STAR, "*")
        name = Leaf(token.NAME, "args")
        Node(syms.varargslist, [star, name])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_varargslist_prev_is_not_comma_returns_empty(self):
        # p.type == varargslist, prev is NAME (not COMMA) → NO
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        Node(syms.varargslist, [a, b])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_typedargslist_no_prev_returns_empty(self):
        # p.type == typedargslist, no prev → NO
        lpar = Leaf(token.LPAR, "(")
        name = Leaf(token.NAME, "x")
        parameters = Node(syms.parameters, [lpar, Node(syms.typedargslist, [name])])
        Node(syms.funcdef, [Leaf(token.NAME, "def"), Leaf(token.NAME, "f"), parameters])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_typedargslist_prev_comma_returns_space(self):
        # p.type == typedargslist, prev is COMMA → falls through → SPACE
        a = Leaf(token.NAME, "a")
        comma = Leaf(token.COMMA, ",")
        b = Leaf(token.NAME, "b")
        typedargslist = Node(syms.typedargslist, [a, comma, b])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        Node(syms.parameters, [lpar, typedargslist, rpar])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == " "

    def test_typedargslist_prev_not_comma_returns_empty(self):
        # p.type == typedargslist, prev is NAME (not COMMA, not EQUAL) → NO
        a = Leaf(token.NAME, "a")
        b = Leaf(token.NAME, "b")
        typedargslist = Node(syms.typedargslist, [a, b])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        Node(syms.parameters, [lpar, typedargslist, rpar])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_trailer_lpar_returns_empty(self):
        # p.type == trailer, t == LPAR → NO
        name = Leaf(token.NAME, "func")
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        trailer = Node(syms.trailer, [lpar, rpar])
        Node(syms.power, [name, trailer])
        result = whitespace(lpar, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_trailer_dot_no_prev_returns_empty(self):
        # p.type == trailer, no prev, t == DOT → NO
        dot = Leaf(token.DOT, ".")
        attr = Leaf(token.NAME, "attr")
        trailer = Node(syms.trailer, [dot, attr])
        Node(syms.power, [Leaf(token.NAME, "obj"), trailer])
        result = whitespace(dot, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_argument_equal_returns_empty(self):
        # p.type == argument, t == EQUAL → NO
        name = Leaf(token.NAME, "x")
        equal = Leaf(token.EQUAL, "=")
        val = Leaf(token.NUMBER, "1")
        Node(syms.argument, [name, equal, val])
        result = whitespace(equal, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_decorator_returns_empty(self):
        # p.type == decorator → NO
        at = Leaf(token.AT, "@")
        name = Leaf(token.NAME, "decorator")
        newline = Leaf(token.NEWLINE, "\n")
        Node(syms.decorator, [at, name, newline])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_dotted_name_with_prev_returns_empty(self):
        # p.type == dotted_name, prev exists → NO
        a = Leaf(token.NAME, "a")
        dot = Leaf(token.DOT, ".")
        b = Leaf(token.NAME, "b")
        Node(syms.dotted_name, [a, dot, b])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_classdef_lpar_returns_empty(self):
        # p.type == classdef, t == LPAR → NO
        kw = Leaf(token.NAME, "class")
        name = Leaf(token.NAME, "Foo")
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        colon = Leaf(token.COLON, ":")
        suite = Leaf(token.NAME, "pass")
        Node(syms.classdef, [kw, name, lpar, rpar, colon, suite])
        result = whitespace(lpar, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_subscript_no_prev_no_subscriptlist_parent_returns_empty(self):
        # p.type == subscript, no prev, parent.type != subscriptlist → NO
        colon = Leaf(token.COLON, ":")
        subscript = Node(syms.subscript, [colon])
        lsqb = Leaf(token.LSQB, "[")
        rsqb = Leaf(token.RSQB, "]")
        Node(syms.trailer, [lsqb, subscript, rsqb])
        result = whitespace(colon, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_atom_dot_with_prev_returns_empty(self):
        # p.type == atom, prev exists, t == DOT → NO
        x = Leaf(token.NAME, "x")
        dot = Leaf(token.DOT, ".")
        Node(syms.atom, [x, dot])
        result = whitespace(dot, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_dictsetmaker_doublestar_prev_returns_empty(self):
        # p.type == dictsetmaker, prev is DOUBLESTAR → NO
        doublestar = Leaf(token.DOUBLESTAR, "**")
        name = Leaf(token.NAME, "d")
        Node(syms.dictsetmaker, [doublestar, name])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_import_from_import_keyword_returns_space(self):
        # p.type == import_from, t == NAME, v == "import" → SPACE
        from_kw = Leaf(token.NAME, "from")
        mod = Leaf(token.NAME, "os")
        import_kw = Leaf(token.NAME, "import")
        star = Leaf(token.STAR, "*")
        Node(syms.import_from, [from_kw, mod, import_kw, star])
        result = whitespace(import_kw, complex_subscript=False, mode=Mode())
        assert result == " "

    def test_import_from_dot_returns_empty(self):
        # p.type == import_from, t == DOT → NO (when prev is also DOT)
        from_kw = Leaf(token.NAME, "from")
        dot1 = Leaf(token.DOT, ".")
        dot2 = Leaf(token.DOT, ".")
        import_kw = Leaf(token.NAME, "import")
        mod = Leaf(token.NAME, "x")
        Node(syms.import_from, [from_kw, dot1, dot2, import_kw, mod])
        result = whitespace(dot2, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_sliceop_returns_empty(self):
        # p.type == sliceop → NO
        colon = Leaf(token.COLON, ":")
        num = Leaf(token.NUMBER, "2")
        sliceop = Node(syms.sliceop, [colon, num])
        # build subscript parent
        colon2 = Leaf(token.COLON, ":")
        subscript = Node(syms.subscript, [colon2, sliceop])
        lsqb = Leaf(token.LSQB, "[")
        rsqb = Leaf(token.RSQB, "]")
        Node(syms.trailer, [lsqb, subscript, rsqb])
        result = whitespace(num, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_except_clause_star_returns_empty(self):
        # p.type == except_clause, t == STAR → NO
        except_kw = Leaf(token.NAME, "except")
        star = Leaf(token.STAR, "*")
        exc_name = Leaf(token.NAME, "Exception")
        Node(syms.except_clause, [except_kw, star, exc_name])
        result = whitespace(star, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_default_returns_space(self):
        # NAME after COMMA in expr_stmt (not a special-cased parent) → SPACE
        a = Leaf(token.NAME, "a")
        comma = Leaf(token.COMMA, ",")
        b = Leaf(token.NAME, "b")
        Node(syms.expr_stmt, [a, comma, b])
        result = whitespace(b, complex_subscript=False, mode=Mode())
        assert result == " "

    def test_typedargslist_equal_after_typed_name_returns_space(self):
        # p.type == typedargslist, t == EQUAL, prev type not in TYPED_NAMES → NO
        # In practice EQUAL after NAME in typedargslist:
        name = Leaf(token.NAME, "x")
        equal = Leaf(token.EQUAL, "=")
        val = Leaf(token.NUMBER, "1")
        typedargslist = Node(syms.typedargslist, [name, equal, val])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        Node(syms.parameters, [lpar, typedargslist, rpar])
        result = whitespace(equal, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_factor_no_prev_prevp_opening_bracket_returns_empty(self):
        # p.type == factor, no prev, prevp is LPAR → NO
        minus = Leaf(token.MINUS, "-")
        num = Leaf(token.NUMBER, "1")
        factor = Node(syms.factor, [minus, num])
        lpar = Leaf(token.LPAR, "(")
        rpar = Leaf(token.RPAR, ")")
        Node(syms.atom, [lpar, factor, rpar])
        result = whitespace(minus, complex_subscript=False, mode=Mode())
        assert result == ""

    def test_factor_name_prev_returns_empty(self):
        # p.type == factor, t in {NAME, NUMBER, STRING}, prev exists → NO
        tilde = Leaf(token.TILDE, "~")
        name = Leaf(token.NAME, "x")
        Node(syms.factor, [tilde, name])
        result = whitespace(name, complex_subscript=False, mode=Mode())
        assert result == ""
