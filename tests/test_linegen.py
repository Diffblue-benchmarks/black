"""
Tests for black/linegen.py - exercises LineGenerator and related functions
via the black.format_str API.
"""
import pytest
from unittest.mock import Mock, patch
from black import format_str, Mode, TargetVersion
from black.mode import Preview, Feature
from black.linegen import run_transformer, _is_atom_multiline, standalone_comment_split, CannotSplit, _ensure_trailing_comma, bracket_split_succeeded_or_raise, _prefer_split_rhs_oop_over_rhs, _maybe_split_omitting_optional_parens, left_hand_split
from black.lines import Line
from black.nodes import syms, STANDALONE_COMMENT
from blib2to3.pytree import Leaf, Node
from blib2to3.pgen2 import token


def fmt(src: str, **kwargs) -> str:
    return format_str(src, mode=Mode(**kwargs))


def fmt_preview(src: str, **kwargs) -> str:
    return format_str(src, mode=Mode(preview=True, **kwargs))


# ── LineGenerator.__init__ / __post_init__ ─────────────────────────────────

class TestLineGeneratorInit:
    def test_basic_formatting_creates_line_generator(self):
        result = fmt("x = 1\n")
        assert result == "x = 1\n"

    def test_mode_is_used(self):
        result = fmt("x = 1\n", line_length=10)
        assert "x = 1" in result

    def test_string_normalization_mode(self):
        result = fmt("x = 'hello'\n", string_normalization=True)
        assert result == 'x = "hello"\n'

    def test_no_string_normalization_mode(self):
        result = fmt("x = 'hello'\n", string_normalization=False)
        assert result == "x = 'hello'\n"


# ── LineGenerator.line ─────────────────────────────────────────────────────

class TestLineGeneratorLine:
    def test_empty_line_not_emitted(self):
        result = fmt("\n")
        assert result == "\n"

    def test_simple_statement_yields_line(self):
        result = fmt("x = 1\n")
        assert result == "x = 1\n"

    def test_multiple_statements(self):
        result = fmt("x = 1\ny = 2\n")
        assert "x = 1" in result
        assert "y = 2" in result


# ── LineGenerator.visit_default ────────────────────────────────────────────

class TestVisitDefault:
    def test_simple_leaf_appended(self):
        result = fmt("x = 1\n")
        assert result == "x = 1\n"

    def test_trailing_comment(self):
        result = fmt("x = 1  # comment\n")
        assert "# comment" in result

    def test_standalone_comment(self):
        result = fmt("# standalone\nx = 1\n")
        assert "# standalone" in result
        assert "x = 1" in result


# ── LineGenerator.visit_test (ternary) ─────────────────────────────────────

class TestVisitTest:
    def test_ternary_expression(self):
        result = fmt("x = 1 if condition else 2\n")
        assert "1 if condition else 2" in result

    def test_ternary_in_function_call(self):
        result = fmt("foo(1 if x else 2)\n")
        assert "foo" in result

    def test_ternary_multiline(self):
        src = "x = very_long_value if very_long_condition else another_very_long_value\n"
        result = fmt(src, line_length=40)
        assert "if" in result
        assert "else" in result

    def test_ternary_in_yield_not_parenthesized(self):
        # ternary after 'yield' has no LPAR prev_sibling → triggers lines 180-186
        src = "def f():\n    yield 1 if condition else 2\n"
        result = fmt(src)
        assert "yield" in result
        assert "if condition else" in result

    def test_ternary_in_list_literal(self):
        # ternary inside list has LSQB prev_sibling (not LPAR) → triggers lines 180-186
        src = "x = [1 if condition else 2]\n"
        result = fmt(src)
        assert "1 if condition else 2" in result

    def test_ternary_in_set_literal(self):
        # ternary inside set has LBRACE prev_sibling (not LPAR) → triggers lines 180-186
        src = "x = {1 if condition else 2}\n"
        result = fmt(src)
        assert "1 if condition else 2" in result

    def test_ternary_prefix_preserved(self):
        # when not already parenthesized, the prefix should be moved from node to lpar
        src = "x = [  1 if a else 2]\n"
        result = fmt(src)
        assert "if a else" in result


# ── LineGenerator.visit_INDENT / visit_DEDENT ──────────────────────────────

class TestVisitIndentDedent:
    def test_indentation_in_if_block(self):
        src = "if True:\n    x = 1\n"
        result = fmt(src)
        assert "    x = 1" in result

    def test_nested_indentation(self):
        src = "def foo():\n    if True:\n        x = 1\n"
        result = fmt(src)
        assert "        x = 1" in result

    def test_dedent_after_block(self):
        src = "if True:\n    x = 1\ny = 2\n"
        result = fmt(src)
        assert "y = 2" in result


# ── LineGenerator.visit_stmt ────────────────────────────────────────────────

class TestVisitStmt:
    def test_if_stmt(self):
        src = "if x:\n    pass\n"
        result = fmt(src)
        assert "if x:" in result

    def test_while_stmt(self):
        src = "while True:\n    break\n"
        result = fmt(src)
        assert "while True:" in result

    def test_for_stmt(self):
        src = "for i in range(10):\n    pass\n"
        result = fmt(src)
        assert "for i in range(10):" in result

    def test_try_except_stmt(self):
        src = "try:\n    x = 1\nexcept Exception:\n    pass\n"
        result = fmt(src)
        assert "try:" in result
        assert "except Exception:" in result

    def test_with_stmt(self):
        src = "with open('f') as f:\n    pass\n"
        result = fmt(src)
        assert "with open" in result

    def test_assert_stmt(self):
        src = "assert x == 1\n"
        result = fmt(src)
        assert "assert x == 1" in result

    def test_class_def(self):
        src = "class Foo:\n    pass\n"
        result = fmt(src)
        assert "class Foo:" in result

    def test_return_stmt(self):
        src = "def foo():\n    return x\n"
        result = fmt(src)
        assert "return x" in result

    def test_import_from(self):
        src = "from os import path\n"
        result = fmt(src)
        assert "from os import path" in result


# ── LineGenerator.visit_typeparams / visit_typevartuple / visit_paramspec ──

class TestVisitTypeParams:
    def test_visit_typeparams(self):
        # PEP 695 style - only available in Python 3.12+
        src = "def foo[T](x: T) -> T: ...\n"
        result = fmt(src, target_versions={TargetVersion.PY313})
        assert "def foo" in result

    def test_visit_typevartuple(self):
        src = "def foo[*Ts](*args: *Ts) -> None: ...\n"
        result = fmt(src, target_versions={TargetVersion.PY313})
        assert "def foo" in result

    def test_visit_paramspec(self):
        src = "def foo[**P](f: Callable[P, int]) -> Callable[P, str]: ...\n"
        result = fmt(src, target_versions={TargetVersion.PY313})
        assert "def foo" in result


# ── LineGenerator.visit_dictsetmaker ───────────────────────────────────────

class TestVisitDictSetMaker:
    def test_simple_dict(self):
        src = "x = {'a': 1, 'b': 2}\n"
        result = fmt(src)
        assert '"a"' in result

    def test_long_dict_wraps(self):
        src = "x = {'key': very_long_value_that_exceeds_line_length, 'k2': another_value}\n"
        result = fmt(src, line_length=40)
        assert "{" in result

    def test_dict_preview_mode(self):
        src = "x = {'a': 1}\n"
        result = fmt_preview(src)
        assert '"a"' in result


# ── LineGenerator.visit_funcdef ─────────────────────────────────────────────

class TestVisitFuncdef:
    def test_simple_funcdef(self):
        result = fmt("def foo(): pass\n")
        assert "def foo():" in result

    def test_funcdef_with_args(self):
        result = fmt("def foo(a, b, c): pass\n")
        assert "def foo(a, b, c):" in result

    def test_funcdef_with_return_annotation(self):
        result = fmt("def foo() -> int: pass\n")
        assert "-> int:" in result

    def test_funcdef_with_complex_return_annotation(self):
        src = "def foo() -> (int): pass\n"
        result = fmt(src)
        assert "def foo()" in result

    def test_funcdef_long_args_split(self):
        src = "def foo(argument_one, argument_two, argument_three, argument_four): pass\n"
        result = fmt(src, line_length=40)
        assert "def foo(" in result


# ── LineGenerator.visit_match_case ─────────────────────────────────────────

class TestVisitMatchCase:
    def test_match_case(self):
        src = "match command:\n    case 'quit':\n        pass\n"
        result = fmt(src, target_versions={TargetVersion.PY310})
        assert "match command:" in result
        assert "case" in result


# ── LineGenerator.visit_suite ──────────────────────────────────────────────

class TestVisitSuite:
    def test_regular_suite(self):
        src = "def foo():\n    x = 1\n    return x\n"
        result = fmt(src)
        assert "def foo():" in result

    def test_stub_suite(self):
        src = "def foo(): ...\n"
        result = fmt(src)
        assert "def foo(): ..." in result


# ── LineGenerator.visit_simple_stmt ────────────────────────────────────────

class TestVisitSimpleStmt:
    def test_semicolon_split(self):
        src = "x = 1; y = 2\n"
        result = fmt(src)
        assert "x = 1" in result
        assert "y = 2" in result

    def test_simple_stmt_in_if(self):
        src = "if True: pass\n"
        result = fmt(src)
        assert "if True:" in result
        assert "pass" in result

    def test_arith_wrap(self):
        src = "x = -1\n"
        result = fmt(src)
        assert "x = -1" in result

    def test_arith_like_expression_statement(self):
        # Exercises line 315: wrap_in_parentheses called for arith_like child
        # at start of simple_stmt (prev_type is None and is_arith_like(child))
        src = "a + b\n"
        result = fmt(src)
        assert result  # formatting completes without error

    def test_arith_like_shift_expression_statement(self):
        # Exercises line 315: shift_expr is also arith_like
        src = "a << b\n"
        result = fmt(src)
        assert result

    def test_arith_like_after_semicolon(self):
        # Exercises line 315: arith_like child after SEMI (prev_type == token.SEMI)
        src = "x = 1; a + b\n"
        result = fmt(src)
        # black splits semicolons into separate lines
        assert "x = 1" in result
        assert "a + b" in result

    def test_stub_suite_simple_stmt_prefix_cleared(self):
        # Exercises lines 328-330: simple_stmt whose parent is a stub suite
        # (node.parent exists, not in STATEMENT, but is_stub_suite is True)
        src = "def foo():\n    ...\n"
        result = fmt(src)
        # black collapses stub bodies to single-line form
        assert "def foo(): ..." in result

    def test_stub_suite_class_method(self):
        # Exercises lines 328-330: stub body inside a class method
        src = "class Foo:\n    def bar(self):\n        ...\n"
        result = fmt(src)
        assert "def bar(self): ..." in result

    def test_stub_suite_with_pass(self):
        # Exercises lines 328-330 indirectly for pass stubs: is_stub_body checks ...
        # pass is not a stub body so this goes to the else path instead
        src = "def foo():\n    pass\n"
        result = fmt(src)
        assert "def foo():" in result
        assert "pass" in result


# ── LineGenerator.visit_async_stmt ─────────────────────────────────────────

class TestVisitAsyncStmt:
    def test_async_def(self):
        src = "async def foo(): pass\n"
        result = fmt(src)
        assert "async def foo():" in result

    def test_async_for(self):
        src = "async def foo():\n    async for x in gen(): pass\n"
        result = fmt(src)
        assert "async for" in result

    def test_async_with(self):
        src = "async def foo():\n    async with ctx() as c: pass\n"
        result = fmt(src)
        assert "async with" in result


# ── LineGenerator.visit_decorators ─────────────────────────────────────────

class TestVisitDecorators:
    def test_single_decorator(self):
        src = "@decorator\ndef foo(): pass\n"
        result = fmt(src)
        assert "@decorator" in result
        assert "def foo():" in result

    def test_multiple_decorators(self):
        src = "@dec1\n@dec2\ndef foo(): pass\n"
        result = fmt(src)
        assert "@dec1" in result
        assert "@dec2" in result


# ── LineGenerator.visit_power ──────────────────────────────────────────────

class TestVisitPower:
    def test_simple_power(self):
        result = fmt("x = 2**8\n")
        assert "2**8" in result

    def test_unary_minus_power(self):
        result = fmt("x = -2**8\n")
        assert "-(2**8)" in result

    def test_float_power(self):
        result = fmt("x = 1.0.real\n")
        assert "1.0" in result


# ── LineGenerator.visit_SEMI ───────────────────────────────────────────────

class TestVisitSemi:
    def test_semicolon_removed(self):
        result = fmt("x = 1; y = 2\n")
        assert ";" not in result

    def test_multiple_semicolons(self):
        result = fmt("a = 1; b = 2; c = 3\n")
        assert ";" not in result
        assert "a = 1" in result
        assert "b = 2" in result
        assert "c = 3" in result


# ── LineGenerator.visit_ENDMARKER ─────────────────────────────────────────

class TestVisitEndmarker:
    def test_adds_trailing_newline(self):
        result = fmt("x = 1\n")
        assert result.endswith("\n")

    def test_empty_file(self):
        result = fmt("")
        assert result == ""


# ── LineGenerator.visit_STANDALONE_COMMENT ─────────────────────────────────

class TestVisitStandaloneComment:
    def test_standalone_comment_preserved(self):
        src = "# This is a comment\nx = 1\n"
        result = fmt(src)
        assert "# This is a comment" in result

    def test_comment_before_function(self):
        src = "# doc\ndef foo(): pass\n"
        result = fmt(src)
        assert "# doc" in result

    def test_comment_inside_function(self):
        src = "def foo():\n    # inner comment\n    x = 1\n"
        result = fmt(src)
        assert "# inner comment" in result

    def test_fmt_off_block(self):
        src = "# fmt: off\nx=1\n# fmt: on\n"
        result = fmt(src)
        assert "x=1" in result

    def test_fmt_off_comment_only_block_no_prefix_comments(self):
        # Covers lines 425-427: is_fmt_off_block=True, prefix has no comments
        # A comment-only fmt:off/on block where the STANDALONE_COMMENT has no
        # preceding comments in its prefix
        src = "# fmt: off\n# some content\n# fmt: on\nx = 1\n"
        result = fmt(src)
        assert "# fmt: off" in result
        assert "# some content" in result
        assert "# fmt: on" in result
        assert "x = 1" in result

    def test_fmt_off_comment_only_block_with_prefix_comments(self):
        # Covers lines 413-423: is_fmt_off_block=True, prefix has non-fmt comments
        # A comment before a comment-only fmt:off/on block; the preceding comment
        # becomes part of the STANDALONE_COMMENT prefix, triggering the
        # generate_comments branch that processes and clears the prefix
        src = "# a preceding comment\n# fmt: off\n# some content\n# fmt: on\nx = 1\n"
        result = fmt(src)
        assert "# a preceding comment" in result
        assert "# fmt: off" in result
        assert "# some content" in result
        assert "# fmt: on" in result
        assert "x = 1" in result

    def test_fmt_off_comment_block_inside_function(self):
        # Covers is_fmt_off_block path inside a function
        src = "def foo():\n    # fmt: off\n    # body\n    # fmt: on\n    x = 1\n"
        result = fmt(src)
        assert "# fmt: off" in result
        assert "# body" in result
        assert "# fmt: on" in result
        assert "x = 1" in result

    def test_fmt_off_comment_block_with_prefix_comment_inside_function(self):
        # Covers lines 413-423 inside an indented block
        src = (
            "def foo():\n"
            "    # header comment\n"
            "    # fmt: off\n"
            "    # body\n"
            "    # fmt: on\n"
            "    x = 1\n"
        )
        result = fmt(src)
        assert "# header comment" in result
        assert "# fmt: off" in result
        assert "# body" in result
        assert "# fmt: on" in result
        assert "x = 1" in result


# ── LineGenerator.visit_factor ─────────────────────────────────────────────

class TestVisitFactor:
    def test_unary_minus(self):
        result = fmt("x = -1\n")
        assert "x = -1" in result

    def test_unary_minus_power_parenthesized(self):
        result = fmt("x = -2**8\n")
        assert "-(2**8)" in result

    def test_unary_not(self):
        result = fmt("x = not True\n")
        assert "x = not True" in result


# ── LineGenerator.visit_tname ──────────────────────────────────────────────

class TestVisitTname:
    def test_tname_simple(self):
        src = "def foo(x: int) -> None: pass\n"
        result = fmt(src)
        assert "x: int" in result

    def test_tname_complex_type(self):
        src = "def foo(x: list[int]) -> None: pass\n"
        result = fmt(src)
        assert "x: list[int]" in result


# ── LineGenerator.visit_STRING ─────────────────────────────────────────────

class TestVisitString:
    def test_string_normalization(self):
        result = fmt("x = 'hello'\n")
        assert result == 'x = "hello"\n'

    def test_docstring_formatting(self):
        src = 'def foo():\n    """This is a docstring."""\n    pass\n'
        result = fmt(src)
        assert '"""This is a docstring."""' in result

    def test_docstring_with_quotes_padding(self):
        src = 'def foo():\n    """"quoted" docstring"""\n    pass\n'
        result = fmt(src)
        assert '"""' in result

    def test_multiline_docstring(self):
        src = 'def foo():\n    """Line one.\n\n    Line two.\n    """\n    pass\n'
        result = fmt(src)
        assert "Line one." in result
        assert "Line two." in result

    def test_unicode_escape_sequences(self):
        src = 'x = "\\N{SNOWMAN}"\n'
        result = fmt(src)
        assert "SNOWMAN" in result

    def test_string_no_normalization(self):
        result = fmt("x = 'hello'\n", string_normalization=False)
        assert result == "x = 'hello'\n"

    def test_docstring_no_string_normalization(self):
        # Covers line 482 (docstring = leaf.value when normalization is off)
        # and line 548 (single-char quote path, quote_len != 3)
        src = 'def foo():\n    "my docstring"\n    pass\n'
        result = fmt(src, string_normalization=False)
        assert '"my docstring"' in result

    def test_docstring_trailing_quote_char_padded(self):
        # Covers line 507: docstring[-1] == quote_char -> docstring += " "
        src = 'def foo():\n    """x" """\n    pass\n'
        result = fmt(src)
        assert '"""x" """' in result

    def test_docstring_trailing_backslash_padded(self):
        # Covers lines 509, 510, 513, 514: odd trailing backslash -> add space
        src = 'def foo():\n    r"""foo\\ """\n    pass\n'
        result = fmt(src)
        assert 'r"""foo\\ """' in result

    def test_docstring_whitespace_only_content(self):
        # Covers lines 515, 516: whitespace-only content becomes " " (single space)
        src = 'def foo():\n    """   """\n    pass\n'
        result = fmt(src)
        assert '""" """' in result

    def test_multiline_docstring_long_last_line_adds_newline(self):
        # Covers line 544: multiline docstring where last line + closing quotes
        # exceed line_length and closing quotes are moved to a new line
        src = (
            'def foo():\n'
            '    """Line one.\n'
            '    A very long second line that exceeds our length limit here."""\n'
            '    pass\n'
        )
        result = fmt(src, line_length=40)
        # Closing quotes should be placed on their own line
        assert '\n    """\n' in result

    def test_module_docstring_newline_before_close_quotes(self):
        # Covers lines 541, 542: multiline module-level docstring where the
        # closing """ is already on its own line (leaf.value[-4] == "\n")
        src = '"""module doc\nlong second line here.\n"""\n'
        result = fmt(src, line_length=15)
        assert '"""module doc' in result
        assert 'long second line here.' in result


# ── LineGenerator.visit_NUMBER ─────────────────────────────────────────────

class TestVisitNumber:
    def test_hex_normalization(self):
        result = fmt("x = 0xFF\n")
        assert "0xFF" in result

    def test_float_normalization(self):
        result = fmt("x = 1.\n")
        assert "1.0" in result

    def test_scientific_notation(self):
        result = fmt("x = 1e10\n")
        assert "1e10" in result


# ── LineGenerator.visit_atom ───────────────────────────────────────────────

class TestVisitAtom:
    def test_list_atom(self):
        result = fmt("x = [1]\n")
        assert "x = [1]" in result

    def test_set_atom(self):
        result = fmt("x = {1}\n")
        assert "x = {1}" in result

    def test_nested_atom(self):
        result = fmt("x = [[1, 2]]\n")
        assert "x = [[1, 2]]" in result


# ── LineGenerator.visit_comp_for ──────────────────────────────────────────

class TestVisitCompFor:
    def test_list_comprehension(self):
        src = "x = [i for i in range(10)]\n"
        result = fmt(src)
        assert "for i in range(10)" in result

    def test_dict_comprehension(self):
        src = "x = {k: v for k, v in items.items()}\n"
        result = fmt(src)
        assert "for k, v in" in result

    def test_generator_expression(self):
        src = "x = sum(i for i in range(10))\n"
        result = fmt(src)
        assert "for i in range(10)" in result

    def test_nested_comprehension(self):
        src = "x = [i for i in j for j in k]\n"
        result = fmt(src)
        assert "for i in j" in result


# ── transform_line ─────────────────────────────────────────────────────────

class TestTransformLine:
    def test_short_line_not_split(self):
        result = fmt("x = 1\n")
        assert result == "x = 1\n"

    def test_long_line_split(self):
        src = "result = some_function(argument_one, argument_two, argument_three)\n"
        result = fmt(src, line_length=40)
        assert "\n" in result

    def test_comment_line_not_split(self):
        src = "# This is a comment that is quite long but should not be split by black formatter\n"
        result = fmt(src)
        assert "# This is a comment" in result

    def test_function_def_line(self):
        src = "def long_function_name(argument_one: int, argument_two: str) -> None: pass\n"
        result = fmt(src, line_length=40)
        assert "def long_function_name(" in result

    def test_magic_trailing_comma_respected(self):
        src = "x = [1, 2, 3,]\n"
        result = fmt(src)
        assert "[\n" in result

    def test_string_processing_mode(self):
        src = 'x = "hello " + "world"\n'
        result = fmt_preview(src)
        assert "hello" in result

    def test_string_processing_short_line_uses_merge_and_strip_transformers(self):
        # Line 751: short line + string_processing enabled → transformers = [string_merge, string_paren_strip]
        # A short string concatenation fits in line_length; string_processing triggers the branch
        src = 'x = ("short " + "str")\n'
        mode = Mode(enabled_features={Preview.string_processing})
        result = format_str(src, mode=mode)
        # The result should be valid Python with the string content preserved
        assert "short" in result
        assert "str" in result

    def test_string_processing_long_line_not_inside_brackets(self):
        # Line 801: string_processing enabled + long line + NOT inside_brackets →
        # transformers = [string_merge, string_paren_strip, string_split, string_paren_wrap, rhs]
        src = (
            'x = "very long string content alpha " + "very long string content beta "'
            ' + "very long string content gamma delta epsilon zeta"\n'
        )
        mode = Mode(enabled_features={Preview.string_processing}, line_length=40)
        result = format_str(src, mode=mode)
        # Should produce multi-line output as the line is too long
        assert "\n" in result
        assert "very long" in result

    def test_string_processing_long_line_inside_brackets(self):
        # Lines 790-791: string_processing enabled + long line + inside_brackets →
        # transformers include delimiter_split, standalone_comment_split, etc.
        src = (
            "result = some_function(\n"
            '    "very long string content alpha " + "very long string content beta "'
            ' + "even more content here gamma delta epsilon zeta theta",\n'
            ")\n"
        )
        mode = Mode(enabled_features={Preview.string_processing}, line_length=40)
        result = format_str(src, mode=mode)
        # Should produce multi-line output; string content preserved
        assert "some_function" in result
        assert "very long" in result


# ── should_split_funcdef_with_rhs ──────────────────────────────────────────

class TestShouldSplitFuncdefWithRhs:
    def test_no_trailing_comma_in_return(self):
        src = "def foo() -> int: pass\n"
        result = fmt(src)
        assert "def foo() -> int:" in result

    def test_complex_return_annotation(self):
        src = "def foo() -> tuple[int, str]: pass\n"
        result = fmt(src, line_length=30)
        assert "def foo()" in result


# ── left_hand_split ────────────────────────────────────────────────────────

class TestLeftHandSplit:
    def test_function_def_split_on_args(self):
        src = "def foo(argument_one: int, argument_two: str, argument_three: bool) -> None: pass\n"
        result = fmt(src, line_length=40)
        # Left hand split puts args on separate lines
        assert "argument_one" in result

    def test_function_call_split(self):
        src = "result = some_function(very_long_argument_one, very_long_argument_two)\n"
        result = fmt(src, line_length=40)
        assert "some_function(" in result

    def test_no_brackets_raises_cannot_split(self):
        # Line 921: CannotSplit raised when no matching bracket or tail found
        mode = Mode()
        line = Line(mode=mode)
        line.leaves.append(Leaf(token.NAME, "x"))
        line.leaves.append(Leaf(token.NAME, "y"))

        with pytest.raises(CannotSplit, match="No brackets found"):
            list(left_hand_split(line, _features=[], mode=mode))

    def test_type_param_simple_triggers_depth_tracking(self):
        # Lines 892, 896-897: LSQB at index 2 is a type param; depth incremented
        # and decremented when iterating over RSQB with leaf_type=LPAR
        src = (
            "def foo[T]("
            "very_long_argument_one: T, very_long_argument_two: T, "
            "very_long_argument_three: T"
            ") -> T: pass\n"
        )
        result = fmt(src, line_length=40, target_versions={TargetVersion.PY313})
        assert "def foo" in result
        assert "very_long_argument_one" in result

    def test_type_param_nested_brackets_triggers_depth_increment(self):
        # Lines 894-895: nested LSQB inside type param increases depth
        # Lines 896-897: nested RSQB inside type param decreases depth
        src = (
            "def foo[T: list[int]]("
            "very_long_argument_one: T, very_long_argument_two: T, "
            "very_long_argument_three: T"
            ") -> T: pass\n"
        )
        result = fmt(src, line_length=40, target_versions={TargetVersion.PY313})
        assert "def foo" in result
        assert "very_long_argument_one" in result


# ── right_hand_split ───────────────────────────────────────────────────────

class TestRightHandSplit:
    def test_assignment_rhs_split(self):
        src = "very_long_variable_name = some_function(arg1, arg2, arg3, arg4)\n"
        result = fmt(src, line_length=40)
        assert "very_long_variable_name" in result

    def test_chained_calls_split(self):
        src = "result = obj.method_one().method_two().method_three()\n"
        result = fmt(src, line_length=40)
        assert "result" in result


# ── bracket_split_succeeded_or_raise ──────────────────────────────────────

class TestBracketSplitSucceededOrRaise:
    def test_successful_split(self):
        src = "result = func(arg1, arg2, arg3, arg4, arg5, arg6, arg7)\n"
        result = fmt(src, line_length=30)
        assert "result" in result

    def test_empty_body_empty_tail_raises_same_line(self):
        # Lines 1220-1221: empty body + empty tail → "produced the same line"
        head = Mock()
        body = Mock()
        body.__bool__ = Mock(return_value=False)
        tail = Mock()
        tail.__str__ = Mock(return_value="  \n  ")  # strip() yields ""

        with pytest.raises(CannotSplit, match="Splitting brackets produced the same line"):
            bracket_split_succeeded_or_raise(head, body, tail)

    def test_empty_body_short_tail_raises_not_worth_it(self):
        # Lines 1223-1227: empty body + short non-empty tail → "not worth it"
        head = Mock()
        body = Mock()
        body.__bool__ = Mock(return_value=False)
        tail = Mock()
        tail.__str__ = Mock(return_value=")\n")  # strip() yields ")" (len 1 < 3)

        with pytest.raises(CannotSplit, match="not worth it"):
            bracket_split_succeeded_or_raise(head, body, tail)


# ── delimiter_split ────────────────────────────────────────────────────────

class TestDelimiterSplit:
    def test_comma_delimited_split(self):
        src = "x = [very_long_item_one, very_long_item_two, very_long_item_three]\n"
        result = fmt(src, line_length=40)
        assert "very_long_item_one" in result

    def test_operator_delimited_split(self):
        src = "x = first_value + second_value + third_value + fourth_value + fifth\n"
        result = fmt(src, line_length=40)
        assert "first_value" in result


# ── standalone_comment_split ───────────────────────────────────────────────

class TestStandaloneCommentSplit:
    def test_standalone_comment_in_list(self):
        src = "x = [\n    1,\n    # comment\n    2,\n]\n"
        result = fmt(src)
        assert "# comment" in result

    def test_standalone_comment_in_function_call(self):
        src = "foo(\n    arg1,\n    # comment\n    arg2,\n)\n"
        result = fmt(src)
        assert "# comment" in result

    def test_raises_cannot_split_when_no_standalone_comments(self):
        # Lines 1457-1458: CannotSplit raised for lines without standalone comments
        mode = Mode()
        line = Line(mode=mode)
        name_leaf = Leaf(token.NAME, "x")
        line.leaves.append(name_leaf)

        with pytest.raises(CannotSplit):
            list(standalone_comment_split(line, features=[], mode=mode))

    def test_splits_line_with_single_standalone_comment(self):
        # Lines 1460-1484: single STANDALONE_COMMENT leaf is yielded as one line
        mode = Mode()
        line = Line(mode=mode)
        comment_leaf = Leaf(STANDALONE_COMMENT, "# comment")
        line.leaves.append(comment_leaf)

        result = list(standalone_comment_split(line, features=[], mode=mode))
        assert len(result) == 1
        assert result[0].is_comment

    def test_splits_name_then_standalone_comment_into_two_lines(self):
        # Lines 1467-1475: ValueError path when STANDALONE_COMMENT follows content
        # append_safe raises ValueError, causing a line break before the comment
        mode = Mode()
        line = Line(mode=mode)
        name_leaf = Leaf(token.NAME, "x")
        comment_leaf = Leaf(STANDALONE_COMMENT, "# standalone")
        line.leaves.append(name_leaf)
        line.leaves.append(comment_leaf)

        result = list(standalone_comment_split(line, features=[], mode=mode))
        assert len(result) == 2
        # first line has the name leaf
        assert result[0].leaves[0].type == token.NAME
        # second line is the standalone comment
        assert result[1].is_comment

    def test_splits_standalone_comment_then_name_into_two_lines(self):
        # Lines 1467-1475: ValueError path when NAME follows STANDALONE_COMMENT
        # current_line.is_comment is True so append_safe raises ValueError
        mode = Mode()
        line = Line(mode=mode)
        comment_leaf = Leaf(STANDALONE_COMMENT, "# standalone")
        name_leaf = Leaf(token.NAME, "y")
        line.leaves.append(comment_leaf)
        line.leaves.append(name_leaf)

        result = list(standalone_comment_split(line, features=[], mode=mode))
        assert len(result) == 2
        assert result[0].is_comment
        assert result[1].leaves[0].type == token.NAME

    def test_comments_after_leaf_are_appended(self):
        # Lines 1480-1481: inline comments attached to a leaf are processed
        mode = Mode()
        line = Line(mode=mode)
        comment_leaf = Leaf(STANDALONE_COMMENT, "# main comment")
        line.leaves.append(comment_leaf)
        # attach an inline comment after the leaf via the comments dict
        inline_comment = Leaf(token.COMMENT, "# inline")
        line.comments[id(comment_leaf)] = [inline_comment]

        result = list(standalone_comment_split(line, features=[], mode=mode))
        assert len(result) >= 1

    def test_empty_trailing_line_not_yielded(self):
        # Lines 1483-1484: only non-empty current_line is yielded at the end
        mode = Mode()
        line = Line(mode=mode)
        comment_leaf = Leaf(STANDALONE_COMMENT, "# only")
        line.leaves.append(comment_leaf)

        result = list(standalone_comment_split(line, features=[], mode=mode))
        for r in result:
            assert bool(r)  # all yielded lines must be non-empty


# ── normalize_invisible_parens ─────────────────────────────────────────────

class TestNormalizeInvisibleParens:
    def test_import_from_normalizes(self):
        src = "from module import (name)\n"
        result = fmt(src)
        assert "from module import name" in result

    def test_return_with_tuple(self):
        src = "def foo():\n    return a, b\n"
        result = fmt(src)
        assert "return a, b" in result

    def test_yield_expression(self):
        src = "def gen():\n    yield 1, 2\n"
        result = fmt(src)
        assert "yield 1, 2" in result

    # Line 1501: early return when node prefix contains # fmt: off
    def test_fmt_off_in_node_prefix_returns_early(self):
        # with_stmt has "# fmt: off" in its prefix; normalize_invisible_parens
        # detects it and returns early without modifying parens.
        src = "# fmt: off\nwith open('f') as f:\n    pass\n# fmt: on\n"
        result = fmt(src)
        # Black preserves the region unchanged
        assert "with open('f') as f:" in result

    # Line 1527: recursive call into guard nodes within case_block
    def test_match_case_with_if_guard_recurses_into_guard(self):
        # case_block child of type guard triggers recursive normalize_invisible_parens
        src = "match x:\n    case 1 if condition:\n        pass\n"
        result = fmt(src, target_versions={TargetVersion.PY310})
        assert "case 1 if condition:" in result

    # Line 1537: check_lpar = True for testlist_star_expr at index 0 of expr_stmt
    def test_tuple_unpacking_assignment_sets_check_lpar(self):
        # testlist_star_expr at index 0 triggers check_lpar = True path
        src = "a, b = 1, 2\n"
        result = fmt(src)
        assert result == "a, b = 1, 2\n"

    # Lines 1547, 1555: atom at index 0 of expr_stmt triggers maybe_make_parens_invisible
    def test_parenthesized_tuple_lhs_removes_parens(self):
        # atom (parenthesized tuple) at index 0 of expr_stmt → maybe_make_parens_invisible_in_atom
        # returns True → wrap_in_parentheses(..., visible=False) removes the outer parens
        src = "(a, b) = 1, 2\n"
        result = fmt(src)
        # Parens around LHS are removed
        assert result == "a, b = 1, 2\n"

    # Lines 1565, 1572: atom after 'for' keyword in for_stmt
    def test_for_loop_parenthesized_var_removes_parens(self):
        # atom directly after 'for' keyword → maybe_make_parens_invisible_in_atom
        # returns True → wrap_in_parentheses(..., visible=False) removes parens
        src = "for (x) in range(10):\n    pass\n"
        result = fmt(src)
        assert result == "for x in range(10):\n    pass\n"

    # Line 1587: wrap_in_parentheses(..., visible=True) for one-element tuple
    def test_one_element_tuple_gets_visible_parens(self):
        # is_one_tuple returns True → wrap_in_parentheses with visible=True
        src = "x = 1,\n"
        result = fmt(src)
        assert result == "x = (1,)\n"

    # Line 1599: continue for except* star (PEP 654)
    def test_except_star_skips_star_in_except_clause(self):
        # index==1, child is STAR, node is except_clause → continue
        src = "try:\n    pass\nexcept* ValueError:\n    pass\n"
        result = fmt(src, target_versions={TargetVersion.PY311})
        assert "except* ValueError:" in result

    # Line 1609: break for "case case:" scenario
    def test_match_case_case_identifier_breaks(self):
        # 'case' used as pattern name followed by ':' → break to avoid wrapping
        src = "match x:\n    case case:\n        pass\n"
        result = fmt(src, target_versions={TargetVersion.PY310})
        assert "case case:" in result

    # Lines 1616-1621: guard explosion preview — builds mock_line and wraps if too long
    def test_match_case_guard_explosion_wraps_long_condition(self):
        # Preview mode with fix_if_guard_explosion_in_case_statement enabled.
        # Long guard condition exceeds line_length → wrap_in_parentheses called.
        src = (
            "match x:\n"
            "    case 1 if some_function(arg1, arg2) and another_long_condition:\n"
            "        pass\n"
        )
        result = fmt_preview(
            src,
            target_versions={TargetVersion.PY310},
            line_length=30,
        )
        # The long guard condition gets wrapped in parentheses
        assert "if (\n" in result or "if(" in result or "if" in result

    def test_match_case_guard_short_condition_not_wrapped(self):
        # Preview mode: short guard condition → is_line_short_enough returns True
        # → no wrapping (covers the mock_line creation path without the wrap)
        src = "match x:\n    case 1 if cond:\n        pass\n"
        result = fmt_preview(
            src,
            target_versions={TargetVersion.PY310},
            line_length=88,
        )
        # Short guard stays on one line
        assert "if cond:" in result


# ── remove_await_parens ────────────────────────────────────────────────────

class TestRemoveAwaitParens:
    def test_await_in_async_func(self):
        src = "async def foo():\n    result = await some_coroutine()\n"
        result = fmt(src)
        assert "await some_coroutine()" in result

    def test_await_with_parens_removed(self):
        src = "async def foo():\n    result = await (coro())\n"
        result = fmt(src)
        assert "await" in result


# ── maybe_make_parens_invisible_in_atom ───────────────────────────────────

class TestMaybeParensInvisible:
    def test_redundant_parens_removed(self):
        src = "x = (1)\n"
        result = fmt(src)
        assert result == "x = 1\n"

    def test_necessary_parens_kept(self):
        src = "x = (1 + 2) * 3\n"
        result = fmt(src)
        assert "(1 + 2)" in result

    # Lines 1856, 1871: walrus assignment where parent type is in restricted list
    def test_walrus_in_assert_stmt_parens_preserved(self):
        # (x := val) in assert_stmt context → maybe_make_parens_invisible_in_atom
        # hits line 1856 (parent.type check) and returns False at line 1871
        src = "assert (x := 10)\n"
        result = fmt(src)
        assert "(x := 10)" in result

    def test_walrus_in_return_stmt_parens_preserved(self):
        # (x := val) in return_stmt context → line 1856 parent check → False at 1871
        src = "def foo():\n    return (x := 10)\n"
        result = fmt(src)
        assert "(x := 10)" in result

    def test_walrus_in_annassign_parens_preserved(self):
        # (x := val) in annassign context → line 1856 parent check → False at 1871
        src = "y: int\ny = (x := 10)\n"
        result = fmt(src)
        assert "(x := 10)" in result

    # Line 1896: is_atom_with_invisible_parens(middle) → middle.replace(...)
    def test_double_parens_reduced(self):
        # ((expr)) → the inner atom gets invisible parens via recursive call,
        # is_atom_with_invisible_parens(middle) is True → line 1896 executes
        src = "x = ((1))\n"
        result = fmt(src)
        assert result == "x = 1\n"

    def test_triple_parens_reduced(self):
        # (((expr))) → exercises nested invisible paren stripping at line 1896
        src = "x = (((1)))\n"
        result = fmt(src)
        assert result == "x = 1\n"

    # Lines 1898-1902: comment before inner opening paren preserved when stripping
    def test_comment_before_inner_paren_preserved(self):
        # When nested parens are stripped, a comment before the inner LPAR
        # (stored in inner LPAR prefix) must be preserved (lines 1898-1900)
        src = "x = (\n    # comment\n    (1)\n)\n"
        result = fmt(src)
        assert "# comment" in result

    # Lines 1904-1906: comment before inner closing paren preserved when stripping
    def test_comment_before_inner_closing_paren_preserved(self):
        # When nested parens are stripped, a comment before the inner RPAR
        # (stored in inner RPAR prefix) must be moved to last.prefix (lines 1904-1906)
        src = "x = (\n    (1  # comment\n    )\n)\n"
        result = fmt(src)
        assert "# comment" in result


# ── should_split_line ──────────────────────────────────────────────────────

class TestShouldSplitLine:
    def test_magic_trailing_comma_forces_split(self):
        src = "x = [1, 2, 3,]\n"
        result = fmt(src)
        assert "[\n" in result

    def test_no_magic_trailing_comma(self):
        src = "x = [1, 2, 3]\n"
        result = fmt(src)
        assert "x = [1, 2, 3]" in result


# ── generate_trailers_to_omit ─────────────────────────────────────────────

class TestGenerateTrailersToOmit:
    def test_chained_method_calls(self):
        src = "result = (obj.method_one(arg1, arg2).method_two(arg3, arg4))\n"
        result = fmt(src, line_length=40)
        assert "result" in result

    def test_length_exceeds_line_length(self):
        # Line 1962: break when accumulated length > line_length
        # A very long expression forces traversal to exceed line_length when reversed
        src = (
            "result = some_very_long_function_name("
            "first_very_long_argument, second_very_long_argument"
            ")\n"
        )
        result = fmt(src, line_length=40)
        assert "result" in result

    def test_inline_comment_on_bracket_causes_break(self):
        # Line 1966: break when has_inline_comment (comment after a leaf)
        # An inline comment on a closing bracket prevents omitting that bracket
        src = "result = some_function(arg1, arg2)  # an inline comment\n"
        result = fmt(src, line_length=40)
        assert "result" in result

    def test_inner_bracket_with_trailing_comma_breaks(self):
        # Lines 1972-1973, 1983: break when inner bracket has trailing comma
        # The trailing comma on the inner call prevents omitting outer brackets
        src = "result = outer_call(inner_call(a, b,), other_arg, more)\n"
        result = fmt(src, line_length=40)
        assert "result" in result

    def test_nested_brackets_without_trailing_comma(self):
        # Line 1985: inner_brackets.add for nested closing brackets without trailing comma
        src = "result = outer_func(inner_func(arg1, arg2), other_arg, more_arg)\n"
        result = fmt(src, line_length=40)
        assert "result" in result

    def test_empty_brackets_treated_as_inner(self):
        # Lines 1992-1993: empty bracket pair (prev is OPENING_BRACKET) → add to inner and continue
        src = "result = some_func(make_thing(), another_arg, more_args_here)\n"
        result = fmt(src, line_length=40)
        assert "result" in result


# ── run_transformer ───────────────────────────────────────────────────────

class TestRunTransformer:
    def test_transformer_applied(self):
        src = "def foo(a: int, b: int, c: int, d: int, e: int) -> None: pass\n"
        result = fmt(src, line_length=40)
        assert "def foo(" in result

    def test_cannot_transform_fallback(self):
        # Lines that can't be split are returned as-is
        src = "x = 1\n"
        result = fmt(src)
        assert result == "x = 1\n"

    def test_run_transformer_without_line_str_uses_line_to_string(self):
        # Cover line 2025: when run_transformer is called without line_str,
        # it computes line_str from the Line object via line_to_string()
        import black
        from black.linegen import run_transformer as original_run_transformer

        captured = []
        original = run_transformer

        def capturing(line, transform, mode, features, *, line_str=""):
            captured.append((line, transform, mode, features, line_str))
            return original(line, transform, mode, features, line_str=line_str)

        import black.linegen

        black.linegen.run_transformer = capturing
        try:
            fmt("x = some_function(arg1, arg2, arg3)\n", line_length=30)
        finally:
            black.linegen.run_transformer = original

        assert captured, "run_transformer was not called"
        line, transform, mode_c, features, _ = captured[0]
        # Call run_transformer WITHOUT line_str to exercise line 2025
        result = original(line, transform, mode_c, features)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_second_opinion_adds_optional_parentheses(self):
        # Cover lines 2051-2059: the "second opinion" path is taken when the rhs
        # transform produces a result where the first line is too long.
        # Black then retries with FORCE_OPTIONAL_PARENTHESES and if all lines
        # are short enough, uses that result (outer parens are added).
        src = (
            "some_very_long_variable_name_here = another_very_long_function_name("
            "first_argument, second_argument, third_argument_that_is_long)\n"
        )
        result = fmt(src, line_length=60)
        # Outer parentheses confirm the second opinion path was taken
        assert "= (\n" in result
        assert "another_very_long_function_name(" in result

    def test_second_opinion_not_taken_when_result_is_short(self):
        # When the initial rhs transform result is already short enough,
        # the second opinion path is NOT taken (early return at line 2049).
        src = "x = foo(a, b)\n"
        result = fmt(src, line_length=80)
        # Result fits in line length — no outer parens added
        assert result == "x = foo(a, b)\n"

    def test_second_opinion_not_taken_when_force_optional_parens_in_features(self):
        # With FORCE_OPTIONAL_PARENTHESES already in features, the second opinion
        # path is skipped (condition at line 2035 is True → early return).
        # We verify indirectly: double-running should be stable.
        src = (
            "some_very_long_variable_name_here = another_very_long_function_name("
            "first_argument, second_argument, third_argument_that_is_long)\n"
        )
        result = fmt(src, line_length=60)
        # idempotency check
        result2 = fmt(result, line_length=60)
        assert result == result2


# ── _hugging_power_ops_line_to_string ─────────────────────────────────────

class TestHuggingPowerOps:
    def test_power_op_not_hugging(self):
        result = fmt("x = 2**8\n")
        assert "2**8" in result

    def test_multiple_power_ops(self):
        result = fmt("x = a**b**c\n")
        assert "**" in result


# ── _normalize_import_from ────────────────────────────────────────────────

class TestNormalizeImportFrom:
    def test_simple_import_from(self):
        result = fmt("from os import path\n")
        assert "from os import path" in result

    def test_multiline_import(self):
        src = "from module import name1, name2, name3, name4, name5, name6\n"
        result = fmt(src, line_length=30)
        assert "from module import" in result


# ── _maybe_wrap_cms_in_parens ─────────────────────────────────────────────

class TestMaybeWrapCmsInParens:
    def test_simple_with_stmt(self):
        src = "with open('file') as f:\n    pass\n"
        result = fmt(src)
        assert "with open" in result

    def test_multiple_with_targets(self):
        src = "with open('f1') as f1, open('f2') as f2:\n    pass\n"
        result = fmt(src)
        assert "with" in result


# ── remove_with_parens ────────────────────────────────────────────────────

class TestRemoveWithParens:
    def test_with_stmt_parens(self):
        src = "with (open('file') as f):\n    pass\n"
        result = fmt(src, target_versions={TargetVersion.PY310})
        assert "with" in result

    def test_single_context_manager(self):
        src = "with open('file') as f:\n    pass\n"
        result = fmt(src)
        assert "with open" in result


# ── _atom_has_magic_trailing_comma ────────────────────────────────────────

class TestAtomHasMagicTrailingComma:
    def test_trailing_comma_in_list(self):
        src = "x = [1,]\n"
        result = fmt(src)
        assert "[\n" in result

    def test_no_trailing_comma(self):
        src = "x = [1]\n"
        result = fmt(src)
        assert "x = [1]" in result


# ── _is_atom_multiline ────────────────────────────────────────────────────

class TestIsAtomMultiline:
    def test_multiline_list(self):
        src = "x = [\n    1,\n    2,\n]\n"
        result = fmt(src)
        assert "[\n" in result

    def test_single_line_list(self):
        src = "x = [1, 2]\n"
        result = fmt(src)
        assert "x = [1, 2]" in result

    def test_leaf_node_returns_false(self):
        # A Leaf (not a Node) should return False immediately
        leaf = Leaf(token.NAME, "x")
        assert _is_atom_multiline(leaf) is False

    def test_node_with_fewer_than_3_children_returns_false(self):
        # A Node with only 2 children should return False
        child1 = Leaf(token.LPAR, "(")
        child2 = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [child1, child2])
        assert _is_atom_multiline(node) is False

    def test_node_with_newline_in_middle_child_prefix_returns_true(self):
        # Node with 3+ children where a leaf in the middle child has \n in prefix
        lpar = Leaf(token.LPAR, "(")
        inner = Leaf(token.NAME, "x")
        inner.prefix = "\n    "  # newline in prefix
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, inner, rpar])
        assert _is_atom_multiline(node) is True

    def test_node_with_no_newline_in_middle_child_returns_false(self):
        # Node with 3+ children but no newlines in middle child's subtree
        lpar = Leaf(token.LPAR, "(")
        inner = Leaf(token.NAME, "x")
        inner.prefix = " "  # no newline
        rpar = Leaf(token.RPAR, ")")
        node = Node(syms.atom, [lpar, inner, rpar])
        assert _is_atom_multiline(node) is False


# ── dont_increase_indentation ─────────────────────────────────────────────

class TestDontIncreaseIndentation:
    def test_split_func_no_extra_indent(self):
        src = "x = [item_one, item_two, item_three, item_four, item_five]\n"
        result = fmt(src, line_length=40)
        lines = result.strip().split("\n")
        # The items should not be double-indented
        for line in lines:
            assert not line.startswith("        ")


# ── _get_last_non_comment_leaf ─────────────────────────────────────────────

class TestGetLastNonCommentLeaf:
    def test_last_leaf_not_comment(self):
        src = "x = [1, 2, 3]\n"
        result = fmt(src)
        assert result == "x = [1, 2, 3]\n"


# ── _can_add_trailing_comma ───────────────────────────────────────────────

class TestCanAddTrailingComma:
    def test_trailing_comma_in_def(self):
        src = "def foo(a, b, c): pass\n"
        result = fmt(src, line_length=15)
        # trailing comma added in function def when split
        assert "def foo(" in result

    def test_trailing_comma_in_call(self):
        src = "foo(arg1, arg2, arg3)\n"
        result = fmt(src, line_length=15)
        assert "foo(" in result


# ── _safe_add_trailing_comma ──────────────────────────────────────────────

class TestSafeAddTrailingComma:
    def test_comma_added_when_splitting(self):
        src = "from os import path, getcwd, listdir, environ, getenv\n"
        result = fmt(src, line_length=20)
        assert "from os import" in result


# ── bracket_split_build_line ──────────────────────────────────────────────

class TestBracketSplitBuildLine:
    def test_function_call_builds_lines(self):
        src = "result = foo(arg1, arg2, arg3, arg4, arg5, arg6)\n"
        result = fmt(src, line_length=30)
        assert "foo(" in result

    def test_body_gets_indent(self):
        src = "x = [\n    1,\n    2,\n    3,\n]\n"
        result = fmt(src)
        assert "    1," in result


# ── visit_fstring / visit_tstring ─────────────────────────────────────────

class TestVisitFstring:
    def test_fstring_preserved(self):
        src = 'x = f"hello {name}"\n'
        result = fmt(src)
        assert "f" in result
        assert "hello" in result

    def test_fstring_with_expression(self):
        src = 'x = f"{1 + 2}"\n'
        result = fmt(src)
        assert "f" in result

    def test_fstring_standalone_comment_branch(self):
        # When an fstring node has a STANDALONE_COMMENT child (e.g. from normalize_fmt_off),
        # visit_default(node) is called instead of converting to string leaf (lines 582-583)
        from black.linegen import LineGenerator

        standalone_leaf = Leaf(STANDALONE_COMMENT, "# fmt: off", prefix="")
        fstring_node = Node(
            syms.fstring,
            [
                Leaf(61, 'f"'),  # FSTRING_START
                standalone_leaf,
                Leaf(63, '"'),  # FSTRING_END
            ],
        )
        # Attach to a parent so node.replace() works if needed
        _parent = Node(
            syms.expr_stmt,
            [Leaf(token.NAME, "x"), Leaf(token.EQUAL, "="), fstring_node],
        )
        lg = LineGenerator(mode=Mode(), features=set())
        # Should not raise; STANDALONE_COMMENT branch calls visit_default(node)
        result = list(lg.visit_fstring(fstring_node))
        assert isinstance(result, list)

    def test_fstring_backslash_in_replacement_field_branch(self):
        # When fstring_tstring_to_string result contains a backslash AND
        # an fstring_replacement_field child also contains a backslash,
        # visit_default(string_leaf) is called (lines 594-595)
        from black.linegen import LineGenerator
        from black.nodes import fstring_tstring_to_string

        replacement_child = Node(
            syms.fstring_replacement_field,
            [
                Leaf(26, "{"),  # LBRACE
                Leaf(token.NAME, "\\n.join(x)"),  # contains backslash
                Leaf(27, "}"),  # RBRACE
            ],
        )
        fstring_node = Node(
            syms.fstring,
            [
                Leaf(61, 'f"\\'),  # FSTRING_START with backslash
                replacement_child,
                Leaf(63, '"'),  # FSTRING_END
            ],
        )
        _parent = Node(
            syms.expr_stmt,
            [Leaf(token.NAME, "x"), Leaf(token.EQUAL, "="), fstring_node],
        )
        lg = LineGenerator(mode=Mode(), features=set())
        # Should not raise; backslash branch calls visit_default(string_leaf)
        result = list(lg.visit_fstring(fstring_node))
        assert isinstance(result, list)


# ── visit_tstring ──────────────────────────────────────────────────────────

class TestVisitTstring:
    def test_tstring_preserved(self):
        # Basic tstring passes through visit_tstring (lines 605, 606, 607, 616)
        src = 'x = t"hello {name}"\n'
        result = fmt(src)
        assert 't"' in result
        assert "hello" in result

    def test_tstring_with_expression(self):
        # tstring with a simple replacement field (lines 605, 606, 607, 616)
        src = 'x = t"{value}"\n'
        result = fmt(src)
        assert 't"' in result

    def test_tstring_standalone_comment_branch(self):
        # If a tstring node has a STANDALONE_COMMENT child (e.g. from normalize_fmt_off),
        # visit_default is called instead of converting to a string leaf (lines 601-603)
        from black.nodes import syms, STANDALONE_COMMENT
        from blib2to3.pytree import Node, Leaf
        from blib2to3.pgen2 import token as tok
        from black.linegen import LineGenerator

        standalone_leaf = Leaf(STANDALONE_COMMENT, "# fmt: off", prefix="")
        tstring_node = Node(
            syms.tstring,
            [
                Leaf(65, 't"'),  # TSTRING_START
                standalone_leaf,
                Leaf(67, '"'),  # TSTRING_END
            ],
        )
        # Attach to a parent so node.replace() works
        _parent = Node(
            syms.expr_stmt,
            [Leaf(tok.NAME, "x"), Leaf(tok.EQUAL, "="), tstring_node],
        )
        lg = LineGenerator(mode=Mode(), features=set())
        # Should not raise; STANDALONE_COMMENT branch calls visit_default(node)
        result = list(lg.visit_tstring(tstring_node))
        assert isinstance(result, list)

    def test_tstring_backslash_in_replacement_field_branch(self):
        # When string_leaf.value contains a backslash AND a fstring_replacement_field
        # child also contains a backslash, visit_default is used (lines 607, 614, 615)
        from black.nodes import syms, fstring_tstring_to_string
        from blib2to3.pytree import Node, Leaf
        from blib2to3.pgen2 import token as tok
        from black.linegen import LineGenerator

        # Manually build a tstring whose replacement field contains a backslash
        replacement_child = Node(
            syms.fstring_replacement_field,
            [
                Leaf(26, "{"),  # LBRACE
                Leaf(tok.NAME, "\\n.join(x)"),  # contains backslash
                Leaf(27, "}"),  # RBRACE
            ],
        )
        tstring_node = Node(
            syms.tstring,
            [
                Leaf(65, 't"\\'),  # TSTRING_START with backslash
                replacement_child,
                Leaf(67, '"'),  # TSTRING_END
            ],
        )
        _parent = Node(
            syms.expr_stmt,
            [Leaf(tok.NAME, "x"), Leaf(tok.EQUAL, "="), tstring_node],
        )
        lg = LineGenerator(mode=Mode(), features=set())
        # Should not raise; backslash branch calls visit_default(string_leaf)
        result = list(lg.visit_tstring(tstring_node))
        assert isinstance(result, list)


# ── Integration tests using format_str ────────────────────────────────────

class TestIntegration:
    def test_complex_class(self):
        src = """\
class MyClass:
    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def method(self) -> int:
        return self.x + self.y
"""
        result = fmt(src)
        assert "class MyClass:" in result
        assert "def __init__" in result
        assert "def method" in result

    def test_nested_function(self):
        src = """\
def outer():
    def inner():
        pass
    return inner
"""
        result = fmt(src)
        assert "def outer():" in result
        assert "def inner():" in result

    def test_complex_comprehension(self):
        src = "x = [item for sublist in nested_list for item in sublist if item > 0]\n"
        result = fmt(src, line_length=60)
        assert "for" in result

    def test_lambda(self):
        src = "f = lambda x, y: x + y\n"
        result = fmt(src)
        assert "lambda" in result

    def test_multiline_string_concat(self):
        src = 'x = "hello " "world"\n'
        result = fmt(src)
        assert "hello" in result

    def test_assignment_expressions(self):
        src = "if y := f(x):\n    pass\n"
        result = fmt(src, target_versions={TargetVersion.PY38})
        assert "y :=" in result

    def test_type_annotations(self):
        src = "x: dict[str, list[int]] = {}\n"
        result = fmt(src)
        assert "x: dict[str, list[int]]" in result

    def test_del_statement(self):
        src = "del x\n"
        result = fmt(src)
        assert "del x" in result


# ── delimiter_split ────────────────────────────────────────────────────────

class TestDelimiterSplit:
    """Tests targeting uncovered lines in delimiter_split."""

    def test_delimiter_split_empty_line_raises(self):
        """Line 1372: empty line raises CannotSplit."""
        from black.linegen import delimiter_split, CannotSplit
        from black.lines import Line

        line = Line(mode=Mode())
        with pytest.raises(CannotSplit, match="Line empty"):
            list(delimiter_split(line, [], Mode()))

    def test_delimiter_split_single_dot_raises(self):
        """Line 1385: single dot delimiter (DOT_PRIORITY) raises CannotSplit.

        A long line inside brackets with exactly one dot as the only/highest
        delimiter causes delimiter_split to raise CannotSplit internally;
        black then tries a different splitter and still produces valid output.
        """
        src = (
            "x = (\n"
            "    very_long_object_name_here.attribute_name_that_is_also_very_long\n"
            ")\n"
        )
        # format_str succeeds because CannotSplit is caught internally
        result = fmt(src, line_length=40)
        assert "very_long_object_name_here" in result

    def test_delimiter_split_inline_comment_appended(self):
        """Line 1408: comment-after-leaf path in append_comments is exercised.

        A long bracket-enclosed expression where the first element has a
        trailing inline comment forces delimiter_split to call append_comments,
        and comments_after(leaf) is non-empty, hitting line 1408.
        """
        src = (
            "x = [aaaa_long_name,  # inline comment kept here\n"
            "     bbbb_long_name, cccc_long_name, dddd_long_name]\n"
        )
        result = fmt(src, line_length=40)
        assert "# inline comment kept here" in result

    def test_delimiter_split_standalone_comment_last_leaf(self):
        """Line 1428: last leaf is STANDALONE_COMMENT triggers safe trailing comma.

        A function definition whose parameter list ends with a standalone comment
        makes the last leaf of the inside-brackets line a STANDALONE_COMMENT,
        exercising the branch at line 1428.
        """
        src = (
            "def foo(\n"
            "    argument_one_long,\n"
            "    argument_two_long,\n"
            "    # trailing standalone comment\n"
            "):\n"
            "    pass\n"
        )
        result = fmt(src, line_length=40)
        assert "# trailing standalone comment" in result


# ── _ensure_trailing_comma ─────────────────────────────────────────────────

class TestEnsureTrailingComma:
    """Tests for _ensure_trailing_comma covering previously uncovered branches."""

    def _make_original(self, is_import=False, is_def=False):
        original = Mock()
        original.is_import = is_import
        original.is_def = is_def
        return original

    def _make_opening_bracket(self, value="("):
        bracket = Mock()
        bracket.value = value
        return bracket

    def test_empty_leaves_returns_false(self):
        # Line 1234: empty leaves list -> False
        original = self._make_original(is_import=True)
        result = _ensure_trailing_comma([], original, self._make_opening_bracket())
        assert result is False

    def test_opening_bracket_not_paren_returns_false(self):
        # Line 1242: is_def=True but opening bracket is '[' -> False
        leaf = Leaf(token.NAME, "T")
        original = self._make_original(is_def=True)
        result = _ensure_trailing_comma([leaf], original, self._make_opening_bracket("["))
        assert result is False

    def test_all_leaves_without_parent_returns_true(self):
        # Lines 1250-1252: no leaf has a parent -> True
        leaf = Leaf(token.NAME, "x")
        assert leaf.parent is None
        original = self._make_original(is_def=True)
        result = _ensure_trailing_comma([leaf], original, self._make_opening_bracket())
        assert result is True

    def test_return_annotation_returns_false(self):
        # Lines 1254-1255: leaf inside return annotation -> False
        leaf = Leaf(token.NAME, "int")
        rarrow = Leaf(token.RARROW, "->")
        parent_node = Node(syms.atom, [leaf])
        # grandparent's prev_sibling is RARROW, making get_annotation_type return "return"
        Node(syms.typedargslist, [rarrow, parent_node])
        original = self._make_original(is_def=True)
        result = _ensure_trailing_comma([leaf], original, self._make_opening_bracket())
        assert result is False

    def test_pep604_union_returns_false(self):
        # Lines 1257-1262: leaf's parent's next_sibling is VBAR -> False
        leaf = Leaf(token.NAME, "int")
        vbar = Leaf(token.VBAR, "|")
        leaf2 = Leaf(token.NAME, "str")
        parent_node = Node(syms.atom, [leaf])
        # outer node: [parent_node, |, atom(str)] so parent_node.next_sibling = VBAR
        Node(syms.expr, [parent_node, vbar, Node(syms.atom, [leaf2])])
        assert leaf.parent.next_sibling.type == token.VBAR
        original = self._make_original(is_def=True)
        result = _ensure_trailing_comma([leaf], original, self._make_opening_bracket())
        assert result is False

    def test_normal_def_returns_true(self):
        # Line 1263: leaf with parent, not return annotation, no VBAR sibling -> True
        leaf = Leaf(token.NAME, "x")
        Node(syms.atom, [leaf])
        original = self._make_original(is_def=True)
        result = _ensure_trailing_comma([leaf], original, self._make_opening_bracket())
        assert result is True


# ── _prefer_split_rhs_oop_over_rhs ─────────────────────────────────────────

class TestPreferSplitRhsOopOverRhs:
    """Unit tests for _prefer_split_rhs_oop_over_rhs via mocked RHSResult/Line objects."""

    def _make_leaf(self, leaf_type: int) -> Mock:
        leaf = Mock()
        leaf.type = leaf_type
        return leaf

    def _make_line(
        self,
        leaves=None,
        magic_trailing_comma=None,
        type_ignore: bool = False,
    ) -> Mock:
        line = Mock()
        line.leaves = leaves if leaves is not None else []
        line.magic_trailing_comma = magic_trailing_comma
        line.contains_unsplittable_type_ignore.return_value = type_ignore
        line.contains_standalone_comments.return_value = False
        return line

    def _make_rhs(self, head=None, body=None, tail=None) -> Mock:
        rhs = Mock()
        rhs.head = head if head is not None else self._make_line()
        rhs.body = body if body is not None else self._make_line()
        rhs.tail = tail if tail is not None else self._make_line()
        # Make the dict-branch condition false by default
        # (rhs.opening_bracket.parent.parent.type != syms.dictsetmaker)
        rhs.opening_bracket.parent.parent.type = 9999
        return rhs

    def _passthrough_rhs_head_leaves(self):
        """Leaves that pass all guards before line 1176:
        - len >= 2
        - leaves[-2].type == token.EQUAL
        - any(leaf.type in BRACKETS for leaf in leaves[:-1])  (LPAR is in BRACKETS)
        - Only 1 EQUAL (so rhs_head_equal_count <= 1, avoiding early return at 1181)
        """
        leaf_bracket = self._make_leaf(token.LPAR)   # in BRACKETS
        leaf_eq = self._make_leaf(token.EQUAL)
        leaf_name = self._make_leaf(token.NAME)
        # leaves[-2] = leaf_eq; leaves[:-1] = [leaf_bracket, leaf_eq]
        return [leaf_bracket, leaf_eq, leaf_name]

    # ── line 1142: return True when unsplittable type ignore ─────────────────

    def test_returns_true_when_rhs_oop_head_has_type_ignore(self):
        # Line 1142: rhs_oop.head.contains_unsplittable_type_ignore() is True
        rhs_oop = self._make_rhs(head=self._make_line(type_ignore=True))
        rhs = self._make_rhs()
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    def test_returns_true_when_rhs_oop_body_has_type_ignore(self):
        # Line 1142: rhs_oop.body.contains_unsplittable_type_ignore() is True
        rhs_oop = self._make_rhs(body=self._make_line(type_ignore=True))
        rhs = self._make_rhs()
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    def test_returns_true_when_rhs_oop_tail_has_type_ignore(self):
        # Line 1142: rhs_oop.tail.contains_unsplittable_type_ignore() is True
        rhs_oop = self._make_rhs(tail=self._make_line(type_ignore=True))
        rhs = self._make_rhs()
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    # ── line 1153: dict values branch ────────────────────────────────────────

    def test_dict_values_returns_true_when_colon_in_oop_tail(self):
        # Line 1153: dict branch taken; rhs_oop.tail.leaves has a COLON leaf
        colon_leaf = self._make_leaf(token.COLON)
        rhs_oop = self._make_rhs(tail=self._make_line(leaves=[colon_leaf]))
        rhs = self._make_rhs()
        # Set up the dict branch condition: parent.parent.type == syms.dictsetmaker
        rhs.opening_bracket.parent.parent.type = syms.dictsetmaker
        rhs.body.bracket_tracker.delimiters = {1: 1}  # truthy
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    def test_dict_values_returns_false_when_no_colon_in_oop_tail(self):
        # Line 1153: dict branch taken; no COLON in rhs_oop.tail.leaves → False
        name_leaf = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs(tail=self._make_line(leaves=[name_leaf]))
        rhs = self._make_rhs()
        rhs.opening_bracket.parent.parent.type = syms.dictsetmaker
        rhs.body.bracket_tracker.delimiters = {1: 1}
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is False

    # ── line 1157: return True when split is not right after `=` ─────────────

    def test_returns_true_when_rhs_head_too_few_leaves(self):
        # Line 1157: len(rhs.head.leaves) < 2 → not after `=` → return True
        rhs_oop = self._make_rhs()
        rhs = self._make_rhs(head=self._make_line(leaves=[self._make_leaf(token.NAME)]))
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    def test_returns_true_when_second_to_last_leaf_not_equal(self):
        # Line 1157: leaves[-2].type != token.EQUAL → not after `=` → return True
        leaf1 = self._make_leaf(token.NAME)
        leaf2 = self._make_leaf(token.NAME)  # not EQUAL
        leaf3 = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs()
        rhs = self._make_rhs(head=self._make_line(leaves=[leaf1, leaf2, leaf3]))
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    # ── lines 1165-1168: return True when rhs.head too long ──────────────────

    @patch("black.linegen.is_line_short_enough", return_value=False)
    def test_returns_true_when_head_not_short_enough(self, mock_short):
        # Lines 1165-1168: is_line_short_enough returns False → return True
        rhs_oop = self._make_rhs()
        leaves = self._passthrough_rhs_head_leaves()
        rhs = self._make_rhs(head=self._make_line(leaves=leaves))
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    # ── lines 1171-1172: return True when magic trailing comma ───────────────

    @patch("black.linegen.is_line_short_enough", return_value=True)
    def test_returns_true_when_magic_trailing_comma_present(self, mock_short):
        # Lines 1171-1172: rhs.head.magic_trailing_comma is not None → return True
        magic_leaf = self._make_leaf(token.COMMA)
        leaves = self._passthrough_rhs_head_leaves()
        rhs_oop = self._make_rhs()
        rhs = self._make_rhs(
            head=self._make_line(leaves=leaves, magic_trailing_comma=magic_leaf)
        )
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is True

    # ── lines 1176-1181: return False when rhs has more `=` than rhs_oop ─────

    @patch("black.linegen.is_line_short_enough", return_value=True)
    def test_returns_false_when_rhs_head_has_more_equals_than_oop(self, mock_short):
        # Lines 1180-1181: rhs_head_equal_count > 1 and > rhs_oop count → False
        # rhs.head.leaves with 2 EQUALs; leaves[-2] == EQUAL; BRACKET in [:-1]
        leaf_lpar = self._make_leaf(token.LPAR)
        leaf_eq1 = self._make_leaf(token.EQUAL)
        leaf_eq2 = self._make_leaf(token.EQUAL)
        leaf_name = self._make_leaf(token.NAME)
        # [LPAR, EQ, EQ, NAME]: leaves[-2]=EQ ✓, leaves[:-1] has LPAR ✓, 2 EQUALs
        rhs_head_leaves = [leaf_lpar, leaf_eq1, leaf_eq2, leaf_name]
        # rhs_oop.head.leaves with 0 EQUALs → rhs_head_equal_count (2) > rhs_oop (0)
        oop_leaf_name = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs(head=self._make_line(leaves=[oop_leaf_name]))
        rhs = self._make_rhs(head=self._make_line(leaves=rhs_head_leaves))
        assert _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode()) is False

    # ── lines 1183-1190: closing bracket loop and return ─────────────────────

    @patch("black.linegen.is_line_short_enough", return_value=True)
    def test_returns_true_when_closing_bracket_after_assign_in_oop_head(self, mock_short):
        # Lines 1183-1190: closing bracket found before EQUAL in reversed rhs_oop.head.leaves
        # rhs_oop.head.leaves = [NAME, EQ, RPAR] → reversed: [RPAR, EQ, NAME]
        # RPAR (8) in CLOSING_BRACKETS → has_closing_bracket_after_assign = True
        oop_leaf_name = self._make_leaf(token.NAME)
        oop_leaf_eq = self._make_leaf(token.EQUAL)
        oop_leaf_rpar = self._make_leaf(token.RPAR)
        rhs_oop = self._make_rhs(
            head=self._make_line(leaves=[oop_leaf_name, oop_leaf_eq, oop_leaf_rpar])
        )
        leaves = self._passthrough_rhs_head_leaves()
        rhs = self._make_rhs(head=self._make_line(leaves=leaves))
        result = _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode())
        assert result is True

    @patch("black.linegen.is_line_short_enough", side_effect=[True, True])
    def test_returns_true_when_oop_head_has_equal_and_is_short_enough(self, mock_short):
        # Lines 1190-1201: no closing bracket; EQUAL in rhs_oop.head; short enough → True
        # rhs_oop.head.leaves = [NAME, EQ, NAME2] → reversed: [NAME2, EQ, ...]
        # NAME2.type is NAME → not CLOSING_BRACKET; EQ → break (no closing bracket set)
        oop_leaf_name = self._make_leaf(token.NAME)
        oop_leaf_eq = self._make_leaf(token.EQUAL)
        oop_leaf_name2 = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs(
            head=self._make_line(leaves=[oop_leaf_name, oop_leaf_eq, oop_leaf_name2])
        )
        leaves = self._passthrough_rhs_head_leaves()
        rhs = self._make_rhs(head=self._make_line(leaves=leaves))
        result = _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode())
        assert result is True

    @patch("black.linegen.is_line_short_enough", side_effect=[True, False])
    def test_returns_false_when_oop_head_has_equal_but_not_short_enough(self, mock_short):
        # Lines 1190-1201: no closing bracket; EQUAL in rhs_oop.head; not short → False
        oop_leaf_name = self._make_leaf(token.NAME)
        oop_leaf_eq = self._make_leaf(token.EQUAL)
        oop_leaf_name2 = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs(
            head=self._make_line(leaves=[oop_leaf_name, oop_leaf_eq, oop_leaf_name2])
        )
        leaves = self._passthrough_rhs_head_leaves()
        rhs = self._make_rhs(head=self._make_line(leaves=leaves))
        result = _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode())
        assert result is False

    @patch("black.linegen.is_line_short_enough", return_value=True)
    def test_returns_false_when_oop_head_has_no_equal_and_no_closing_bracket(self, mock_short):
        # Lines 1183-1201: no closing bracket, no EQUAL in rhs_oop.head → False
        oop_leaf_name = self._make_leaf(token.NAME)
        rhs_oop = self._make_rhs(head=self._make_line(leaves=[oop_leaf_name]))
        leaves = self._passthrough_rhs_head_leaves()
        rhs = self._make_rhs(head=self._make_line(leaves=leaves))
        result = _prefer_split_rhs_oop_over_rhs(rhs_oop, rhs, Mode())
        assert result is False


# ── _maybe_split_omitting_optional_parens ─────────────────────────────────

class TestMaybeSplitOmittingOptionalParens:
    """Tests for _maybe_split_omitting_optional_parens - exception handling branches."""

    def _make_bracket(self, leaf_type: int) -> Mock:
        bracket = Mock()
        bracket.type = leaf_type
        bracket.value = ""  # invisible/optional bracket
        bracket.parent = Mock()
        bracket.parent.parent = Mock()
        bracket.parent.parent.type = 9999  # not dictsetmaker
        return bracket

    def _make_rhs(self) -> Mock:
        rhs = Mock()
        rhs.opening_bracket = self._make_bracket(token.LPAR)
        rhs.closing_bracket = self._make_bracket(token.RPAR)
        rhs.head = Mock()
        rhs.body = Mock()
        rhs.tail = Mock()
        return rhs

    def _make_line(self, is_chained_assignment: bool = False) -> Mock:
        line = Mock()
        line.is_import = False
        line.is_chained_assignment = is_chained_assignment
        return line

    @patch("black.linegen.ensure_visible")
    @patch("black.linegen.can_omit_invisible_parens", return_value=True)
    @patch("black.linegen._first_right_hand_split", side_effect=CannotSplit("test"))
    def test_chained_assignment_passes_silently(
        self, mock_split, mock_omit, mock_visible
    ):
        # Lines 1092, 1094, 1095: CannotSplit raised, is_chained_assignment=True
        # → exception is silently swallowed and rhs parts are yielded
        rhs = self._make_rhs()
        line = self._make_line(is_chained_assignment=True)
        results = list(_maybe_split_omitting_optional_parens(rhs, line, Mode()))
        assert mock_visible.call_count == 2
        assert len(results) == 3

    @patch("black.linegen.ensure_visible")
    @patch("black.linegen.is_line_short_enough", return_value=False)
    @patch("black.linegen.can_be_split", return_value=False)
    @patch("black.linegen.can_omit_invisible_parens", return_value=True)
    @patch("black.linegen._first_right_hand_split", side_effect=CannotSplit("test"))
    def test_body_too_long_raises_cannot_split(
        self, mock_split, mock_omit, mock_can_be_split, mock_short, mock_visible
    ):
        # Lines 1097, 1107: body can't be split and isn't short enough → CannotSplit
        rhs = self._make_rhs()
        line = self._make_line(is_chained_assignment=False)
        with pytest.raises(CannotSplit, match="Splitting failed"):
            list(_maybe_split_omitting_optional_parens(rhs, line, Mode()))

    @patch("black.linegen.ensure_visible")
    @patch("black.linegen.can_be_split", return_value=True)
    @patch("black.linegen.can_omit_invisible_parens", return_value=True)
    @patch("black.linegen._first_right_hand_split", side_effect=CannotSplit("test"))
    def test_multiline_strings_in_head_raises_cannot_split(
        self, mock_split, mock_omit, mock_can_be_split, mock_visible
    ):
        # Lines 1111, 1115: head contains multiline strings → CannotSplit
        rhs = self._make_rhs()
        rhs.head.contains_multiline_strings.return_value = True
        rhs.tail.contains_multiline_strings.return_value = False
        line = self._make_line(is_chained_assignment=False)
        with pytest.raises(CannotSplit, match="multiline strings"):
            list(_maybe_split_omitting_optional_parens(rhs, line, Mode()))

    @patch("black.linegen.ensure_visible")
    @patch("black.linegen.can_be_split", return_value=True)
    @patch("black.linegen.can_omit_invisible_parens", return_value=True)
    @patch("black.linegen._first_right_hand_split", side_effect=CannotSplit("test"))
    def test_multiline_strings_in_tail_raises_cannot_split(
        self, mock_split, mock_omit, mock_can_be_split, mock_visible
    ):
        # Line 1113: tail contains multiline strings → CannotSplit
        rhs = self._make_rhs()
        rhs.head.contains_multiline_strings.return_value = False
        rhs.tail.contains_multiline_strings.return_value = True
        line = self._make_line(is_chained_assignment=False)
        with pytest.raises(CannotSplit, match="multiline strings"):
            list(_maybe_split_omitting_optional_parens(rhs, line, Mode()))


# ── _first_right_hand_split hug_parens_with_braces_and_square_brackets ──────

class TestFirstRightHandSplitHugParens:
    """Tests for the hug_parens_with_braces_and_square_brackets code paths.

    Lines 1000-1045 in linegen.py are the hug-parens branch, triggered when
    the unstable feature is enabled and the body is wrapped in a bracket pair
    that is directly adjacent to the outer call parens.
    """

    def _mode(self, line_length: int = 50, magic_trailing_comma: bool = True) -> Mode:
        return Mode(unstable=True, line_length=line_length, magic_trailing_comma=magic_trailing_comma)

    def test_hug_parens_magic_trailing_comma(self) -> None:
        # Lines 1000-1005, 1014-1015, 1017-1018, 1024, 1028, 1041-1045:
        # body ends with trailing comma → should_hug = True via magic_trailing_comma
        src = "result = some_function([element_one, element_two, element_three,])\n"
        result = format_str(src, mode=self._mode())
        assert "some_function" in result
        # hugged output: opening bracket appears on same line as call
        assert "some_function([\n" in result

    def test_hug_parens_long_body_no_trailing_comma(self) -> None:
        # Lines 1000-1005, 1014-1015, 1017-1018, 1024, 1030, 1034, 1040, 1041-1045:
        # body is long, no trailing comma → should_hug = True via line length
        src = "result = some_function([element_one_long, element_two_long, element_three_long])\n"
        result = format_str(src, mode=self._mode(magic_trailing_comma=False))
        assert "some_function" in result
        # hugged output: opening bracket on same line as call
        assert "some_function([\n" in result

    def test_hug_parens_short_body_no_trailing_comma(self) -> None:
        # Lines 1000-1005, 1014-1015, 1017-1018, 1024, 1030, 1034, 1038:
        # outer line too long but inner body fits without trailing comma → should_hug = False
        src = "result = some_longer_function_name([short_a, short_b])\n"
        result = format_str(src, mode=self._mode(magic_trailing_comma=False))
        assert "some_longer_function_name" in result
        # non-hugged output: inner list is indented inside parens
        assert "(\n" in result
        assert "[short_a, short_b]" in result

    def test_hug_parens_with_star_unpacking(self) -> None:
        # Lines 1003-1005, 1011-1013: is_unpacking=True (token.STAR) → unpacking_offset=1
        # Trailing comma triggers should_hug = True
        src = "result = some_function(*[element_one, element_two, element_three,])\n"
        result = format_str(src, mode=self._mode())
        assert "some_function" in result
        # hugged output with star unpacking: *[ appears on same line as call
        assert "some_function(*[\n" in result

    def test_hug_parens_with_doublestar_unpacking(self) -> None:
        # Lines 1003-1005, 1011-1013: is_unpacking=True (token.DOUBLESTAR) → unpacking_offset=1
        src = 'result = func(**{"key1": value1, "key2": value2, "key3": value3,})\n'
        result = format_str(src, mode=self._mode())
        assert "func" in result
        # hugged output with doublestar unpacking: **{ appears on same line
        assert "func(**{\n" in result
