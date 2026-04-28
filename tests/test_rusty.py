"""Unit tests for black.rusty module."""

import pytest
from black.rusty import Ok, Err


def test_ok_init_stores_value() -> None:
    result = Ok(42)
    assert result._value == 42


def test_ok_ok_returns_value() -> None:
    result = Ok("hello")
    assert result.ok() == "hello"


def test_err_init_stores_exception() -> None:
    exc = ValueError("something went wrong")
    result = Err(exc)
    assert result._e is exc


def test_err_err_returns_exception() -> None:
    exc = RuntimeError("oops")
    result = Err(exc)
    assert result.err() is exc
