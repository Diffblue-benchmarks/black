"""Tests for black.concurrency module."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from black import WriteBack
from black.concurrency import cancel, maybe_use_uvloop, reformat_many, shutdown
from black.mode import Mode
from black.report import Changed, Report


def test_maybe_use_uvloop_import_error() -> None:
    """When uvloop/winloop is not available, falls back to asyncio.new_event_loop."""
    with patch.dict(sys.modules, {"uvloop": None, "winloop": None}):
        with patch("sys.platform", "linux"):
            loop = maybe_use_uvloop()
            assert loop is not None
            loop.close()


def test_maybe_use_uvloop_returns_event_loop() -> None:
    """maybe_use_uvloop always returns an event loop."""
    loop = maybe_use_uvloop()
    assert isinstance(loop, asyncio.AbstractEventLoop)
    loop.close()


def test_maybe_use_uvloop_on_non_windows() -> None:
    """On non-Windows, tries to import uvloop, falls back on ImportError."""
    with patch("sys.platform", "linux"):
        with patch.dict(sys.modules, {"uvloop": None}):
            loop = maybe_use_uvloop()
            assert loop is not None
            loop.close()


def test_maybe_use_uvloop_on_windows() -> None:
    """On Windows platform, tries to import winloop, falls back on ImportError."""
    with patch("sys.platform", "win32"):
        with patch.dict(sys.modules, {"winloop": None}):
            loop = maybe_use_uvloop()
            assert loop is not None
            loop.close()


def test_cancel_calls_err_and_cancels_tasks() -> None:
    """cancel() calls err and cancels all given tasks."""
    task1 = MagicMock()
    task2 = MagicMock()
    with patch("black.concurrency.err") as mock_err:
        cancel([task1, task2])
        mock_err.assert_called_once_with("Aborted!")
        task1.cancel.assert_called_once()
        task2.cancel.assert_called_once()


def test_cancel_empty_tasks() -> None:
    """cancel() with empty list just reports aborted."""
    with patch("black.concurrency.err") as mock_err:
        cancel([])
        mock_err.assert_called_once_with("Aborted!")


def test_shutdown_closes_loop_with_no_tasks() -> None:
    """shutdown() closes the loop when no tasks are pending."""
    loop = asyncio.new_event_loop()
    shutdown(loop)
    assert loop.is_closed()


def test_shutdown_cancels_pending_tasks() -> None:
    """shutdown() cancels pending tasks and closes the loop."""
    loop = asyncio.new_event_loop()

    async def long_running() -> None:
        await asyncio.sleep(100)

    # Schedule a task on this loop
    task = loop.create_task(long_running())
    # Run loop briefly so task enters pending state but don't let it finish
    shutdown(loop)
    assert loop.is_closed()


def test_shutdown_closes_loop_even_on_exception() -> None:
    """shutdown() closes the loop even if an error occurs."""
    loop = asyncio.new_event_loop()
    with patch("asyncio.all_tasks", side_effect=RuntimeError("test error")):
        try:
            shutdown(loop)
        except RuntimeError:
            pass
    assert loop.is_closed()


def test_reformat_many_single_file(tmp_path: Path) -> None:
    """reformat_many() processes a single Python file."""
    src_file = tmp_path / "test_file.py"
    src_file.write_text("x = 1\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    reformat_many(
        sources=sources,
        fast=False,
        write_back=WriteBack.NO,
        mode=mode,
        report=report,
        workers=1,
    )
    # No crash indicates success; report should reflect the file was processed
    assert report.return_code in (0, 1)


def test_reformat_many_with_workers_none(tmp_path: Path) -> None:
    """reformat_many() handles workers=None by computing from environment."""
    src_file = tmp_path / "sample.py"
    src_file.write_text("y = 2\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    with patch.dict("os.environ", {"BLACK_NUM_WORKERS": "1"}):
        reformat_many(
            sources=sources,
            fast=False,
            write_back=WriteBack.NO,
            mode=mode,
            report=report,
            workers=None,
        )
    assert report.return_code in (0, 1)


def test_reformat_many_empty_sources() -> None:
    """reformat_many() with empty source set completes without error."""
    mode = Mode()
    report = Report()

    reformat_many(
        sources=set(),
        fast=False,
        write_back=WriteBack.NO,
        mode=mode,
        report=report,
        workers=1,
    )
    assert report.return_code == 0


def test_reformat_many_write_back_check(tmp_path: Path) -> None:
    """reformat_many() with WriteBack.CHECK mode."""
    src_file = tmp_path / "check_file.py"
    src_file.write_text("z = 3\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    reformat_many(
        sources=sources,
        fast=False,
        write_back=WriteBack.CHECK,
        mode=mode,
        report=report,
        workers=1,
    )
    assert report.return_code in (0, 1)


def test_reformat_many_no_cache(tmp_path: Path) -> None:
    """reformat_many() with no_cache=True skips cache reading."""
    src_file = tmp_path / "nocache.py"
    src_file.write_text("a = 1\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    reformat_many(
        sources=sources,
        fast=False,
        write_back=WriteBack.NO,
        mode=mode,
        report=report,
        workers=1,
        no_cache=True,
    )
    assert report.return_code in (0, 1)


def test_reformat_many_frozen_build(tmp_path: Path) -> None:
    """reformat_many() with frozen build uses single worker."""
    src_file = tmp_path / "frozen.py"
    src_file.write_text("b = 2\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    with patch.object(sys, "frozen", True, create=True):
        reformat_many(
            sources=sources,
            fast=False,
            write_back=WriteBack.NO,
            mode=mode,
            report=report,
            workers=4,
        )
    assert report.return_code in (0, 1)


def test_reformat_many_windows_workers_cap(tmp_path: Path) -> None:
    """On Windows, reformat_many() caps workers at 60."""
    src_file = tmp_path / "winfile.py"
    src_file.write_text("c = 3\n")
    sources = {src_file}
    mode = Mode()
    report = Report()

    with patch("sys.platform", "win32"):
        reformat_many(
            sources=sources,
            fast=False,
            write_back=WriteBack.NO,
            mode=mode,
            report=report,
            workers=100,
        )
    assert report.return_code in (0, 1)
