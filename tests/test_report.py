"""Tests for black.report module."""
from pathlib import Path
from unittest.mock import patch

import pytest

from black.report import Changed, Report


@pytest.fixture
def report() -> Report:
    return Report()


@pytest.fixture
def check_report() -> Report:
    return Report(check=True)


@pytest.fixture
def diff_report() -> Report:
    return Report(diff=True)


@pytest.fixture
def verbose_report() -> Report:
    return Report(verbose=True)


@pytest.fixture
def quiet_report() -> Report:
    return Report(quiet=True)


class TestReportDone:
    def test_done_changed_yes_increments_change_count(self, report: Report) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            report.done(src, Changed.YES)
        assert report.change_count == 1
        assert report.same_count == 0

    def test_done_changed_yes_outputs_reformatted(self, report: Report) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            report.done(src, Changed.YES)
        mock_out.assert_called_once_with("reformatted foo.py")

    def test_done_changed_yes_check_mode_outputs_would_reformat(
        self, check_report: Report
    ) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            check_report.done(src, Changed.YES)
        mock_out.assert_called_once_with("would reformat foo.py")
        assert check_report.change_count == 1

    def test_done_changed_yes_diff_mode_outputs_would_reformat(
        self, diff_report: Report
    ) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            diff_report.done(src, Changed.YES)
        mock_out.assert_called_once_with("would reformat foo.py")

    def test_done_changed_yes_quiet_suppresses_output(
        self, quiet_report: Report
    ) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            quiet_report.done(src, Changed.YES)
        mock_out.assert_not_called()
        assert quiet_report.change_count == 1

    def test_done_changed_no_increments_same_count(self, report: Report) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            report.done(src, Changed.NO)
        assert report.same_count == 1
        assert report.change_count == 0
        mock_out.assert_not_called()

    def test_done_changed_no_verbose_outputs_well_formatted(
        self, verbose_report: Report
    ) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            verbose_report.done(src, Changed.NO)
        mock_out.assert_called_once_with("foo.py already well formatted, good job.", bold=False)
        assert verbose_report.same_count == 1

    def test_done_changed_cached_verbose_outputs_not_modified(
        self, verbose_report: Report
    ) -> None:
        src = Path("foo.py")
        with patch("black.report.out") as mock_out:
            verbose_report.done(src, Changed.CACHED)
        mock_out.assert_called_once_with("foo.py wasn't modified on disk since last run.", bold=False)
        assert verbose_report.same_count == 1

    def test_done_changed_cached_increments_same_count(self, report: Report) -> None:
        src = Path("foo.py")
        with patch("black.report.out"):
            report.done(src, Changed.CACHED)
        assert report.same_count == 1


class TestReportFailed:
    def test_failed_increments_failure_count(self, report: Report) -> None:
        src = Path("bad.py")
        with patch("black.report.err") as mock_err:
            report.failed(src, "syntax error")
        assert report.failure_count == 1

    def test_failed_outputs_error_message(self, report: Report) -> None:
        src = Path("bad.py")
        with patch("black.report.err") as mock_err:
            report.failed(src, "syntax error")
        mock_err.assert_called_once_with("error: cannot format bad.py: syntax error")


class TestReportPathIgnored:
    def test_path_ignored_verbose_outputs_message(
        self, verbose_report: Report
    ) -> None:
        path = Path("ignored.py")
        with patch("black.report.out") as mock_out:
            verbose_report.path_ignored(path, "excluded by config")
        mock_out.assert_called_once_with("ignored.py ignored: excluded by config", bold=False)

    def test_path_ignored_non_verbose_no_output(self, report: Report) -> None:
        path = Path("ignored.py")
        with patch("black.report.out") as mock_out:
            report.path_ignored(path, "excluded by config")
        mock_out.assert_not_called()


class TestReportReturnCode:
    def test_return_code_no_failures_no_changes(self, report: Report) -> None:
        assert report.return_code == 0

    def test_return_code_with_failures_returns_123(self, report: Report) -> None:
        report.failure_count = 1
        assert report.return_code == 123

    def test_return_code_changes_with_check_returns_1(
        self, check_report: Report
    ) -> None:
        check_report.change_count = 1
        assert check_report.return_code == 1

    def test_return_code_changes_without_check_returns_0(self, report: Report) -> None:
        report.change_count = 1
        assert report.return_code == 0

    def test_return_code_failures_take_priority_over_check(
        self, check_report: Report
    ) -> None:
        check_report.failure_count = 1
        check_report.change_count = 1
        assert check_report.return_code == 123


class TestReportStr:
    def test_str_empty_report(self, report: Report) -> None:
        result = str(report)
        assert result == "."

    def test_str_one_changed_file(self, report: Report) -> None:
        report.change_count = 1
        result = str(report)
        assert "1 file" in result
        assert "reformatted" in result

    def test_str_multiple_changed_files(self, report: Report) -> None:
        report.change_count = 3
        result = str(report)
        assert "3 files" in result
        assert "reformatted" in result

    def test_str_one_same_file(self, report: Report) -> None:
        report.same_count = 1
        result = str(report)
        assert "1 file" in result
        assert "left unchanged" in result

    def test_str_multiple_same_files(self, report: Report) -> None:
        report.same_count = 2
        result = str(report)
        assert "2 files" in result
        assert "left unchanged" in result

    def test_str_one_failure(self, report: Report) -> None:
        report.failure_count = 1
        result = str(report)
        assert "1 file" in result
        assert "failed to reformat" in result

    def test_str_multiple_failures(self, report: Report) -> None:
        report.failure_count = 2
        result = str(report)
        assert "2 files" in result
        assert "failed to reformat" in result

    def test_str_check_mode_uses_would_be_reformatted(
        self, check_report: Report
    ) -> None:
        check_report.change_count = 1
        result = str(check_report)
        assert "would be reformatted" in result

    def test_str_check_mode_uses_would_be_left_unchanged(
        self, check_report: Report
    ) -> None:
        check_report.same_count = 1
        result = str(check_report)
        assert "would be left unchanged" in result

    def test_str_check_mode_uses_would_fail(self, check_report: Report) -> None:
        check_report.failure_count = 1
        result = str(check_report)
        assert "would fail to reformat" in result

    def test_str_diff_mode_uses_would_be_reformatted(
        self, diff_report: Report
    ) -> None:
        diff_report.change_count = 1
        result = str(diff_report)
        assert "would be reformatted" in result

    def test_str_combined_counts(self, report: Report) -> None:
        report.change_count = 1
        report.same_count = 2
        report.failure_count = 1
        result = str(report)
        assert "reformatted" in result
        assert "left unchanged" in result
        assert "failed to reformat" in result
        assert result.endswith(".")
