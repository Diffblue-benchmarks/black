"""Unit tests for black.cache module."""

import os
import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from black.cache import Cache, FileData, get_cache_dir, get_cache_file
from black.mode import Mode


@pytest.fixture
def mode() -> Mode:
    return Mode()


@pytest.fixture
def tmp_cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "black_cache"


def test_get_cache_dir_default() -> None:
    """Test get_cache_dir uses user_cache_dir by default."""
    result = get_cache_dir()
    assert isinstance(result, Path)
    # Should include the version in the path
    from _black_version import version as __version__

    assert result.name == __version__


def test_get_cache_dir_env_variable(tmp_path: Path) -> None:
    """Test get_cache_dir respects BLACK_CACHE_DIR env var."""
    custom_dir = str(tmp_path / "custom_cache")
    with patch.dict(os.environ, {"BLACK_CACHE_DIR": custom_dir}):
        result = get_cache_dir()
    assert str(result).startswith(custom_dir)


def test_get_cache_dir_env_variable_includes_version(tmp_path: Path) -> None:
    """Test get_cache_dir appends version to env var path."""
    from _black_version import version as __version__

    custom_dir = str(tmp_path / "custom_cache")
    with patch.dict(os.environ, {"BLACK_CACHE_DIR": custom_dir}):
        result = get_cache_dir()
    assert result == Path(custom_dir) / __version__


def test_get_cache_file(mode: Mode) -> None:
    """Test get_cache_file returns a path with cache key."""
    result = get_cache_file(mode)
    assert isinstance(result, Path)
    assert result.suffix == ".pickle"
    assert "cache." in result.name


def test_get_cache_file_contains_cache_key(mode: Mode) -> None:
    """Test get_cache_file path contains mode's cache key."""
    cache_key = mode.get_cache_key()
    result = get_cache_file(mode)
    assert cache_key in result.name


def test_cache_read_no_file(mode: Mode) -> None:
    """Test Cache.read returns empty cache when file doesn't exist."""
    with patch("black.cache.get_cache_file") as mock_get_cache_file:
        mock_path = MagicMock(spec=Path)
        mock_path.exists.return_value = False
        mock_get_cache_file.return_value = mock_path

        cache = Cache.read(mode)
        assert cache.file_data == {}
        assert cache.mode == mode


def test_cache_read_oserror(mode: Mode) -> None:
    """Test Cache.read handles OSError gracefully (e.g., file path too long)."""
    with patch("black.cache.get_cache_file") as mock_get_cache_file:
        mock_path = MagicMock(spec=Path)
        mock_path.exists.side_effect = OSError("file too long")
        mock_get_cache_file.return_value = mock_path

        cache = Cache.read(mode)
        assert cache.file_data == {}
        assert cache.mode == mode


def test_cache_read_valid_cache(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.read reads a valid cache file."""
    cache_file = tmp_path / "cache.test.pickle"
    file_data = {"/some/file.py": (1234567890.0, 1024, "abc123hash")}
    with cache_file.open("wb") as f:
        pickle.dump(file_data, f, protocol=4)

    with patch("black.cache.get_cache_file", return_value=cache_file):
        cache = Cache.read(mode)

    assert "/some/file.py" in cache.file_data
    fd = cache.file_data["/some/file.py"]
    assert fd.st_mtime == 1234567890.0
    assert fd.st_size == 1024
    assert fd.hash == "abc123hash"


def test_cache_read_corrupted_pickle(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.read handles corrupted pickle file."""
    cache_file = tmp_path / "cache.test.pickle"
    cache_file.write_bytes(b"corrupted data that is not valid pickle")

    with patch("black.cache.get_cache_file", return_value=cache_file):
        cache = Cache.read(mode)

    assert cache.file_data == {}


def test_cache_hash_digest(tmp_path: Path) -> None:
    """Test Cache.hash_digest returns sha256 hexdigest of file contents."""
    import hashlib

    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"print('hello')")

    result = Cache.hash_digest(test_file)

    expected = hashlib.sha256(b"print('hello')").hexdigest()
    assert result == expected


def test_cache_hash_digest_different_content(tmp_path: Path) -> None:
    """Test Cache.hash_digest returns different digests for different files."""
    file1 = tmp_path / "file1.py"
    file2 = tmp_path / "file2.py"
    file1.write_bytes(b"content1")
    file2.write_bytes(b"content2")

    assert Cache.hash_digest(file1) != Cache.hash_digest(file2)


def test_cache_get_file_data(tmp_path: Path) -> None:
    """Test Cache.get_file_data returns FileData with correct attributes."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello world")

    result = Cache.get_file_data(test_file)

    stat = test_file.stat()
    assert result.st_mtime == stat.st_mtime
    assert result.st_size == stat.st_size
    assert result.hash == Cache.hash_digest(test_file)


def test_cache_is_changed_not_in_cache(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.is_changed returns True when file is not cached."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    cache = Cache(mode=mode, cache_file=tmp_path / "cache.pickle")
    assert cache.is_changed(test_file) is True


def test_cache_is_changed_size_differs(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.is_changed returns True when file size has changed."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    stat = test_file.stat()
    # Store an old size that differs
    old_data = FileData(st_mtime=stat.st_mtime, st_size=999, hash="oldhash")
    cache = Cache(
        mode=mode,
        cache_file=tmp_path / "cache.pickle",
        file_data={str(test_file.resolve()): old_data},
    )

    assert cache.is_changed(test_file) is True


def test_cache_is_changed_mtime_differs_hash_differs(
    tmp_path: Path, mode: Mode
) -> None:
    """Test Cache.is_changed returns True when mtime and hash differ."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    stat = test_file.stat()
    # Same size but different mtime and hash
    old_data = FileData(
        st_mtime=stat.st_mtime - 100, st_size=stat.st_size, hash="oldhash"
    )
    cache = Cache(
        mode=mode,
        cache_file=tmp_path / "cache.pickle",
        file_data={str(test_file.resolve()): old_data},
    )

    assert cache.is_changed(test_file) is True


def test_cache_is_changed_mtime_differs_hash_same(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.is_changed returns False when mtime differs but hash is the same."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    stat = test_file.stat()
    current_hash = Cache.hash_digest(test_file)
    # Same size but different mtime, same hash (e.g., touch without content change)
    old_data = FileData(
        st_mtime=stat.st_mtime - 100, st_size=stat.st_size, hash=current_hash
    )
    cache = Cache(
        mode=mode,
        cache_file=tmp_path / "cache.pickle",
        file_data={str(test_file.resolve()): old_data},
    )

    assert cache.is_changed(test_file) is False


def test_cache_is_changed_unchanged_file(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.is_changed returns False when file is unchanged."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    file_data = Cache.get_file_data(test_file)
    cache = Cache(
        mode=mode,
        cache_file=tmp_path / "cache.pickle",
        file_data={str(test_file.resolve()): file_data},
    )

    assert cache.is_changed(test_file) is False


def test_cache_filtered_cached_all_changed(tmp_path: Path, mode: Mode) -> None:
    """Test filtered_cached returns all sources in changed set when none cached."""
    file1 = tmp_path / "file1.py"
    file2 = tmp_path / "file2.py"
    file1.write_bytes(b"content1")
    file2.write_bytes(b"content2")

    cache = Cache(mode=mode, cache_file=tmp_path / "cache.pickle")
    changed, done = cache.filtered_cached([file1, file2])

    assert file1 in changed
    assert file2 in changed
    assert len(done) == 0


def test_cache_filtered_cached_all_done(tmp_path: Path, mode: Mode) -> None:
    """Test filtered_cached returns all sources in done set when all cached."""
    file1 = tmp_path / "file1.py"
    file1.write_bytes(b"content1")

    file_data = {str(file1.resolve()): Cache.get_file_data(file1)}
    cache = Cache(mode=mode, cache_file=tmp_path / "cache.pickle", file_data=file_data)
    changed, done = cache.filtered_cached([file1])

    assert len(changed) == 0
    assert file1 in done


def test_cache_filtered_cached_mixed(tmp_path: Path, mode: Mode) -> None:
    """Test filtered_cached correctly splits changed and unchanged files."""
    file1 = tmp_path / "file1.py"
    file2 = tmp_path / "file2.py"
    file1.write_bytes(b"content1")
    file2.write_bytes(b"content2")

    # Cache only file1
    file_data = {str(file1.resolve()): Cache.get_file_data(file1)}
    cache = Cache(mode=mode, cache_file=tmp_path / "cache.pickle", file_data=file_data)
    changed, done = cache.filtered_cached([file1, file2])

    assert file2 in changed
    assert file1 in done


def test_cache_write_creates_cache_file(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.write creates a cache file with correct data."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello world")

    cache_dir = tmp_path / "cache_dir"
    cache_file = cache_dir / "cache.test.pickle"

    with patch("black.cache.CACHE_DIR", cache_dir):
        cache = Cache(mode=mode, cache_file=cache_file)
        cache.write([test_file])

    assert cache_file.exists()

    with cache_file.open("rb") as f:
        data = pickle.load(f)

    resolved = str(test_file.resolve())
    assert resolved in data


def test_cache_write_updates_file_data(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.write updates file_data in the cache object."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    cache_dir = tmp_path / "cache_dir"
    cache_file = cache_dir / "cache.test.pickle"

    with patch("black.cache.CACHE_DIR", cache_dir):
        cache = Cache(mode=mode, cache_file=cache_file)
        assert str(test_file.resolve()) not in cache.file_data
        cache.write([test_file])

    assert str(test_file.resolve()) in cache.file_data


def test_cache_write_oserror_is_silent(tmp_path: Path, mode: Mode) -> None:
    """Test Cache.write silently ignores OSError."""
    test_file = tmp_path / "test.py"
    test_file.write_bytes(b"hello")

    cache_file = tmp_path / "cache.pickle"
    cache = Cache(mode=mode, cache_file=cache_file)

    with patch("black.cache.CACHE_DIR") as mock_cache_dir:
        mock_cache_dir.mkdir.side_effect = OSError("permission denied")
        # Should not raise
        cache.write([test_file])
