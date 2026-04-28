"""Tests for black.mode module."""
import pytest

from black.mode import Feature, Mode, Preview, TargetVersion, supports_feature


class TestTargetVersionPretty:
    def test_pretty_py33(self) -> None:
        assert TargetVersion.PY33.pretty() == "Python 3.3"

    def test_pretty_py310(self) -> None:
        assert TargetVersion.PY310.pretty() == "Python 3.10"

    def test_pretty_py312(self) -> None:
        assert TargetVersion.PY312.pretty() == "Python 3.12"


class TestSupportsFeature:
    def test_raises_for_empty_target_versions(self) -> None:
        with pytest.raises(ValueError, match="At least one target Python version"):
            supports_feature(set(), Feature.F_STRINGS)

    def test_feature_supported_in_all_versions(self) -> None:
        result = supports_feature(
            {TargetVersion.PY310, TargetVersion.PY311}, Feature.F_STRINGS
        )
        assert result is True

    def test_feature_not_supported_in_some_versions(self) -> None:
        result = supports_feature(
            {TargetVersion.PY33, TargetVersion.PY310}, Feature.F_STRINGS
        )
        assert result is False

    def test_feature_supported_single_version(self) -> None:
        result = supports_feature({TargetVersion.PY38}, Feature.ASSIGNMENT_EXPRESSIONS)
        assert result is True


class TestModeContains:
    def test_unstable_mode_contains_all_features(self) -> None:
        mode = Mode(unstable=True)
        assert Preview.string_processing in mode
        assert Preview.hug_parens_with_braces_and_square_brackets in mode

    def test_enabled_features_takes_precedence(self) -> None:
        mode = Mode(enabled_features={Preview.string_processing})
        assert Preview.string_processing in mode

    def test_preview_mode_excludes_unstable_features(self) -> None:
        mode = Mode(preview=True)
        # string_processing is in UNSTABLE_FEATURES, should not be in preview mode
        assert Preview.string_processing not in mode

    def test_preview_mode_includes_stable_preview_features(self) -> None:
        mode = Mode(preview=True)
        assert Preview.wrap_long_dict_values_in_parens in mode

    def test_no_preview_no_unstable_not_in_mode(self) -> None:
        mode = Mode()
        assert Preview.string_processing not in mode
        assert Preview.wrap_long_dict_values_in_parens not in mode


class TestModeGetCacheKey:
    def test_cache_key_no_target_versions(self) -> None:
        mode = Mode()
        key = mode.get_cache_key()
        assert key.startswith("-.")

    def test_cache_key_with_single_target_version(self) -> None:
        mode = Mode(target_versions={TargetVersion.PY310})
        key = mode.get_cache_key()
        assert key.startswith("10.")

    def test_cache_key_with_multiple_target_versions(self) -> None:
        mode = Mode(target_versions={TargetVersion.PY310, TargetVersion.PY311})
        key = mode.get_cache_key()
        assert "10,11" in key

    def test_cache_key_version_str_not_hashed_when_short(self) -> None:
        # With a few versions, version_str stays under _MAX_CACHE_KEY_PART_LENGTH (32)
        mode = Mode(target_versions={TargetVersion.PY310, TargetVersion.PY311})
        key = mode.get_cache_key()
        parts = key.split(".")
        # "10,11" is 5 chars, not hashed
        assert parts[0] == "10,11"

    def test_cache_key_with_enabled_features(self) -> None:
        mode = Mode(enabled_features={Preview.string_processing})
        key = mode.get_cache_key()
        assert key is not None

    def test_cache_key_with_python_cell_magics(self) -> None:
        mode = Mode(python_cell_magics={"timeit"})
        key = mode.get_cache_key()
        assert key is not None

    def test_cache_key_structure(self) -> None:
        mode = Mode()
        key = mode.get_cache_key()
        parts = key.split(".")
        # Should have 10 parts
        assert len(parts) == 10


class TestModeHash:
    def test_mode_is_hashable(self) -> None:
        mode = Mode()
        h = hash(mode)
        assert isinstance(h, int)

    def test_equal_modes_have_same_hash(self) -> None:
        mode1 = Mode(target_versions={TargetVersion.PY310})
        mode2 = Mode(target_versions={TargetVersion.PY310})
        assert hash(mode1) == hash(mode2)

    def test_different_modes_have_different_hashes(self) -> None:
        mode1 = Mode(target_versions={TargetVersion.PY310})
        mode2 = Mode(target_versions={TargetVersion.PY311})
        assert hash(mode1) != hash(mode2)

    def test_mode_usable_as_dict_key(self) -> None:
        mode = Mode()
        d = {mode: "value"}
        assert d[mode] == "value"
