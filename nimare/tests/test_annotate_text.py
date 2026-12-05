"""Tests for extracting annotation hints from article text."""

import pytest

from nimare.annotate import guess_space


def _prose(term, left=30, right=30):
    return "a" * (left - 1) + " " + term + " " + "b" * (right - 1)


@pytest.mark.parametrize(
    "terms, expected",
    [
        (("MnI",), "MNI"),
        (("Talairach",), "TAL"),
        (("FLIRT",), "UNKNOWN"),
        (("MNI", "Talairach"), "UNKNOWN"),
        (("MNI", "AFNI"), "TAL"),
        (("Talairach", "SPM12"), "MNI"),
        (("FSL", "BrainVoyager"), "UNKNOWN"),
        ((), "UNKNOWN"),
    ],
)
def test_guess_space(terms, expected):
    """Test ACE classification and software precedence."""
    assert guess_space("\n".join(_prose(term) for term in terms)) == expected


@pytest.mark.parametrize(
    "left, right, expected",
    [(29, 30, "UNKNOWN"), (30, 29, "UNKNOWN"), (30, 30, "MNI")],
)
def test_guess_space_requires_context(left, right, expected):
    """The diagnostic term needs at least 30 characters of surrounding prose."""
    assert guess_space(_prose("MNI", left, right)) == expected
