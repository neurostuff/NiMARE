"""Tests for the NiMARE command-line interface."""

import json
from pathlib import Path

import pytest

from nimare.cli import _main
from nimare.io import convert_neurosynth_to_json
from nimare.tests.utils import get_test_data_path


@pytest.mark.parametrize("with_annotations", [False, True])
def test_neurosynth2nimare_matches_converter(tmp_path, with_annotations):
    """Convert Neurosynth files through the CLI, with optional annotations."""
    data = Path(get_test_data_path())
    coordinates = data / "data-neurosynth_version-7_coordinates.tsv.gz"
    metadata = data / "data-neurosynth_version-7_metadata.tsv.gz"
    features = (
        data / "data-neurosynth_version-7_vocab-terms_source-abstract_type-tfidf_features.npz"
    )
    vocabulary = data / "data-neurosynth_version-7_vocab-terms_vocabulary.txt"
    output = tmp_path / "cli.json"
    expected = tmp_path / "converter.json"

    args = ["neurosynth2nimare", str(coordinates), str(metadata), str(output)]
    annotations = None
    if with_annotations:
        args.extend(["--annotations", str(features), str(vocabulary)])
        annotations = {"features": str(features), "vocabulary": str(vocabulary)}

    _main(args)
    convert_neurosynth_to_json(
        str(coordinates), str(metadata), str(expected), annotations_files=annotations
    )

    actual = json.loads(output.read_text())
    assert len(actual) == 20
    assert actual == json.loads(expected.read_text())


def test_neurosynth2nimare_requires_both_annotation_files(tmp_path):
    """Reject an incomplete annotation pair before attempting conversion."""
    data = Path(get_test_data_path())
    coordinates = data / "data-neurosynth_version-7_coordinates.tsv.gz"
    metadata = data / "data-neurosynth_version-7_metadata.tsv.gz"
    features = (
        data / "data-neurosynth_version-7_vocab-terms_source-abstract_type-tfidf_features.npz"
    )
    output = tmp_path / "output.json"

    with pytest.raises(SystemExit) as exc:
        _main(
            [
                "neurosynth2nimare",
                str(coordinates),
                str(metadata),
                str(output),
                "--annotations",
                str(features),
            ]
        )

    assert exc.value.code == 2
    assert not output.exists()
