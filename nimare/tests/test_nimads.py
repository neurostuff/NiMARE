"""Test NiMADS functionality."""

import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nimare import nimads
from nimare.dataset import Dataset
from nimare.io import convert_sleuth_to_studyset
from nimare.tests.utils import get_test_data_path
from nimare.utils import load_json


def test_load_nimads(example_nimads_studyset, example_nimads_annotation):
    """Test loading a NiMADS studyset and selecting by an annotation label."""
    studyset = nimads.Studyset(example_nimads_studyset).with_annotation_payload(
        example_nimads_annotation
    )

    # Annotations are columns over the analyses, so selecting on one is a label
    # query rather than a walk over note objects.
    included = studyset.get_studies_by_label("include", label_threshold=0.5)[:5]
    filtered_studyset = studyset.slice(included).combine_analyses()

    assert isinstance(filtered_studyset, nimads.Studyset)
    dataset = filtered_studyset.to_dataset()
    assert isinstance(dataset, Dataset)


def test_slice_preserves_metadata_and_annotations(
    example_nimads_studyset, example_nimads_annotation
):
    """Slicing keeps metadata and annotations aligned to the analyses it kept."""
    studyset = nimads.Studyset(example_nimads_studyset).with_annotation_payload(
        example_nimads_annotation
    )
    selected = studyset.get_studies_by_label("include", label_threshold=0.5)[:2]

    sliced = studyset.slice(selected)

    assert set(sliced.ids) == set(selected)
    assert len(sliced.metadata) == len(selected)
    assert len(sliced.annotations_df) == len(selected)
    # the same values, for the analyses that survived
    full = studyset.annotations_df.set_index("id")["include"]
    kept = sliced.annotations_df.set_index("id")["include"]
    for analysis_id in selected:
        assert kept[analysis_id] == full[analysis_id]


def test_studyset_from_dataset_preserves_inferred_image_basepath(tmp_path):
    """Studyset.from_dataset should resolve images when Dataset only has inferred basepath."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_file = image_dir / "contrast_z.nii.gz"
    image_file.write_text("placeholder")

    source = {
        "study1": {
            "contrasts": {
                "contrast1": {
                    "images": {"z": str(image_file)},
                    "metadata": {"sample_sizes": [20]},
                }
            }
        }
    }

    dataset = Dataset(source)
    assert dataset.basepath is None
    assert dataset.images.loc[0, "z"] == str(image_file)
    assert dataset.images.loc[0, "z__relative"] == str(Path("contrast_z.nii.gz"))

    studyset = nimads.Studyset.from_dataset(dataset)

    assert studyset.basepath == str(image_dir)
    assert studyset.images.loc[0, "z"] == str(image_file)
    assert studyset.images.loc[0, "z__relative"] == str(Path("contrast_z.nii.gz"))


def test_studyset_from_dataset_preserves_point_values_and_coordinate_metadata():
    """Point values and per-coordinate metadata survive the Dataset bridge."""
    source = {
        "study-1": {
            "contrasts": {
                "1": {
                    "coords": {
                        "space": "MNI",
                        "x": [1, 2],
                        "y": [3, 4],
                        "z": [5, 6],
                        "z_stat": [7.0, 8.0],
                        "cluster_size": [11, 12],
                    },
                    "metadata": {"sample_sizes": [20]},
                }
            }
        }
    }

    dataset = Dataset(source)
    studyset = nimads.Studyset.from_dataset(dataset)
    analysis = studyset.studies[0].analyses[0]

    assert analysis.points[0].values == {"z_stat": 7.0, "cluster_size": 11}
    assert list(studyset.coordinates["z_stat"]) == [7.0, 8.0]
    assert [int(value) for value in studyset.coordinates["cluster_size"]] == [11, 12]


def test_studyset_init(example_nimads_studyset):
    """Test Studyset initialization."""
    # Test initialization with dict
    studyset1 = nimads.Studyset(example_nimads_studyset)
    assert studyset1.id == example_nimads_studyset["id"]
    assert studyset1.name == example_nimads_studyset["name"]
    assert len(studyset1.studies) == len(example_nimads_studyset["studies"])

    # Test initialization with JSON file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        json.dump(example_nimads_studyset, tmp)
        tmp_path = tmp.name

    try:
        studyset2 = nimads.Studyset(tmp_path)
        assert studyset2.id == example_nimads_studyset["id"]
        assert studyset2.name == example_nimads_studyset["name"]
        assert len(studyset2.studies) == len(example_nimads_studyset["studies"])
    finally:
        os.unlink(tmp_path)


def test_saved_nidm_pain_studyset_loads_directly():
    """Test loading the saved pain Studyset resource directly."""
    studyset_file = os.path.join(get_test_data_path(), "nidm_pain_studyset.json")

    studyset = nimads.Studyset(studyset_file, target="mni152_2mm")
    # update_path returns a studyset rather than mutating one
    studyset = studyset.update_path(get_test_data_path())

    assert len(studyset.studies) > 0
    assert studyset.space == "mni152_2mm"
    assert studyset.basepath == os.path.abspath(get_test_data_path())
    assert "beta" in studyset.images.columns
    assert studyset.images["beta"].notnull().any()
    assert "beta__relative" in studyset.images.columns


def test_saved_neurosynth_laird_studyset_loads_directly():
    """Test loading the saved Neurosynth Laird Studyset resource directly."""
    studyset_file = os.path.join(get_test_data_path(), "neurosynth_laird_studyset.json")

    studyset = nimads.Studyset(studyset_file, target="mni152_2mm")

    assert len(studyset.studies) > 0
    assert studyset.space == "mni152_2mm"
    assert not studyset.texts.empty
    assert "abstract" in studyset.texts.columns
    assert not studyset.annotations_df.empty


def test_studyset_string_methods(example_nimads_studyset):
    """Studyset should have readable repr and str."""
    studyset = nimads.Studyset(example_nimads_studyset)

    assert repr(studyset) == f"<Studyset: {studyset.id}>"
    assert "Studyset:" in str(studyset)
    assert "studies:" in str(studyset)


def test_studyset_save_load(example_nimads_studyset):
    """Studyset should pickle and unpickle."""
    studyset = nimads.Studyset(example_nimads_studyset)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as fh:
        tmp_path = fh.name

    try:
        studyset.save(tmp_path)
        assert os.path.exists(tmp_path)

        # `load` returns a studyset rather than mutating one: a studyset is a
        # value, so there is nothing to load *into*.
        loaded = nimads.Studyset.load(tmp_path)

        assert loaded.id == studyset.id
        assert loaded.name == studyset.name
        assert len(loaded.studies) == len(studyset.studies)
        assert list(loaded.ids) == list(studyset.ids)
    finally:
        os.unlink(tmp_path)


def test_studyset_pickle_roundtrip(example_nimads_studyset):
    """Pickling should preserve the data and the store's immutability."""
    studyset = nimads.Studyset(example_nimads_studyset)
    _ = studyset.coordinates  # populate the derived caches

    restored = pickle.loads(pickle.dumps(studyset))

    assert list(restored.ids) == list(studyset.ids)
    assert restored.coordinates.shape == studyset.coordinates.shape
    # numpy does not carry the writeable flag through pickle, so the store
    # re-freezes itself on the way in.
    assert not restored.store.xyz.flags.writeable


def test_studyset_to_dict(example_nimads_studyset):
    """Test conversion to dictionary."""
    studyset = nimads.Studyset(example_nimads_studyset)
    result = studyset.to_dict()

    assert isinstance(result, dict)
    assert "id" in result
    assert "name" in result
    assert "studies" in result
    assert len(result["studies"]) == len(studyset.studies)


def test_studyset_to_nimads(example_nimads_studyset):
    """Test saving to NIMADS format."""
    studyset = nimads.Studyset(example_nimads_studyset)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        studyset.to_nimads(tmp_path)
        assert os.path.exists(tmp_path)

        # Verify the saved file can be loaded
        saved_data = load_json(tmp_path)

        assert saved_data["id"] == studyset.id
        assert saved_data["name"] == studyset.name
        assert len(saved_data["studies"]) == len(studyset.studies)
    finally:
        os.unlink(tmp_path)


def test_studyset_copy(example_nimads_studyset):
    """Test copying of Studyset."""
    studyset = nimads.Studyset(example_nimads_studyset)
    copied = studyset.copy()

    assert copied is not studyset
    assert copied.id == studyset.id
    assert copied.name == studyset.name
    assert len(copied.studies) == len(studyset.studies)


def test_studyset_merge(example_nimads_studyset):
    """Test merging of Studysets."""
    studyset1 = nimads.Studyset(example_nimads_studyset)

    # Create a modified copy for merging
    modified_data = example_nimads_studyset.copy()
    modified_data["id"] = "other_id"
    modified_data["name"] = "Other name"
    studyset2 = nimads.Studyset(modified_data)

    merged = studyset1.merge(studyset2)

    assert isinstance(merged, nimads.Studyset)
    assert merged.id == f"{studyset1.id}_{studyset2.id}"
    assert merged.name == f"Merged: {studyset1.name} + {studyset2.name}"

    # Test invalid merge
    with pytest.raises(ValueError):
        studyset1.merge("not a studyset")


def test_studyset_merge_keeps_labels_of_separately_annotated_groups():
    """Two groups labelled under the same annotation name both keep their labels.

    Annotations were merged by id only, so when both sides had the annotation the
    right side's notes were dropped and its analyses lost every label.
    """

    def load(fname, diagnosis):
        studyset = convert_sleuth_to_studyset(os.path.join(get_test_data_path(), fname))
        frame = pd.DataFrame({"id": studyset.ids, "diagnosis": diagnosis})
        return studyset.with_annotations_df(frame, name="moderators")

    patients = load("test_sleuth_file.txt", "patients")
    controls = load("test_sleuth_file2.txt", "controls")
    expected = {
        **dict.fromkeys(map(str, patients.ids), "patients"),
        **dict.fromkeys(map(str, controls.ids), "controls"),
    }
    assert len(expected) == len(patients.ids) + len(controls.ids)

    merged = patients.merge(controls)

    labels = merged.annotations_df.set_index("id")["diagnosis"]
    assert labels.to_dict() == expected


def test_studyset_merge_prefers_left_notes_of_a_shared_annotation(
    example_nimads_studyset, example_nimads_annotation
):
    """On a shared annotation, the left side's note wins and new keys are added."""
    first = example_nimads_annotation["notes"][0]
    right_annotation = json.loads(json.dumps(example_nimads_annotation))
    right_annotation["note_keys"]["reviewed"] = "boolean"
    for note in right_annotation["notes"]:
        note["note"] = {"include": False, "reviewed": True}
    left_annotation = json.loads(json.dumps(example_nimads_annotation))
    left_annotation["notes"] = [first]
    left = nimads.Studyset(example_nimads_studyset, annotations=left_annotation)
    right = nimads.Studyset(example_nimads_studyset, annotations=right_annotation)

    merged = left.merge(right)

    notes = merged.annotations_df.set_index("id")
    left_id = next(i for i in merged.ids if i.endswith(first["analysis"]))
    assert bool(notes.loc[left_id, "include"]) is bool(first["note"]["include"])
    others = notes.drop(index=left_id)
    assert not others["include"].astype(bool).any()
    assert others["reviewed"].astype(bool).all()


def test_studyset_merge_of_a_shared_annotation_leaves_the_inputs_alone(
    example_nimads_studyset, example_nimads_annotation
):
    """Merging copies the left note keys rather than updating the left store's own."""
    left_annotation = json.loads(json.dumps(example_nimads_annotation))
    left_annotation["note_keys"]["reviewed"] = None
    right_annotation = json.loads(json.dumps(example_nimads_annotation))
    right_annotation["note_keys"].update({"reviewed": "boolean", "score": "number"})
    left = nimads.Studyset(example_nimads_studyset, annotations=left_annotation)
    right = nimads.Studyset(example_nimads_studyset, annotations=right_annotation)

    def note_keys(studyset):
        return studyset.to_dict()["annotations"][0]["note_keys"]

    before = note_keys(left)

    merged = left.merge(right)

    assert note_keys(left) == before
    # A label the left side declares without a type takes the right-hand type.
    assert note_keys(merged) == {"include": "boolean", "reviewed": "boolean", "score": "number"}


def test_studyset_merge_preserves_execution_target():
    """Merging Studysets should preserve the left-hand execution context."""
    source = {
        "study1": {
            "contrasts": {
                "contrast1": {
                    "coords": {"space": "TAL", "x": [0], "y": [0], "z": [0]},
                    "metadata": {"sample_sizes": [20]},
                }
            }
        }
    }
    studyset = nimads.Studyset.from_dataset(Dataset(source, target="ale_2mm"))

    merged = studyset.merge(studyset.copy())

    assert merged.space == "ale_2mm"
    assert merged.masker is not None


@pytest.mark.parametrize("right_basepath_kind", ["absolute", "relative", "none"])
def test_studyset_merge_preserves_image_sources(tmp_path, monkeypatch, right_basepath_kind):
    """Merged image references should retain their original source directories."""
    monkeypatch.chdir(tmp_path)
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_image = left_dir / "imgs" / "z.nii.gz"
    right_image = right_dir / "imgs" / "z.nii.gz"
    left_image.parent.mkdir(parents=True)
    right_image.parent.mkdir(parents=True)
    left_image.write_text("left")
    right_image.write_text("right")

    def make_studyset(study_id, filename, basepath):
        return nimads.Studyset(
            {
                "id": study_id,
                "studies": [
                    {
                        "id": study_id,
                        "analyses": [
                            {
                                "id": "A1",
                                "images": [
                                    {
                                        "value_type": "z",
                                        "filename": filename,
                                        "space": "MNI",
                                    }
                                ],
                                "points": [],
                            }
                        ],
                    }
                ],
            },
            target=None,
            basepath=basepath,
        )

    left = make_studyset("left", "imgs/z.nii.gz", str(left_dir))
    right_basepath = {
        "absolute": str(right_dir),
        "relative": "right",
        "none": None,
    }[right_basepath_kind]
    right = make_studyset(
        "right",
        "imgs/z.nii.gz" if right_basepath else "right/imgs/z.nii.gz",
        right_basepath,
    )

    merged = left.merge(right)

    assert merged.basepath == str(left_dir)
    assert Path(merged.analyses[0].images[0].filename) == left_image
    assert Path(merged.analyses[1].images[0].filename) == right_image
    assert Path(merged.analyses[1].images[0].filename).read_text() == "right"


def test_studyset_init_normalizes_literal_none_strings():
    """Studyset tabular views should normalize literal "None" strings like Dataset does."""
    source = {
        "id": "studyset",
        "studies": [
            {
                "id": "study1",
                "analyses": [
                    {
                        "id": "analysis1",
                        "name": "analysis1",
                        "metadata": {"foo": "None"},
                        "annotations": {"bar": "None"},
                        "texts": {"abstract": "None"},
                        "points": [],
                        "images": [],
                    }
                ],
            }
        ],
    }

    studyset = nimads.Studyset(source)

    assert studyset.metadata.loc[0, "foo"] is None
    assert studyset.annotations_df.loc[0, "bar"] is None
    assert studyset.texts.loc[0, "abstract"] is None


def test_get_analyses_by_coordinate(example_nimads_studyset):
    """Test retrieving analyses by coordinates."""
    studyset = nimads.Studyset(example_nimads_studyset)

    # Test with radius
    xyz = [0, 0, 0]
    results_r = studyset.get_analyses_by_coordinate(xyz, r=10)
    assert isinstance(results_r, list)

    # Test with n nearest
    results_n = studyset.get_analyses_by_coordinate(xyz, n=5)
    assert isinstance(results_n, list)
    assert len(results_n) <= 5

    # Test invalid parameters
    with pytest.raises(ValueError):
        studyset.get_analyses_by_coordinate(xyz)  # Neither r nor n
    with pytest.raises(ValueError):
        studyset.get_analyses_by_coordinate(xyz, r=10, n=5)  # Both r and n
    with pytest.raises(ValueError):
        studyset.get_analyses_by_coordinate([0, 0])  # Invalid coordinates


def test_get_analyses_by_mask(example_nimads_studyset, mni_mask):
    """Test retrieving analyses by mask."""
    studyset = nimads.Studyset(example_nimads_studyset)

    results = studyset.get_analyses_by_mask(mni_mask)
    assert isinstance(results, list)


def test_get_analyses_by_label(example_nimads_studyset):
    """Test retrieving analyses by label threshold."""
    studyset = nimads.Studyset(example_nimads_studyset)
    values = np.array([[1.0] if i < 2 else [0.0] for i in range(len(studyset.ids))])
    labelled = studyset.with_annotation("custom", ["custom_label"], values)
    expected = [str(i) for i in labelled.ids[:2]]

    results = labelled.get_analyses_by_label("custom_label", label_threshold=0.5)

    assert sorted(results) == sorted(expected)


def test_get_analyses_by_metadata(example_nimads_studyset):
    """Test retrieving analyses by metadata."""
    studyset = nimads.Studyset(example_nimads_studyset)

    # Add some metadata for testing
    key = "test_key"
    value = "test_value"
    for study in studyset.studies:
        for analysis in study.analyses:
            analysis.metadata[key] = value

    # Test with key only
    results1 = studyset.get_analyses_by_metadata(key)
    assert isinstance(results1, dict)

    # Test with key and value
    results2 = studyset.get_analyses_by_metadata(key, value)
    assert isinstance(results2, dict)
    assert all(list(d.values())[0] == value for d in results2.values())


def test_get_studies_by_coordinate(example_nimads_studyset):
    """Test the direct Studyset coordinate search wrapper."""
    studyset = nimads.Studyset(example_nimads_studyset)
    xyz = [[0, 0, 0]]

    results = studyset.get_studies_by_coordinate(xyz, r=10)
    expected = studyset.get_studies_by_coordinate(xyz, r=10)

    assert isinstance(results, list)
    assert set(results) == set(expected)


def test_data_retrieval_methods(example_nimads_studyset):
    """Nested and tabular retrieval should agree about what the studyset holds."""
    studyset = nimads.Studyset(example_nimads_studyset)
    analysis_ids = [str(i).rsplit("-", 1)[-1] for i in studyset.ids[:3]]

    # Nested retrieval, keyed by analysis id
    points = studyset.get_points(analysis_ids)
    assert isinstance(points, dict)
    assert set(points) <= set(analysis_ids)

    annotations = studyset.get_annotations(analysis_ids)
    assert isinstance(annotations, dict)

    # Tabular retrieval, one entry per selected analysis
    assert isinstance(studyset.get_images(), list)
    assert isinstance(studyset.get_metadata(), list)
    assert isinstance(studyset.get_texts(), list)

    # And the accessors agree with the frames
    accessor_counts = {analysis.id: len(analysis.points) for analysis in studyset.analyses}
    frame_counts = studyset.coordinates.groupby("contrast_id").size().to_dict()
    for contrast_id, count in frame_counts.items():
        assert accessor_counts[contrast_id] == count


def test_selection_reaches_nested_accessors(split_studyset):
    """Every path out of a selected Studyset reports the same analyses and foci.

    The accessors used to hold only a store row, so a walk read the store's full
    ranges and handed back the analyses and foci the selection had dropped.
    """
    studyset = nimads.Studyset(split_studyset, target=None)

    sub = studyset.slice(["S1-A1"]).select_points([True, False, False])

    kept = {"A1": [[1.0, 2.0, 3.0]]}
    assert {a.id: [p.coordinates for p in a.points] for a in sub.analyses} == kept
    assert {
        a.id: [p.coordinates for p in a.points] for s in sub.studies for a in s.analyses
    } == kept
    # Reverse navigation is a walk too, so it hides what the walk down hid.
    assert [a.id for a in sub.analyses[0].study.analyses] == ["A1"]
    assert sub.coordinates[["x", "y", "z"]].to_numpy().tolist() == kept["A1"]
    # An unselected studyset still walks the whole store.
    assert {a.id: len(a.points) for s in studyset.studies for a in s.analyses} == {
        "A1": 2,
        "A2": 1,
    }
    # A point mask is aligned to the studyset's foci, not to what the slice kept.
    with pytest.raises(ValueError, match="one entry per focus"):
        sub.select_points([True, False])


def test_selection_reaches_export(split_studyset, tmp_path):
    """A selection survives every way out of a Studyset, not just the frames.

    A point mask lives on the view rather than in the columns, so export has to
    materialise it; analysis selection was already passed as rows.
    """
    sub = (
        nimads.Studyset(split_studyset, target=None)
        .slice(["S1-A1"])
        .select_points([True, False, False])
    )
    kept = {"A1": [[1.0, 2.0, 3.0]]}

    def analyses_of(document):
        return {
            a["id"]: [p["coordinates"] for p in a["points"]]
            for s in document["studies"]
            for a in s["analyses"]
        }

    assert analyses_of(sub.to_dict()) == kept

    sub.to_nimads(tmp_path / "selected.json")
    assert analyses_of(load_json(str(tmp_path / "selected.json"))) == kept

    sub.to_parquet(tmp_path / "release")
    assert analyses_of(nimads.Studyset.from_parquet(tmp_path / "release").to_dict()) == kept

    dataset = sub.to_dataset()
    assert list(dataset.ids) == ["S1-A1"]
    assert dataset.coordinates[["x", "y", "z"]].to_numpy().tolist() == kept["A1"]


def test_accessors_read_in_their_view_s_space(split_studyset):
    """An accessor reports coordinates in the space its view reads them in.

    The view is the accessor's only input, so a selection and a space cannot
    come from different places.
    """
    raw = nimads.Studyset(split_studyset, target=None)
    projected = nimads.Studyset(split_studyset, target="TAL")

    point = projected.analyses[0].points[0]
    assert (raw.analyses[0].points[0].space, point.space) == ("MNI", "TAL")
    assert point.coordinates != raw.analyses[0].points[0].coordinates
    # And the accessor agrees with the frame the same view builds.
    assert point.coordinates == projected.coordinates[["x", "y", "z"]].to_numpy()[0].tolist()


def test_image_references_resolve_against_the_view(tmp_path):
    """Image paths come back openable, while export still writes what NIMADS stores.

    A reference is stored relative, so the frames resolved it against the base
    path and the accessors did not, which left the two Dataset doors disagreeing.
    """
    (tmp_path / "imgs").mkdir()
    (tmp_path / "imgs" / "z.nii.gz").write_text("placeholder")
    image_doc = {
        "value_type": "z",
        "filename": "imgs/z.nii.gz",
        "url": "https://neurovault.org/images/1",
        "space": "MNI",
    }
    doc = {
        "id": "example",
        "studies": [
            {
                "id": "S1",
                "name": "s1",
                "analyses": [{"id": "A1", "images": [image_doc], "points": []}],
            }
        ],
    }
    rooted = nimads.Studyset(doc, target=None, basepath=str(tmp_path))
    image = rooted.analyses[0].images[0]

    # Compared as paths, not as strings: joining a POSIX-style reference onto a
    # Windows base path gives mixed separators, which open fine and compare equal
    # as paths but not as text.
    assert Path(image.filename) == tmp_path / "imgs" / "z.nii.gz"
    assert Path(image.filename).is_file()
    assert nimads.Studyset(doc, target=None).analyses[0].images[0].filename == "imgs/z.nii.gz"
    # A URL is already a location; only relative paths are resolved.
    assert image.url == image_doc["url"]
    # Export writes the document's own form, base path or not.
    exported = rooted.to_dict()["studies"][0]["analyses"][0]["images"][0]
    assert exported["filename"] == image_doc["filename"]
    # Both doors into a Dataset resolve the same way.
    from nimare.io import convert_nimads_to_dataset

    direct = convert_nimads_to_dataset(rooted).images["z"].tolist()
    assert direct == rooted.to_dataset().images["z"].tolist()
    assert [Path(p) for p in direct] == [Path(image.filename)]
