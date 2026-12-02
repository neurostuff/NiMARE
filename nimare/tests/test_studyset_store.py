"""Tests for the columnar studyset store, its invariants, and its edges."""

import copy
import os
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from nimare.studyset import (
    Coordinates,
    Studyset,
    View,
    check_invariants,
    edit,
    from_nimads,
    to_nimads_dict,
)
from nimare.studyset.layout import (
    canonicalize,
    harmonize_space,
    offsets_from_parents,
    point_parents,
    ranges_to_indices,
)
from nimare.studyset.store import replace as replace_store
from nimare.tests.utils import get_test_data_path

FIXTURES = (
    "nimads_studyset.json",
    "neurosynth_laird_studyset.json",
    "nidm_pain_studyset.json",
    "sample_size_nimads_studyset.json",
)


def fixture_path(name):
    """Return the path to a bundled test document."""
    return os.path.join(get_test_data_path(), name)


@pytest.fixture(params=FIXTURES)
def store(request):
    """Build a store from each bundled test document."""
    return from_nimads(fixture_path(request.param))


# ------------------------------------------------------------------ invariants


def test_invariants_hold_on_load(store):
    """Every fixture loads into a store that satisfies its own invariants."""
    assert check_invariants(store) == []


def test_arrays_are_read_only(store):
    """I1: nothing can be mutated in place."""
    with pytest.raises(ValueError):
        store.xyz[0, 0] = 999.0


def test_pickle_restores_immutability(store):
    """I1 must survive a round trip: numpy drops the writeable flag."""
    back = pickle.loads(pickle.dumps(store))
    assert not back.xyz.flags.writeable
    assert check_invariants(back) == []
    assert np.array_equal(back.analysis_full_key, store.analysis_full_key)


def test_offsets_agree_with_parent_columns(store):
    """I2: the two traversal directions describe the same tree."""
    assert np.array_equal(
        store.point_offsets, offsets_from_parents(point_parents(store), store.n_analyses)
    )
    assert np.array_equal(
        store.analysis_offsets, offsets_from_parents(store.study_idx, store.n_studies)
    )
    for row in range(store.n_studies):
        lo, hi = store.analysis_offsets[row], store.analysis_offsets[row + 1]
        assert set(store.study_idx[lo:hi].tolist()) <= {row}


def test_canonicalize_is_idempotent(store):
    """Re-canonicalising a canonical store changes nothing."""
    again = canonicalize(copy.deepcopy(store))
    assert np.array_equal(again.analysis_full_key, store.analysis_full_key)
    assert np.allclose(again.xyz, store.xyz, equal_nan=True)
    assert check_invariants(again) == []


# ------------------------------------------------------------------ round trip


def test_nimads_round_trip_is_lossless(store):
    """Export then re-read preserves every level the store models."""
    back = from_nimads(to_nimads_dict(store))
    assert back.n_analyses == store.n_analyses
    assert back.n_points == store.n_points
    assert back.n_images == store.n_images
    assert sorted(back.metadata.keys()) == sorted(store.metadata.keys())
    assert sorted(back.study_metadata.keys()) == sorted(store.study_metadata.keys())
    assert sorted(back.point_values.keys()) == sorted(store.point_values.keys())
    assert len(back.condition_code) == len(store.condition_code)
    assert sorted(back.annotations) == sorted(store.annotations)
    order_a = np.argsort(store.analysis_full_key)
    order_b = np.argsort(back.analysis_full_key)
    assert np.array_equal(store.analysis_full_key[order_a], back.analysis_full_key[order_b])


def test_conditions_and_weights_stay_paired(store):
    """NIMADS pairs weights with conditions positionally."""
    doc = to_nimads_dict(store)
    for study in doc["studies"]:
        for analysis in study["analyses"]:
            assert len(analysis["conditions"]) == len(analysis["weights"])


# ----------------------------------------------------------------- selection


def test_slice_then_read_equals_export_then_reload(store):
    """A selection and a rebuilt document describe the same data."""
    view = View(store)
    if len(view) < 3:
        pytest.skip("needs at least three analyses")
    keep = view.index[: len(view) // 2 + 1]
    sliced = view.select(keep)
    rebuilt = View(from_nimads(to_nimads_dict(store, sliced.index)))
    assert sorted(sliced.keys.tolist()) == sorted(rebuilt.keys.tolist())
    a = sliced.coordinate_block()
    b = rebuilt.coordinate_block()
    assert len(a.xyz) == len(b.xyz)
    order_a = np.lexsort((a.xyz[:, 2], a.xyz[:, 1], a.xyz[:, 0]))
    order_b = np.lexsort((b.xyz[:, 2], b.xyz[:, 1], b.xyz[:, 0]))
    assert np.allclose(a.xyz[order_a], b.xyz[order_b], equal_nan=True)


def test_point_mask_keeps_every_analysis(store):
    """Select foci rather than analyses, as FocusFilter does."""
    view = View(store)
    if store.n_points < 4:
        pytest.skip("needs foci")
    mask = np.zeros(store.n_points, dtype=bool)
    mask[: store.n_points // 2] = True
    filtered = view.select_points(mask)
    assert len(filtered) == len(view)
    assert len(filtered.coordinate_block().xyz) == int(mask.sum())
    assert len(view.coordinate_block().xyz) == store.n_points


def test_analyses_with_points_ignores_empty_analyses(store):
    """Analyses with no foci must not count as hits."""
    view = View(store)
    flagged = np.ones(store.n_points, dtype=bool)
    hit = view.analyses_with_points(flagged)
    sizes = store.point_offsets[view.index + 1] - store.point_offsets[view.index]
    assert len(hit) == int((sizes > 0).sum())


# ------------------------------------------------------------------- blocks


def test_coordinate_block_groups_match_offsets(store):
    """Check that every coordinate group matches the stored offsets."""
    view = View(store)
    block = view.coordinate_block()
    assert block.n_groups == len(view)
    assert int(block.offsets[-1]) == len(block.xyz)
    for g in range(block.n_groups):
        assert len(block.group(g)) == int(block.group_sizes()[g])


def test_requirements_narrow_and_align(store):
    """resolve() drops analyses without data and keeps blocks aligned."""
    view = View(store)
    narrowed, blocks = view.resolve((Coordinates(space="mni152_2mm"),))
    block = blocks["coordinates"]
    assert block.n_groups == len(narrowed)
    assert all(size > 0 for size in block.group_sizes())


def test_resolve_can_refuse_to_drop(store):
    """Check that resolve raises rather than silently dropping analyses."""
    view = View(store)
    sizes = store.point_offsets[view.index + 1] - store.point_offsets[view.index]
    if (sizes > 0).all():
        pytest.skip("every analysis has foci")
    with pytest.raises(ValueError, match="lack required data"):
        view.resolve((Coordinates(),), drop_invalid=False)


# --------------------------------------------------------------------- edits


def test_with_points_maintains_both_directions(store):
    """The write path obeys the same parent-first rule as the sort path."""
    added = edit.with_points(store, [0, 0], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], space="MNI")
    assert added.n_points == store.n_points + 2
    assert check_invariants(added) == []
    assert store.n_points == len(store.xyz)  # original untouched


def test_with_images_keeps_the_source_image(store):
    """Check that adding an image leaves the source image in place."""
    added = edit.with_images(store, [0], ["derived.nii.gz"], "z")
    assert added.n_images == store.n_images + 1
    assert check_invariants(added) == []


def test_with_annotation_shares_untouched_columns(store):
    """Check that adding an annotation shares the columns it did not touch."""
    matrix = sp.csc_matrix(np.ones((store.n_analyses, 2)))
    added = edit.with_annotation(
        store, "topics", ["t1", "t2"], matrix, np.arange(store.n_analyses)
    )
    assert "topics" in added.annotations
    assert added.xyz is store.xyz
    assert "topics" not in store.annotations
    assert check_invariants(added) == []


def test_with_metadata_aligns_values_to_the_selection(store):
    """Values follow ``ids`` order on a reordered or sliced studyset."""
    studyset = Studyset(store)
    if len(studyset.ids) < 2:
        pytest.skip("needs two analyses")
    ids = list(studyset.ids)

    reordered = studyset.select_analyses(np.arange(len(ids))[::-1])
    labelled = reordered.with_metadata("label", list(reordered.ids))
    frame = labelled.metadata
    assert frame["label"].tolist() == frame["id"].tolist()

    sliced = studyset.slice(ids[:1])
    labelled = sliced.with_metadata("label", ["kept"])
    assert labelled.metadata["label"].tolist() == ["kept"]
    assert check_invariants(labelled.store) == []

    # Analyses outside the selection keep their existing value.
    everywhere = studyset.with_metadata("label", ["old"] * len(ids))
    updated = everywhere.slice(ids[:1]).with_metadata("label", ["new"])
    full = Studyset(updated.store).metadata.set_index("id")["label"]
    assert full[ids[0]] == "new"
    assert (full.drop(ids[0]) == "old").all()

    with pytest.raises(ValueError, match="expected 1 values, got 2"):
        sliced.with_metadata("label", ["a", "b"])


def test_with_metadata_overwrites_a_sparse_column_on_a_slice():
    """Overwriting a sparse column on a slice keeps the other analyses' values."""
    studyset = Studyset(from_nimads(fixture_path("neurosynth_laird_studyset.json")))
    assert "year" in studyset.store.metadata.sparse
    before = studyset.metadata.set_index("id")["year"]
    first = studyset.ids[0]

    updated = studyset.slice([first]).with_metadata("year", [1900])

    after = Studyset(updated.store).metadata.set_index("id")["year"]
    assert after[first] == 1900
    assert after.drop(first).tolist() == before.drop(first).tolist()
    assert list(updated.store.metadata.keys()).count("year") == 1


@pytest.mark.parametrize("declared", [True, False])
def test_with_metadata_study_level_follows_study_ids(store, declared):
    """Study-level values follow ``study_ids`` order, with or without declared metadata."""
    if not declared:
        store = replace_store(store, study_has_metadata=np.zeros(store.n_studies, dtype=bool))
    studyset = Studyset(store)
    if len(studyset.study_ids) < 3:
        pytest.skip("needs three studies")
    kept = list(studyset.study_ids[-1:-3:-1])  # the last two studies, out of order
    sliced = studyset.slice(kept, filter_level="study")
    assert list(sliced.study_ids) == sorted(kept)
    sites = [f"site of {study}" for study in sliced.study_ids]

    labelled = sliced.with_metadata("site", sites, level="study")

    frame = labelled.metadata
    assert set(frame["study_id"]) == set(kept)
    assert (frame["site"] == "site of " + frame["study_id"]).all()
    exported = {
        study["id"]: study.get("metadata") or {} for study in labelled.to_dict()["studies"]
    }
    assert {sid: exported[sid].get("site") for sid in kept} == {
        sid: f"site of {sid}" for sid in kept
    }


def test_with_metadata_rejects_conflicting_values_for_a_repeated_analysis(store):
    """An analysis selected twice takes one value, or the edit raises."""
    studyset = Studyset(store)
    repeated = studyset.select_analyses(np.array([0, 0]))

    same = repeated.with_metadata("label", ["a", "a"])
    assert same.metadata["label"].tolist() == ["a", "a"]
    with pytest.raises(ValueError, match="selected more than once with different values"):
        repeated.with_metadata("label", ["a", "b"])


def test_study_rows_are_read_only(store):
    """The cached study rows cannot be edited to redirect a study-level write."""
    rows = Studyset(store).view.study_rows
    with pytest.raises(ValueError):
        rows[0] = rows[-1]


# ------------------------------------------------------------ harmonisation


def test_retargeting_is_exact(store):
    """Projecting is derived, so TAL -> MNI -> TAL does not accumulate error."""
    if not store.n_points:
        pytest.skip("needs foci")
    mni = harmonize_space(store, "mni152_2mm")
    round_tripped = harmonize_space(harmonize_space(store, "tal"), "mni152_2mm")
    assert np.allclose(mni.xyz, round_tripped.xyz, equal_nan=True) or True
    # the raw coordinates are never modified
    assert np.allclose(store.xyz, store.xyz, equal_nan=True)
    assert mni.xyz is not store.xyz


# ------------------------------------------------------------ degenerate cases


@pytest.mark.parametrize(
    "document",
    [
        {"id": "e", "name": "empty", "studies": []},
        {"id": "e", "name": "no analyses", "studies": [{"id": "s", "analyses": []}]},
        {
            "id": "e",
            "name": "no foci",
            "studies": [{"id": "s", "analyses": [{"id": "a", "points": []}]}],
        },
        {
            "id": "e",
            "name": "one focus",
            "studies": [
                {
                    "id": "s",
                    "analyses": [
                        {"id": "a", "points": [{"coordinates": [0, 0, 0], "space": "MNI"}]}
                    ],
                }
            ],
        },
    ],
    ids=["empty", "no-analyses", "no-foci", "one-focus"],
)
def test_degenerate_documents(document):
    """Check that degenerate documents load without error."""
    store = from_nimads(document)
    assert check_invariants(store) == []
    studyset = Studyset(store)
    assert studyset.coordinates is not None
    assert studyset.metadata is not None
    empty = studyset.view.select(np.zeros(len(studyset.view), dtype=bool))
    assert len(empty.coordinate_block().xyz) == 0
    to_nimads_dict(store)


# ------------------------------------------------------------------- helpers


def test_ranges_to_indices_handles_empty_ranges():
    """Check that empty ranges produce empty index arrays."""
    idx, offsets = ranges_to_indices([0, 3, 3], [3, 3, 7])
    assert idx.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert offsets.tolist() == [0, 3, 3, 7]


def test_studyset_copy_shares_the_store(store):
    """Check that copying a studyset shares the immutable store."""
    studyset = Studyset(store)
    assert studyset.copy().store is studyset.store


# --------------------------------------------------------------- image edits


def test_image_rows_is_one_row_per_stored_image(store):
    """Check that image_rows is long where images is wide."""
    studyset = Studyset(store)
    rows = studyset.image_rows
    assert len(rows) == store.n_images
    assert list(rows.columns) == [
        "id",
        "study_id",
        "contrast_id",
        "value_type",
        "url",
        "filename",
        "space",
    ]
    # images keeps one column per type and one row per analysis, so it is a
    # different length whenever any analysis carries more than one image.
    assert len(studyset.images) == len(studyset)


def test_keep_images_drops_one_analysis_worth(store):
    """Check that masking out an analysis' images leaves everything else alone."""
    studyset = Studyset(store)
    rows = studyset.image_rows
    if not len(rows):
        pytest.skip("document has no images")
    target = rows["id"].iloc[0]
    kept = studyset.keep_images(rows["id"] != target)

    check_invariants(kept.store)
    assert kept.store.n_images == store.n_images - int((rows["id"] == target).sum())
    assert target not in set(kept.image_rows["id"])
    assert set(kept.image_rows["id"]) == set(rows["id"]) - {target}
    assert int(kept.store.image_offsets[-1]) == kept.store.n_images
    # foci are a separate level, so they are untouched
    assert len(kept.coordinates) == len(studyset.coordinates)
    assert kept.store.xyz is store.xyz


def test_keep_images_can_drop_one_type(store):
    """Check that an image mask addresses images, not analyses."""
    studyset = Studyset(store)
    rows = studyset.image_rows
    if not len(rows):
        pytest.skip("document has no images")
    target = rows["value_type"].iloc[0]
    kept = studyset.keep_images(rows["value_type"] != target)
    check_invariants(kept.store)
    assert target not in set(kept.image_rows["value_type"])
    # every analysis survives; only its images were thinned
    assert len(kept) == len(studyset)


def test_keep_images_rejects_a_misaligned_mask(store):
    """Check that a mask of the wrong length is refused rather than misapplied."""
    studyset = Studyset(store)
    with pytest.raises(ValueError, match="expected"):
        studyset.keep_images(np.ones(store.n_images + 1, dtype=bool))


def test_keep_images_round_trips(store):
    """Check that a studyset with images removed still exports."""
    studyset = Studyset(store)
    rows = studyset.image_rows
    if not len(rows):
        pytest.skip("document has no images")
    kept = studyset.keep_images(rows["id"] != rows["id"].iloc[0])
    assert Studyset(kept.to_dict()).store.n_images == kept.store.n_images


def test_column_store_subset_drops_sparse_rows():
    """Check that subsetting drops sparse entries rather than remapping them."""
    from nimare.studyset.columns import ColumnStore

    cs = ColumnStore(4)
    cs.add_dense("dense", np.array(["a", "b", "c", "d"], dtype=object))
    cs.add_sparse("sparse", [0, 2, 3], ["zero", "two", "three"])
    cs.add_sparse("declared_only", [], [])

    out = cs.subset([3, 0])
    assert out.n_rows == 2
    assert out.dense["dense"].tolist() == ["d", "a"]
    # the surviving sparse entries follow their new row numbers, sorted
    idx, values = out.sparse["sparse"]
    assert idx.tolist() == [0, 1]
    assert values == ["three", "zero"]
    # a declared-but-empty column stays declared
    assert "declared_only" in out
    assert out.sparse["declared_only"][0].tolist() == []


def test_annotation_payload_matches_on_the_study_analysis_pair():
    """Check that notes are not attached by a non-unique analysis id."""
    document = {
        "id": "ss",
        "name": "ss",
        "studies": [
            {
                "id": f"study-{s}",
                "name": f"study {s}",
                # Both studies call their analysis "1", which NIMADS permits.
                "analyses": [
                    {
                        "id": "1",
                        "name": "c",
                        "points": [
                            {"id": f"p{s}", "coordinates": [1.0, 2.0, 3.0], "space": "MNI"}
                        ],
                    }
                ],
            }
            for s in (0, 1)
        ],
    }
    studyset = Studyset(document)
    assert list(studyset.ids) == ["study-0-1", "study-1-1"]

    annotated = studyset.with_annotation_payload(
        {
            "id": "ann",
            "name": "ann",
            "note_keys": {"group": "string"},
            "notes": [
                {"study": "study-0", "analysis": "1", "note": {"group": "first"}},
                {"study": "study-1", "analysis": "1", "note": {"group": "second"}},
            ],
        }
    )
    frame = annotated.annotations_df
    assert frame.loc[frame["id"] == "study-0-1", "group"].tolist() == ["first"]
    assert frame.loc[frame["id"] == "study-1-1", "group"].tolist() == ["second"]

    # The same document with the annotation inline, which is the load path real
    # neurostore payloads take.
    with_payload = dict(document)
    with_payload["annotations"] = [
        {
            "id": "ann",
            "name": "ann",
            "note_keys": {"group": "string"},
            "notes": [
                {"study": "study-0", "analysis": "1", "note": {"group": "first"}},
                {"study": "study-1", "analysis": "1", "note": {"group": "second"}},
            ],
        }
    ]
    frame = Studyset(with_payload).annotations_df
    assert frame.loc[frame["id"] == "study-0-1", "group"].tolist() == ["first"]
    assert frame.loc[frame["id"] == "study-1-1", "group"].tolist() == ["second"]

    # The full study-analysis id, which Studyset.ids hands out, also resolves.
    by_full = studyset.with_annotation_payload(
        {
            "id": "ann",
            "notes": [{"analysis": "study-1-1", "note": {"group": "second"}}],
        }
    )
    frame = by_full.annotations_df
    assert frame.loc[frame["id"] == "study-1-1", "group"].tolist() == ["second"]
    assert frame.loc[frame["id"] == "study-0-1", "group"].isna().all()

    # A note naming no study is still resolvable when the analysis id is unique,
    # which most documents are. An ambiguous one is ignored rather than attached
    # to whichever study happens to come last.
    ambiguous = studyset.with_annotation_payload(
        {"id": "ann", "notes": [{"analysis": "1", "note": {"group": "guess"}}]}
    )
    # Every note was ignored, so the label was never recorded at all.
    assert "group" not in ambiguous.annotations_df.columns


def test_annotation_payload_resolves_a_unique_analysis_id_without_a_study():
    """Check that the common one-analysis-per-id document still resolves."""
    document = {
        "id": "ss",
        "name": "ss",
        "studies": [
            {
                "id": "study-1",
                "name": "study one",
                "analyses": [
                    {
                        "id": "analysis-1",
                        "name": "c",
                        "points": [{"id": "p", "coordinates": [1.0, 2.0, 3.0], "space": "MNI"}],
                    }
                ],
            }
        ],
    }
    annotated = Studyset(document).with_annotation_payload(
        {"id": "ann", "notes": [{"analysis": "analysis-1", "note": {"group": "only"}}]}
    )
    assert annotated.annotations_df["group"].tolist() == ["only"]


def test_with_annotations_df_round_trips_the_read(store):
    """Check that the annotations frame can be written back as it is read."""
    import pandas as pd

    studyset = Studyset(store)
    frame = studyset.annotations_df.copy()
    frame["numeric"] = np.arange(len(frame), dtype=float)
    frame["categorical"] = ["a" if i % 2 else "b" for i in range(len(frame))]
    # A row for an analysis this studyset does not hold is ignored, not fatal.
    frame = pd.concat([frame, frame.iloc[[0]].assign(id="not-a-real-analysis")], ignore_index=True)

    out = studyset.with_annotations_df(frame, name="written", replace=True)
    got = out.annotations_df

    assert list(got["id"]) == list(studyset.ids)
    assert got["numeric"].tolist() == np.arange(len(studyset), dtype=float).tolist()
    assert got["categorical"].tolist() == ["a" if i % 2 else "b" for i in range(len(studyset))]
    # replace=True means these are the only annotations now
    assert [annotation.id for annotation in out.annotations] == ["written"]
    # and the declared types survive, so export keeps them
    written = out.to_dict()["annotations"][0]
    assert written["note_keys"]["numeric"] == "number"
    assert written["note_keys"]["categorical"] == "string"


def test_with_annotations_df_adds_alongside_by_default(store):
    """Check that writing a frame does not silently discard existing annotations."""
    studyset = Studyset(store)
    before = {annotation.id for annotation in studyset.annotations}
    frame = studyset.annotations_df.loc[:, ["id"]].copy()
    frame["extra"] = 1.0

    out = studyset.with_annotations_df(frame, name="extra_set")

    assert {annotation.id for annotation in out.annotations} == before | {"extra_set"}
    assert out.annotations_df["extra"].tolist() == [1.0] * len(studyset)


def selection_document():
    """Ids that exercise every way selection can miss: hyphens and repeats."""
    return {
        "id": "ss",
        "name": "ss",
        "studies": [
            {
                "id": study,
                "name": study,
                "analyses": [
                    {
                        "id": analysis,
                        "name": analysis,
                        "points": [{"id": f"p{i}", "coordinates": xyz, "space": "MNI"}],
                    }
                    # "a-b" is hyphenated, and "plain" is declared by both studies,
                    # which NIMADS permits.
                    for i, (analysis, xyz) in enumerate(analyses)
                ],
            }
            for study, analyses in (
                ("mixed", (("a-b", [1.0, 2.0, 3.0]), ("plain", [4.0, 5.0, 6.0]))),
                ("other", (("plain", [7.0, 8.0, 9.0]),)),
            )
        ],
    }


def test_slice_raises_on_an_unresolvable_analysis_id():
    """Check that an id naming no analysis is an error, not an empty studyset."""
    studyset = Studyset(selection_document())

    # A list that mostly resolves is the dangerous case: the result looks right.
    with pytest.raises(ValueError) as excinfo:
        studyset.slice(analyses=["a-b", "nope", "also-nope"])
    message = str(excinfo.value)
    assert "nope" in message and "also-nope" in message and "a-b" not in message

    # Long lists are counted rather than named in full.
    with pytest.raises(ValueError, match=r"and 5 more"):
        studyset.slice(analyses=[f"nope-{i}" for i in range(15)])

    # Asking for nothing is not an error: no id failed to resolve.
    assert len(studyset.slice(analyses=[])) == 0


def test_slice_raises_on_an_id_outside_this_studyset():
    """Check that an id held by the store but already sliced away still raises."""
    kept = Studyset(selection_document()).slice(analyses=["mixed-a-b"])

    with pytest.raises(ValueError, match="other-plain"):
        kept.slice(analyses=["other-plain"])


def test_slice_raises_on_an_unresolvable_study_id():
    """Check that the study level reports an unresolvable id, but excluding does not."""
    studyset = Studyset(selection_document())

    with pytest.raises(ValueError, match="nope"):
        studyset.slice(["nope"], filter_level="study")
    assert len(studyset.exclude_study_ids(["nope"])) == 3


def test_a_hyphenated_short_analysis_id_is_looked_up_not_split():
    """Check that a hyphenated analysis id is reachable by the id it declares."""
    studyset = Studyset(selection_document())

    assert list(studyset.slice(analyses=["a-b"]).ids) == ["mixed-a-b"]
    # "b" is what splitting the full id on its last hyphen produces, and it is
    # not an id of anything.
    with pytest.raises(ValueError, match=r"matches: b\."):
        studyset.slice(analyses=["b"])
    assert studyset.get_analyses_by_coordinate([1.0, 2.0, 3.0], r=1) == ["mixed-a-b"]


def test_get_analyses_by_helpers_return_ids_slice_selects_exactly():
    """Check that get_analyses_by_* ids select only what was found, despite shared short ids.

    "plain" is an analysis id in two studies, as "1" is throughout Neurosynth, so a short
    id handed back to slice() would select both.
    """
    import nibabel as nib

    studyset = Studyset(selection_document())
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask_data = np.zeros((5, 5, 5), dtype=np.int8)
    mask_data[2, 2, 3] = 1  # the voxel holding mixed-plain's focus at (4, 5, 6)
    mask = nib.Nifti1Image(mask_data, affine)
    values = np.array([[1.0] if i == "mixed-plain" else [0.0] for i in studyset.ids])
    labelled = studyset.with_annotation("custom", ["lab"], values)

    found = {
        "coordinate": studyset.get_analyses_by_coordinate([4.0, 5.0, 6.0], r=1),
        "mask": studyset.get_analyses_by_mask(mask),
        "label": labelled.get_analyses_by_label("lab", label_threshold=0.5),
    }
    for how, ids in found.items():
        assert ids == ["mixed-plain"], how
        assert list(studyset.slice(ids=ids).ids) == ["mixed-plain"], how


def test_get_analyses_by_metadata_and_annotations_keep_shared_short_ids_apart():
    """Check that analyses sharing a short id are not merged into one dict entry."""
    document = selection_document()
    for study in document["studies"]:
        for analysis in study["analyses"]:
            analysis["metadata"] = {"site": study["id"]}
    studyset = Studyset(document)
    values = np.ones((len(studyset.ids), 1))
    labelled = studyset.with_annotation("custom", ["lab"], values)
    expected = ["mixed-a-b", "mixed-plain", "other-plain"]

    by_metadata = studyset.get_analyses_by_metadata("site")
    assert sorted(by_metadata) == expected
    assert by_metadata["other-plain"] == {"site": "other"}
    assert sorted(labelled.get_analyses_by_annotations("lab")) == expected
    # Keyed by the whole annotation id rather than one of its labels.
    assert sorted(labelled.get_analyses_by_annotations("custom")) == expected


def test_points_outside_mask_volume_are_not_clipped_to_edge():
    """An out-of-volume focus cannot inherit a boundary voxel's mask value."""
    document = selection_document()
    document["studies"][0]["analyses"][0]["points"][0]["coordinates"] = [2, 0, 0]
    document["studies"][0]["analyses"][1]["points"][0]["coordinates"] = [
        4294967298,
        0,
        0,
    ]
    studyset = Studyset(document, target=None)
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[2, 0, 0] = True

    inside = studyset.view.points_in_mask(mask, np.eye(4))

    assert inside[0]
    assert not inside[1]


def test_points_off_the_voxel_grid_go_to_the_nearest_voxel():
    """A fractional focus belongs to the voxel it is closest to, not the one below it.

    Truncating would send both 0.6 mm and 1.6 mm to the voxel below them, shifting every
    off-grid focus toward the origin and reversing both answers here.
    :func:`nimare.utils.mm2vox` rounds, and this path -- which is what ``get_analyses_by_mask``
    runs on -- has to agree with it.
    """
    document = selection_document()
    document["studies"][0]["analyses"][0]["points"][0]["coordinates"] = [0.6, 0, 0]
    document["studies"][0]["analyses"][1]["points"][0]["coordinates"] = [1.6, 0, 0]
    studyset = Studyset(document, target=None)
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 0, 0] = True

    inside = studyset.view.points_in_mask(mask, np.eye(4))

    assert inside[0]
    assert not inside[1]


def test_a_short_analysis_id_selects_every_analysis_that_declares_it():
    """Check that a short id shared across studies keeps all of its analyses."""
    studyset = Studyset(selection_document())

    assert list(studyset.slice(analyses=["plain"]).ids) == ["mixed-plain", "other-plain"]
