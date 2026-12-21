"""Test nimare.annotate.author_topic."""

import warnings

import nibabel as nib
import numpy as np
import pytest
from nilearn.maskers import NiftiLabelsMasker, NiftiMasker

from nimare.annotate import AuthorTopicModel
from nimare.annotate.author_topic import _TorchEStep
from nimare.dataset import Dataset
from nimare.nimads import Studyset

SHAPE = (10, 10, 10)
AFFINE = np.diag([4.0, 4.0, 4.0, 1.0])
AFFINE[:3, 3] = -18.0
# True P(component | author) over [map_1, map_2, map_3, flat].
TRUE_THETA = {
    "a": [0.85, 0.05, 0.05, 0.05],
    "b": [0.05, 0.85, 0.05, 0.05],
    "visual": [0.02, 0.02, 0.9, 0.06],
}


def _grid():
    ijk = np.argwhere(np.ones(SHAPE, bool))
    return ijk, nib.affines.apply_affine(AFFINE, ijk)


def _maps():
    """Three Gaussian blobs in z units, as a 4D image."""
    ijk, xyz = _grid()
    centers = [(-10, -10, 0), (10, 10, 0), (0, 0, 14)]
    data = np.zeros(SHAPE + (3,))
    for k, c in enumerate(centers):
        z = 6.0 * np.exp(-((xyz - c) ** 2).sum(1) / (2 * 6.0**2)) - 1.0
        data[tuple(ijk.T) + (k,)] = z
    return nib.Nifti1Image(data, AFFINE)


def _beta():
    _, xyz = _grid()
    g = np.maximum(_maps().get_fdata().reshape(-1, 3).T, 0) ** 2
    beta = g / g.sum(1, keepdims=True)
    return np.vstack([beta, np.full(len(xyz), 1.0 / len(xyz))]), xyz


def _studyset(n_studies=60, n_peaks=25, seed=1, extra=None):
    """Simulate analyses whose peaks follow the author-topic model with TRUE_THETA."""
    rng = np.random.default_rng(seed)
    beta, xyz = _beta()
    data = {}
    for s in range(n_studies):
        contrasts = {}
        for c in range(2):
            label = "a" if (s + c) % 2 == 0 else "b"
            visual = s % 2 == 0
            authors = [label] + (["visual"] if visual else [])
            vox = []
            for _ in range(n_peaks):
                k = rng.choice(4, p=TRUE_THETA[authors[rng.integers(len(authors))]])
                vox.append(rng.choice(len(xyz), p=beta[k] / beta[k].sum()))
            pts = xyz[vox]
            contrasts[f"c{c}"] = {
                "coords": {"space": "MNI", "x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2]},
                "labels": {
                    "cons__a": float(label == "a"),
                    "cons__b": float(label == "b"),
                    "mod__visual": float(visual),
                },
            }
        data[f"s{s}"] = {"contrasts": contrasts}
    for key, value in (extra or {}).items():
        data[key] = value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return Studyset.from_dataset(Dataset(data, mask=nib.Nifti1Image(np.ones(SHAPE), AFFINE)))


@pytest.fixture(scope="module")
def simulated():
    """Return a simulated studyset and a model fitted and bootstrapped on it."""
    studyset = _studyset()
    model = AuthorTopicModel(
        _maps(),
        map_labels=["map_1", "map_2", "map_3"],
        feature_group="cons",
        nuisance=["mod__visual"],
    )
    model.fit(studyset)
    model.bootstrap(n_boot=20, random_state=0)
    return studyset, model


def test_recovers_profiles(simulated):
    """Fitted profiles are close to the generating ones."""
    _, model = simulated
    truth = np.array([TRUE_THETA["a"], TRUE_THETA["b"], TRUE_THETA["visual"]])
    fitted = model.theta_.loc[["a", "b", "mod__visual"]].to_numpy()
    assert np.abs(fitted - truth).max() < 0.1
    assert list(model.theta_.columns) == ["map_1", "map_2", "map_3", "flat"]
    np.testing.assert_allclose(model.theta_.sum(axis=1), 1.0)


def test_recovers_enrichment(simulated):
    """Enrichment equals P(k | c) / P(k) with P(k) the count-weighted mean of the labels."""
    _, model = simulated
    enr = model.enrichment()
    assert list(enr.index) == ["a", "b"]
    p = np.array([TRUE_THETA[x][:3] for x in "ab"])
    p /= p.sum(1, keepdims=True)
    expected = p / p.mean(0)  # a and b carry equal numbers of peaks
    np.testing.assert_allclose(enr.to_numpy(), expected, atol=0.1)
    assert enr.loc["a", "map_1"] > 1.5 and enr.loc["b", "map_1"] < 1


def test_assignments(simulated):
    """Each label is firmly assigned to its own map and to no other."""
    _, model = simulated
    tab = model.assignments().set_index(["label", "map"])
    assigned = set(tab.index[tab["assigned"]])
    assert assigned == {("a", "map_1"), ("b", "map_2")}
    # The true enrichment of a in map_1 is 1.89, so the assignment is not firm at 2.
    assert not tab["firm"].any()
    loose = model.assignments(firm_lower=1.5).set_index(["label", "map"])
    assert set(loose.index[loose["firm"]]) == assigned
    assert (tab["lower"] <= tab["enrichment"]).all() and (tab["enrichment"] <= tab["upper"]).all()
    assert tab.loc[("a", "map_1"), "n_studies"] == 60
    np.testing.assert_allclose(tab.groupby("map")["p_label_given_map"].sum(), 1.0)
    # Firm assignments are a subset of assignments, whatever the threshold.
    assert model.assignments(firm_lower=0)["firm"].equals(tab["assigned"].reset_index(drop=True))
    # P(label | map) is the label's share of all reference peaks in the map.
    only_a = model.assignments(labels=["a"]).set_index("map")["p_label_given_map"]
    n = model.counts_.loc[["a", "b"], ["map_1", "map_2", "map_3"]]
    np.testing.assert_allclose(only_a, n.loc["a"] / n.sum())
    assert model.bootstrap_theta_.shape == (20, 3, 4)


def test_loglik_matches_direct_computation(simulated):
    """The reported log-likelihood is the study-weighted sum of log P(peak | analysis)."""
    studyset, model = simulated
    beta = model.beta_
    theta = model.theta_
    xyz = studyset.coordinates
    _, grid = _beta()
    index = {tuple(v): i for i, v in enumerate(np.round(grid, 3))}
    ll = 0.0
    for aid, frame in xyz.groupby("id"):
        vox = [index[tuple(np.round(v, 3))] for v in frame[["x", "y", "z"]].to_numpy()]
        authors = model.analysis_authors_[aid]
        p = (theta.loc[authors].to_numpy() @ beta[:, vox]).mean(0)
        ll += 0.5 * np.log(p).sum()  # every study has two analyses
    assert model.loglik_ == pytest.approx(ll, rel=1e-10)


def test_fixed_point(simulated):
    """The solution satisfies the MAP update; refitting from it stops at once."""
    studyset, model = simulated
    again = AuthorTopicModel(
        _maps(), feature_group="cons", nuisance=["mod__visual"], min_iter=0, max_iter=5
    ).fit(studyset, theta_init=model.theta_.to_numpy())
    np.testing.assert_allclose(again.theta_.to_numpy(), model.theta_.to_numpy(), atol=1e-4)


def test_theta_stopping_rule(simulated, caplog):
    """The profile criterion stops EM within about theta_tol of the converged profiles."""
    studyset, model = simulated
    kw = dict(feature_group="cons", nuisance=["mod__visual"])
    with caplog.at_level("WARNING", logger="nimare.annotate.author_topic"):
        ref = AuthorTopicModel(_maps(), tol=0, max_iter=2000, **kw).fit(studyset)
    assert not ref.converged_ and ref.n_iter_ == 2000 and "max_iter" in caplog.text
    assert model.converged_
    gap, iters = {}, {}
    for theta_tol in (1e-6, 1e-8):
        fit = AuthorTopicModel(_maps(), tol=None, theta_tol=theta_tol, **kw).fit(studyset)
        assert fit.converged_ and fit.n_iter_ > model.n_iter_
        iters[theta_tol] = fit.n_iter_
        gap[theta_tol] = np.abs(fit.theta_.to_numpy() - ref.theta_.to_numpy()).max()
        assert gap[theta_tol] < 10 * theta_tol
    assert np.abs(model.theta_.to_numpy() - ref.theta_.to_numpy()).max() > gap[1e-6]
    # With both criteria set, EM runs until both hold.
    both = AuthorTopicModel(_maps(), theta_tol=1e-8, **kw).fit(studyset)
    assert both.n_iter_ == max(model.n_iter_, iters[1e-8])


def test_map_update_and_min_iter(simulated):
    """At convergence theta is the normalized counts plus prior plus alpha; min_iter is honored."""
    studyset, model = simulated
    kw = dict(feature_group="cons", nuisance=["mod__visual"])
    fit = AuthorTopicModel(_maps(), alpha=0.5, tol=None, theta_tol=1e-10, **kw).fit(studyset)
    n = fit.counts_.to_numpy()
    expected = n + 0.5 + fit.s * fit._prior(n, fit.s)
    expected /= expected.sum(1, keepdims=True)
    np.testing.assert_allclose(fit.theta_.to_numpy(), expected, atol=1e-8)
    late = AuthorTopicModel(_maps(), min_iter=model.n_iter_ + 20, **kw).fit(studyset)
    assert late.n_iter_ == model.n_iter_ + 21


def test_bootstrap_resamples_studies_from_the_fit(simulated, monkeypatch):
    """Each refit starts at the solution and weights analyses by their study's draw count."""
    _, model = simulated
    assert model.bootstrap_converged_.shape == (20,) and model.bootstrap_converged_.all()
    assert model.bootstrap_theta_.std(axis=0).max() > 1e-3  # the replicates differ
    saved = model.bootstrap_theta_, model.bootstrap_converged_
    calls, em = [], model._em
    monkeypatch.setattr(model, "_em", lambda t, w, m: calls.append((t, w)) or em(t, w, m))
    try:
        model.bootstrap(n_boot=3, max_iter=1, random_state=0)
        assert np.abs(model.bootstrap_theta_ - model.theta_.to_numpy()).max() < 0.1
    finally:
        model.bootstrap_theta_, model.bootstrap_converged_ = saved
    studies, inv = np.unique(model._study, return_inverse=True)
    rng = np.random.default_rng(0)
    for theta0, weights in calls:
        draws = rng.multinomial(len(studies), np.full(len(studies), 1.0 / len(studies)))
        np.testing.assert_array_equal(theta0, model.theta_.to_numpy())
        np.testing.assert_array_equal(weights, model._weights * draws[inv])


def test_enrichment_weights_reference_by_counts():
    """P(k) weights each reference label by its expected peaks."""
    studyset = _studyset(n_studies=20)
    ids = studyset.annotations_df["id"]
    weights = dict(zip(ids, np.random.default_rng(3).uniform(0.1, 3.0, len(ids))))
    model = AuthorTopicModel(
        _maps(), feature_group="cons", nuisance=["mod__visual"], weighting=weights
    ).fit(studyset)
    theta = model.theta_.loc[["a", "b"]].to_numpy()[:, :3]
    p = theta / theta.sum(1, keepdims=True)
    w = model.counts_.loc[["a", "b"]].sum(axis=1).to_numpy()
    assert abs(w[0] - w[1]) > 0.05 * w.sum()
    np.testing.assert_allclose(model.enrichment().to_numpy(), p / (w @ p / w.sum()))


def test_hierarchy_pulls_sparse_label_toward_its_parent():
    """A label with one analysis borrows its parent's profile, which pools its siblings."""
    rng = np.random.default_rng(0)
    beta, xyz = _beta()
    vox = rng.choice(len(xyz), 5, p=beta[0] / beta[0].sum())  # map_1 peaks
    sparse = {
        "sparse": {
            "contrasts": {
                "c0": {
                    "coords": {
                        "space": "MNI",
                        "x": xyz[vox, 0],
                        "y": xyz[vox, 1],
                        "z": xyz[vox, 2],
                    },
                    "labels": {"cons__a": 0.0, "cons__b": 0.0, "cons__child": 1.0},
                }
            }
        }
    }
    studyset = _studyset(n_studies=30, extra=sparse)
    kw = dict(feature_group="cons", nuisance=["mod__visual"], s=30.0)
    flat = AuthorTopicModel(_maps(), **kw).fit(studyset)
    hier = AuthorTopicModel(_maps(), hierarchy={"child": ["parent"], "b": ["parent"]}, **kw)
    hier.fit(studyset)
    assert "parent" in hier.theta_.index and "parent" not in flat.theta_.index
    assert hier.authors_.loc["parent", "n_studies"] == 0  # direct labels only
    # b is the parent's only labeled descendant with many peaks: child moves toward map 2.
    assert hier.theta_.loc["child", "component_2"] > flat.theta_.loc["child", "component_2"] + 0.1
    # The parent has no peaks of its own; its profile is its prior.
    assert hier.counts_.loc["parent"].sum() == 0


def test_nuisance_gates_and_unlabeled():
    """Gated nuisance authors are dropped through the hierarchy; label-free analyses share one."""
    extra = {
        "x": {
            "contrasts": {
                "c0": {
                    "coords": {"space": "MNI", "x": [0.0], "y": [2.0], "z": [2.0]},
                    "labels": {"cons__a": 0.0, "cons__b": 0.0, "mod__visual": 1.0},
                }
            }
        }
    }
    studyset = _studyset(n_studies=4, n_peaks=3, extra=extra)
    model = AuthorTopicModel(
        _maps(),
        feature_group="cons",
        nuisance=["mod__visual"],
        nuisance_gates={"mod__visual": ["vision"]},
        hierarchy={"a": ["vision"]},
        reference_exclude=["b"],
        max_iter=3,
        min_iter=0,
    ).fit(studyset)
    authors = model.analysis_authors_
    assert authors["s0-c0"] == ["a"]  # visual gated by a's parent
    assert authors["s0-c1"] == ["b", "mod__visual"]
    assert authors["x-c0"] == ["unlabeled", "mod__visual"]
    kinds = model.authors_["kind"].to_dict()
    assert kinds == {
        "a": "label",
        "b": "label",
        "vision": "label",
        "mod__visual": "nuisance",
        "unlabeled": "other",
    }
    assert model.authors_["in_reference"].to_dict() == {
        "a": True,
        "b": False,
        "vision": True,
        "mod__visual": False,
        "unlabeled": False,
    }
    assert list(model.enrichment().index) == ["a"]


def test_study_weights_and_array_maps(simulated):
    """Maps can be given as masked arrays; weights default to 1 / analyses per study."""
    studyset, model = simulated
    values = studyset.masker.transform(_maps())
    other = AuthorTopicModel(values, feature_group="cons", nuisance=["mod__visual"])
    other.fit(studyset)
    np.testing.assert_allclose(other.theta_.to_numpy(), model.theta_.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(model._weights, 0.5)
    unweighted = AuthorTopicModel(
        values, feature_group="cons", nuisance=["mod__visual"], weighting=None
    ).fit(studyset)
    assert unweighted.loglik_ == pytest.approx(2 * model.loglik_, rel=0.01)


def test_errors(simulated):
    """Invalid inputs raise informative errors."""
    studyset, _ = simulated
    with pytest.raises(ValueError, match="transform"):
        AuthorTopicModel(_maps(), transform="square")
    with pytest.raises(ValueError, match="voxels"):
        AuthorTopicModel(np.ones((2, 7)), feature_group="cons").fit(studyset)
    with pytest.raises(ValueError, match="No label columns"):
        AuthorTopicModel(_maps(), feature_group="nothing").fit(studyset)
    model = AuthorTopicModel(_maps(), feature_group="cons").fit(studyset)
    with pytest.raises(ValueError, match="bootstrap"):
        model.assignments()
    with pytest.raises(KeyError, match="typo"):
        model.enrichment(labels=["a", "typo"])
    with pytest.raises(ValueError, match="theta_init"):
        model.fit(studyset, theta_init=np.ones((1, 1)))
    with pytest.raises(ValueError, match="tol"):
        AuthorTopicModel(_maps(), tol=None)
    with pytest.raises(ValueError, match="cycle"):
        AuthorTopicModel(_maps(), feature_group="cons", hierarchy={"a": ["p"], "p": ["a"]}).fit(
            studyset
        )
    with pytest.raises(ValueError, match="mod__audio"):
        AuthorTopicModel(_maps(), feature_group="cons", nuisance_gates={"mod__audio": ["a"]}).fit(
            studyset
        )
    model.fit(studyset)
    negative = model.theta_.to_numpy().copy()
    negative[0, 0] = -1e-3  # rows still sum to more than zero
    with pytest.raises(ValueError, match="theta_init"):
        model.fit(studyset, theta_init=negative)
    # A failed refit leaves no results from the earlier fit behind.
    assert not hasattr(model, "theta_") and not hasattr(model, "bootstrap_theta_")
    with pytest.raises(ValueError, match="map_labels"):
        AuthorTopicModel(_maps(), map_labels=["m", "m", "flat"], feature_group="cons").fit(
            studyset
        )
    with pytest.raises(ValueError, match="map_labels"):
        AuthorTopicModel(_maps(), map_labels=["m", "n", "flat"], feature_group="cons").fit(
            studyset
        )
    ids = studyset.annotations_df["id"]
    with pytest.raises(ValueError, match="non-negative"):
        bad = dict.fromkeys(ids, -1.0)
        AuthorTopicModel(_maps(), feature_group="cons", weighting=bad).fit(studyset)
    with pytest.raises(ValueError, match="P\\(map\\)"):
        AuthorTopicModel(_maps(), feature_group="cons", reference_exclude=["a", "b"]).fit(
            studyset
        ).enrichment(labels=["a"])
    labels_masker = NiftiLabelsMasker(nib.Nifti1Image(np.ones(SHAPE, "int8"), AFFINE)).fit()
    with pytest.raises(ValueError, match="voxelwise"):
        AuthorTopicModel(_maps(), masker=labels_masker, feature_group="cons").fit(studyset)


def test_annotation_checks(simulated, caplog):
    """Reserved and string labels, unknown gates, and masker preprocessing are handled."""
    studyset, model = simulated

    def one(labels):
        coords = {"space": "MNI", "x": [0.0], "y": [2.0], "z": [2.0]}
        return {"x": {"contrasts": {"c0": {"coords": coords, "labels": labels}}}}

    reserved = _studyset(n_studies=4, n_peaks=3, extra=one({"cons__unlabeled": 1.0}))
    with pytest.raises(ValueError, match="reserved"):
        AuthorTopicModel(_maps(), feature_group="cons").fit(reserved)
    text = _studyset(n_studies=4, n_peaks=3, extra=one({"cons__note": "see text"}))
    fitted = AuthorTopicModel(_maps(), feature_group="cons", max_iter=2).fit(text)
    assert "note" not in fitted.authors_.index  # string columns are skipped by default
    with pytest.raises(ValueError, match="numeric"):
        AuthorTopicModel(_maps(), feature_group="cons", features=["a", "note"]).fit(text)
    with caplog.at_level("WARNING", logger="nimare.annotate.author_topic"):
        AuthorTopicModel(
            _maps(),
            feature_group="cons",
            nuisance=["mod__visual"],
            nuisance_gates={"mod__visual": ["vison"]},
            max_iter=2,
        ).fit(studyset)
    assert "vison" in caplog.text
    # Only the masker's mask is used: its preprocessing does not change the maps.
    standardizing = NiftiMasker(studyset.masker.mask_img_, standardize="zscore_sample").fit()
    other = AuthorTopicModel(_maps(), masker=standardizing, feature_group="cons", max_iter=2)
    other.fit(studyset)
    np.testing.assert_array_equal(other.beta_, model.beta_)


def test_torch_estep_matches_numpy(simulated):
    """The torch E-step gives the numpy solution to float32 precision."""
    pytest.importorskip("torch")
    studyset, model = simulated
    other = AuthorTopicModel(
        _maps(),
        map_labels=["map_1", "map_2", "map_3"],
        feature_group="cons",
        nuisance=["mod__visual"],
        device="cpu",
        chunk_size=300,
    ).fit(studyset)
    assert isinstance(other._engine, _TorchEStep) and len(other._engine.chunks) > 1
    np.testing.assert_allclose(other.theta_.to_numpy(), model.theta_.to_numpy(), atol=1e-4)
    assert other.loglik_ == pytest.approx(model.loglik_, rel=1e-5)


def test_backoff_prior_known_values():
    """Pooled counts split across multiple parents; profiles back off to the label mixture."""
    from nimare.annotate.author_topic import _BackoffPrior

    # 0: A (parent R), 1: C (parents R and Q), 2: R, 3: Q
    prior = _BackoffPrior([[2], [2, 3], [], []], [True] * 4, base_pseudocount=0.0)
    n = np.array([[3.0, 1.0], [2.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    got = prior(n, 2.0)
    bar_r = np.array([17, 4]) / 21  # ([4, 1] + 2 * [5/6, 1/6]) / 7
    bar_q = np.array([8, 1]) / 9  # ([1, 0] + 2 * [5/6, 1/6]) / 3
    np.testing.assert_allclose(got[0], bar_r)
    np.testing.assert_allclose(got[1], (bar_r + bar_q) / 2)
    np.testing.assert_allclose(got[2], [5 / 6, 1 / 6])
    np.testing.assert_allclose(got[3], [5 / 6, 1 / 6])
    # Roots back off to the reference-label mixture; other authors to the mixture of all.
    prior = _BackoffPrior([[], []], [True, False], base_pseudocount=0.0)
    got = prior(np.array([[3.0, 1.0], [0.0, 4.0]]), 2.0)
    np.testing.assert_allclose(got, [[0.75, 0.25], [0.375, 0.625]])
