"""Test nimare.decode.continuous.

Tests for nimare.decode.continuous.gclda_decode_map are in test_annotate_gclda.
"""

import os

import numpy as np
import pandas as pd
import pytest

from nimare.decode import continuous
from nimare.meta import ale, kernel, mkda
from nimare.nimads import Studyset


def _assert_transform_shares_fitted_state(decoder, fitted_results, table_name):
    """Check that transform did not deep-copy the fitted decoder or its maps.

    A fitted decoder can hold the whole database; copying it on every transform
    doubled peak memory on Neurosynth-sized data.
    """
    assert decoder.results_ is not fitted_results
    assert decoder.results_.estimator is fitted_results.estimator
    assert decoder.results_.maps is fitted_results.maps
    assert table_name in decoder.results_.tables
    assert table_name not in fitted_results.tables


def test_CorrelationDecoder_transform_does_not_copy_fitted_state(testdata_laird):
    """CorrelationDecoder.transform shares the fitted state and leaves old results alone."""
    features = testdata_laird.get_labels(ids=testdata_laird.ids[0])[:2]
    img = mkda.KDA(null_method="approximate").fit(testdata_laird).get_map("stat")

    decoder = continuous.CorrelationDecoder(features=features)
    decoder.fit(testdata_laird)
    fitted_results = decoder.results_
    decoder.transform(img)

    _assert_transform_shares_fitted_state(decoder, fitted_results, "correlation")


def test_CorrelationDecoder_smoke(testdata_laird, tmp_path_factory):
    """Smoke test for continuous.CorrelationDecoder."""
    testdata_laird = testdata_laird.copy()
    features = testdata_laird.get_labels(ids=testdata_laird.ids[0])[:5]

    # Make an image to decode
    meta = mkda.KDA(null_method="approximate")
    res = meta.fit(testdata_laird)
    img = res.get_map("stat")

    # Test: train decoder with Dataset object
    decoder = continuous.CorrelationDecoder(features=features)
    decoder.fit(testdata_laird)
    decoded_df = decoder.transform(img)

    assert isinstance(decoded_df, pd.DataFrame)

    # Get features and images to compare with other methods
    features = list(decoder.results_.maps.keys())
    images = np.array(list(decoder.results_.maps.values()))

    # Save images to disk to test load_imgs method
    tmpdir = tmp_path_factory.mktemp("test_CorrelationDecoder")
    decoder.results_.save_maps(tmpdir)

    # Test: load pregenerated maps using a dictionary of feature names and paths
    img_dict = {feature: os.path.join(tmpdir, f"{feature}.nii.gz") for feature in features}
    decoder2 = continuous.CorrelationDecoder()
    decoder2.load_imgs(img_dict, mask=testdata_laird.masker)
    decoded2_df = decoder2.transform(img)

    features2 = list(decoder2.results_.maps.keys())
    images2 = np.array(list(decoder2.results_.maps.values()))

    assert isinstance(decoded2_df, pd.DataFrame)
    assert np.array_equal(features, features2)
    assert np.allclose(images, images2, rtol=1e-2, atol=1e-2)
    assert decoded_df.equals(decoded2_df)

    # Test: load pregenerated maps from a directory
    decoder3 = continuous.CorrelationDecoder()
    decoder3.load_imgs(tmpdir.as_posix(), mask=testdata_laird.masker)
    decoded3_df = decoder3.transform(img)

    features3 = list(decoder3.results_.maps.keys())
    images3 = np.array(list(decoder3.results_.maps.values()))

    assert isinstance(decoded3_df, pd.DataFrame)
    assert np.array_equal(features, features3)
    assert np.allclose(images, images3, rtol=1e-2, atol=1e-2)
    assert decoded_df.equals(decoded3_df)

    # Test: passing a dataset to load_imgs
    decoder4 = continuous.CorrelationDecoder()
    with pytest.raises(ValueError):
        decoder4.load_imgs(testdata_laird, mask=testdata_laird.masker)

    # Test: try loading pregenerated maps without a masker
    decoder5 = continuous.CorrelationDecoder()
    with pytest.raises(ValueError):
        decoder5.load_imgs(img_dict)

    # Test: try transforming an image without fitting the decoder
    decoder6 = continuous.CorrelationDecoder()
    with pytest.raises(AttributeError):
        decoder6.transform(img)


def test_CorrelationDecoder_pairwise_skips_features_without_comparison_set(testdata_laird, caplog):
    """Pairwise decoders should skip features without a valid non-feature group."""
    testdata_laird = testdata_laird.copy()
    testdata_laird.annotations = testdata_laird.annotations.copy()
    testdata_laird.annotations["all_valid"] = 1.0

    n_ids = len(testdata_laird.ids)
    candidate_features = [
        col
        for col in testdata_laird.annotations.columns
        if col not in ("id", "study_id", "contrast_id", "all_valid")
    ]
    retained_feature = next(
        feature
        for feature in candidate_features
        if 0 < (testdata_laird.annotations[feature] > 0.001).sum() < n_ids
    )

    decoder = continuous.CorrelationDecoder(
        features=["all_valid", retained_feature],
        meta_estimator=mkda.MKDAChi2(),
        n_cores=1,
    )
    with caplog.at_level("INFO", logger="nimare.decode.continuous"):
        decoder.fit(testdata_laird)

    assert "all_valid" not in decoder.results_.maps
    assert retained_feature in decoder.results_.maps
    assert "Skipping 1 features without both selected and unselected studies: all_valid" in (
        caplog.text
    )


def test_CorrelationDecoder_pairwise_uses_precomputed_ma_maps_without_changing_maps(
    testdata_laird,
):
    """Automatic decoder MA-map precomputation should preserve feature maps."""
    testdata_laird = testdata_laird.copy()
    features = testdata_laird.get_labels(ids=testdata_laird.ids[0])[:3]

    decoder = continuous.CorrelationDecoder(
        features=features,
        meta_estimator=mkda.MKDAChi2(generate_description=False),
        n_cores=1,
    )
    decoder.fit(testdata_laird)

    assert decoder.results_.maps.keys() == set(features)
    assert decoder._precomputed_ma_maps_ is not None

    for feature in features:
        feature_ids = testdata_laird.get_studies_by_label(labels=[feature], label_threshold=0.001)
        feature_ids = sorted(list(set(feature_ids).intersection(decoder.inputs_["id"])))
        nonfeature_ids = sorted(list(set(decoder.inputs_["id"]) - set(feature_ids)))
        feature_dset = testdata_laird.slice(feature_ids)
        nonfeature_dset = testdata_laird.slice(nonfeature_ids)
        expected = (
            mkda.MKDAChi2(generate_description=False)
            .fit(feature_dset, nonfeature_dset)
            .get_map("z_desc-association", return_type="array")
        )
        assert np.array_equal(decoder.results_.maps[feature], expected)


def test_CorrelationDecoder_single_group_cbma_skips_pairwise_fastpath(testdata_laird):
    """Single-dataset CBMA estimators should not use the pairwise MA-map fast path."""
    testdata_laird = testdata_laird.copy()
    features = testdata_laird.get_labels(ids=testdata_laird.ids[0])[:3]

    decoder = continuous.CorrelationDecoder(
        features=features,
        meta_estimator=ale.ALE(
            null_method="approximate",
            generate_description=False,
            kernel__sample_size=20,
        ),
        target_image="stat",
        n_cores=1,
    )
    decoder.fit(testdata_laird)

    assert decoder._precomputed_ma_maps_ is None

    for feature in features:
        feature_ids = testdata_laird.get_studies_by_label(labels=[feature], label_threshold=0.001)
        feature_ids = sorted(list(set(feature_ids).intersection(decoder.inputs_["id"])))
        expected = (
            ale.ALE(
                null_method="approximate",
                generate_description=False,
                kernel__sample_size=20,
            )
            .fit(testdata_laird.slice(feature_ids))
            .get_map("stat", return_type="array")
        )
        assert np.allclose(decoder.results_.maps[feature], expected)


def test_CorrelationDistributionDecoder_smoke(testdata_laird, tmp_path_factory):
    """Smoke test for continuous.CorrelationDistributionDecoder."""
    tmpdir = tmp_path_factory.mktemp("test_CorrelationDistributionDecoder")

    testdata_laird = testdata_laird.copy()
    dset = testdata_laird.copy()
    features = testdata_laird.get_labels(ids=testdata_laird.ids[0])[:5]

    decoder = continuous.CorrelationDistributionDecoder(features=features)

    # No images of the requested type
    with pytest.raises(ValueError):
        decoder.fit(testdata_laird)

    # Let's add the path
    testdata_laird.update_path(tmpdir)

    # Then let's make some images to decode
    kern = kernel.MKDAKernel(r=10, value=1)
    kern._infer_names()  # Determine MA map filenames

    imgs = kern.transform(testdata_laird, return_type="image")
    for i_img, img in enumerate(imgs):
        id_ = testdata_laird.ids[i_img]
        out_file = os.path.join(testdata_laird.basepath, kern.filename_pattern.format(id=id_))

        # Add file names to dset.images DataFrame
        img.to_filename(out_file)
        dset.images.loc[testdata_laird.images["id"] == id_, kern.image_type] = out_file

    # And now we have images we can use for decoding!
    decoder = continuous.CorrelationDistributionDecoder(
        features=features,
        target_image=kern.image_type,
    )
    decoder.fit(dset)

    # Make an image to decode
    meta = mkda.KDA(null_method="approximate")
    res = meta.fit(testdata_laird)
    img = res.get_map("stat")
    fitted_results = decoder.results_
    decoded_df = decoder.transform(img)

    assert isinstance(decoded_df, pd.DataFrame)
    _assert_transform_shares_fitted_state(decoder, fitted_results, "correlation")

    # Test: try transforming an image without fitting the decoder
    decoder2 = decoder = continuous.CorrelationDistributionDecoder()
    with pytest.raises(AttributeError):
        decoder2.transform(img)


def test_CorrelationDistributionDecoder_target_image_is_per_instance(testdata_ibma):
    """Creating a second decoder leaves the images the first one decodes with unchanged."""
    studyset = Studyset.from_dataset(testdata_ibma)
    studyset = studyset.with_annotation(
        "test", ["feature"], np.ones((len(studyset.ids), 1)), note_key_types={"feature": "number"}
    )

    t_decoder = continuous.CorrelationDistributionDecoder(target_image="t")
    beta_decoder = continuous.CorrelationDistributionDecoder(target_image="beta")

    for decoder, target_image in ((t_decoder, "t"), (beta_decoder, "beta")):
        decoder.fit(studyset)

        images = testdata_ibma.images[target_image].dropna()
        expected = np.vstack([testdata_ibma.masker.transform(image) for image in images])
        np.testing.assert_allclose(decoder.results_.maps["feature"], expected, rtol=1e-6)
