# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Tests for the vendored XCP-D NiftiParcellate."""

import pytest

pytest.importorskip('nilearn')

import nibabel as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bdt.interfaces.connectivity import NiftiParcellate  # noqa: E402


def _fixture(tmp_path):
    """Two parcels of 256 voxels; the mask covers 192 of parcel 1 and 64 of parcel 2.

    Expected coverage is therefore 192/256 = 0.75 and 64/256 = 0.25.  NaNs are
    placed in the *data* to prove coverage does not depend on it.
    """
    aff = np.eye(4)
    shape = (8, 8, 8)
    atlas = np.zeros(shape, 'int16')
    atlas[0:4, :, :] = 1
    atlas[4:8, :, :] = 2
    mask = np.zeros(shape, 'uint8')
    mask[0:3, :, :] = 1
    mask[4:8, 0:2, :] = 1
    rng = np.random.default_rng(0)
    data = (rng.random(shape + (4,)) * 10).astype('float32')
    data[3, :, :, :] = np.nan

    nb.Nifti1Image(atlas, aff).to_filename(tmp_path / 'atlas.nii.gz')
    nb.Nifti1Image(mask, aff).to_filename(tmp_path / 'mask.nii.gz')
    nb.Nifti1Image(data, aff).to_filename(tmp_path / 'data.nii.gz')
    pd.DataFrame({'index': [1, 2], 'name': ['A', 'B']}).to_csv(
        tmp_path / 'labels.tsv', sep='\t', index=False
    )
    return tmp_path


@pytest.mark.filterwarnings('ignore:Non-finite values detected\\. :UserWarning')
def test_coverage_is_mask_over_atlas(tmp_path, monkeypatch):
    """Coverage is |parcel n mask| / |parcel|, computed from the atlas alone.

    Regression: the binarized atlas was built as uint8, for which nilearn 0.14.0's
    ``strategy='sum'`` returns 0 -- the denominator was zero, coverage came out inf,
    and ``inf < min_coverage`` is False so no parcel was ever NaN-masked.

    The fixture deliberately injects NaN into the data volume (not the atlas) to
    prove that coverage is computed independently of the data; nilearn's expected
    "Non-finite values detected" UserWarning is the harmless consequence of that.
    """
    _fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    res = NiftiParcellate(
        filtered_file=str(tmp_path / 'data.nii.gz'),
        mask=str(tmp_path / 'mask.nii.gz'),
        atlas=str(tmp_path / 'atlas.nii.gz'),
        atlas_labels=str(tmp_path / 'labels.tsv'),
        min_coverage=0.5,
    ).run()

    coverage = pd.read_table(res.outputs.coverage, index_col='Node')['coverage']
    assert np.isfinite(coverage).all(), f'non-finite coverage: {coverage.to_dict()}'
    assert coverage['A'] == pytest.approx(0.75)
    assert coverage['B'] == pytest.approx(0.25)


@pytest.mark.filterwarnings('ignore:Non-finite values detected\\. :UserWarning')
def test_parcels_below_min_coverage_are_nan(tmp_path, monkeypatch):
    """Parcel B (0.25 coverage) is NaN-masked at min_coverage=0.5; A (0.75) is kept.

    The fixture deliberately injects NaN into the data volume, so nilearn's
    "Non-finite values detected" UserWarning is an expected, harmless side effect.
    """
    _fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    res = NiftiParcellate(
        filtered_file=str(tmp_path / 'data.nii.gz'),
        mask=str(tmp_path / 'mask.nii.gz'),
        atlas=str(tmp_path / 'atlas.nii.gz'),
        atlas_labels=str(tmp_path / 'labels.tsv'),
        min_coverage=0.5,
    ).run()

    ts = pd.read_table(res.outputs.timeseries)
    assert list(ts.columns) == ['A', 'B']
    assert ts['B'].isna().all(), 'B is below min_coverage and must be NaN'
    assert ts['A'].notna().all(), 'A is above min_coverage and must be retained'


def _write_case(tmp_path, atlas, mask, labels):
    """Write an atlas, a mask, a constant-per-voxel image and a labels table."""
    aff = np.eye(4)
    data = np.zeros(atlas.shape + (2,), 'float32')
    # each voxel holds its own atlas value, so a parcel's mean identifies the parcel
    data[..., 0] = atlas
    data[..., 1] = atlas
    nb.Nifti1Image(atlas, aff).to_filename(tmp_path / 'atlas.nii.gz')
    nb.Nifti1Image(mask, aff).to_filename(tmp_path / 'mask.nii.gz')
    nb.Nifti1Image(data, aff).to_filename(tmp_path / 'data.nii.gz')
    pd.DataFrame(labels).to_csv(tmp_path / 'labels.tsv', sep='\t', index=False)
    return NiftiParcellate(
        filtered_file=str(tmp_path / 'data.nii.gz'),
        mask=str(tmp_path / 'mask.nii.gz'),
        atlas=str(tmp_path / 'atlas.nii.gz'),
        atlas_labels=str(tmp_path / 'labels.tsv'),
        min_coverage=0.5,
    )


def test_unlabeled_atlas_values_do_not_shift_columns(tmp_path):
    """A value missing from the labels file must not take a labeled parcel's column.

    Regression (ported from XCP-D #1658): the image holds values 1, 3 and 9, and the
    labels file lists 1, 2 and 3. The counts match (three each), so columns used to be
    assigned by position: parcel 3's data landed under "B" and the unlabeled 9 under "C".
    """
    shape = (9, 2, 2)
    atlas = np.zeros(shape, 'int16')
    atlas[0:3] = 1
    atlas[3:6] = 3
    atlas[6:9] = 9
    interface = _write_case(
        tmp_path,
        atlas,
        np.ones(shape, 'uint8'),
        {'index': [1, 2, 3], 'name': ['A', 'B', 'C']},
    )
    res = interface.run()

    timeseries = pd.read_table(res.outputs.timeseries)
    assert list(timeseries.columns) == ['A', 'B', 'C']
    assert timeseries['A'].tolist() == pytest.approx([1, 1])
    assert timeseries['B'].isna().all()
    assert timeseries['C'].tolist() == pytest.approx([3, 3])

    coverage = pd.read_table(res.outputs.coverage, index_col='Node')['coverage']
    assert coverage.to_dict() == pytest.approx({'A': 1.0, 'B': 0.0, 'C': 1.0})


def test_single_parcel_atlas(tmp_path):
    """An atlas with one parcel (a single ROI) parcellates to one column."""
    shape = (4, 2, 2)
    atlas = np.zeros(shape, 'int16')
    atlas[0:2] = 1
    interface = _write_case(
        tmp_path,
        atlas,
        np.ones(shape, 'uint8'),
        {'index': [1], 'name': ['ROI']},
    )
    res = interface.run()

    timeseries = pd.read_table(res.outputs.timeseries)
    assert timeseries['ROI'].tolist() == pytest.approx([1, 1])
    coverage = pd.read_table(res.outputs.coverage, index_col='Node')['coverage']
    assert coverage['ROI'] == pytest.approx(1.0)


def test_parcel_exactly_at_min_coverage_is_kept(tmp_path):
    """Coverage equal to the threshold keeps the parcel, despite float32 rounding.

    Three of ten voxels are covered. The coverage is computed in float32, where 0.3
    is slightly below the float64 threshold, so a bare ``<`` dropped the parcel.
    """
    shape = (10, 1, 1)
    atlas = np.ones(shape, 'int16')
    mask = np.zeros(shape, 'uint8')
    mask[0:3] = 1
    interface = _write_case(tmp_path, atlas, mask, {'index': [1], 'name': ['ROI']})
    interface.inputs.min_coverage = 0.3
    res = interface.run()

    timeseries = pd.read_table(res.outputs.timeseries)
    assert timeseries['ROI'].tolist() == pytest.approx([1, 1])


def test_uncovered_parcel_is_nan_with_zero_min_coverage(tmp_path):
    """A parcel outside the mask is missing even when ``min_coverage`` is 0."""
    shape = (4, 2, 2)
    atlas = np.zeros(shape, 'int16')
    atlas[0:2] = 1
    atlas[2:4] = 2
    mask = np.zeros(shape, 'uint8')
    mask[0:2] = 1
    interface = _write_case(tmp_path, atlas, mask, {'index': [1, 2], 'name': ['A', 'B']})
    interface.inputs.min_coverage = 0
    res = interface.run()

    timeseries = pd.read_table(res.outputs.timeseries)
    assert timeseries['A'].tolist() == pytest.approx([1, 1])
    assert timeseries['B'].isna().all()
