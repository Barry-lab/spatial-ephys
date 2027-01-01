"""Tests for Bayesian population decoding."""

import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import poisson

from spatial_ephys.analysis.decoding import (
    decode_calc_bayes_post,
    decode_calc_peak,
    decode_calc_post,
    decode_get_spike_counts,
    decode_process_post,
)


def test_decode_calc_post_matches_poisson_pmf():
    # 1 cell, 2 spatial bins, rates 2Hz and 5Hz, t_bin=1s, 3 observed spikes
    rm = np.array([[[2.0], [5.0]]])  # (ny=1, nx=2, n_cells=1)
    obs = np.array([[3.0]])
    post = decode_calc_post(obs, rm, t_bin=1.0, normalise=False)
    expected = [poisson.pmf(3, 2.0), poisson.pmf(3, 5.0)]
    assert np.allclose(post.ravel(), expected, rtol=1e-6)


def test_decode_calc_post_normalises_to_one():
    rng = np.random.RandomState(0)
    rm = rng.uniform(0.5, 5.0, size=(5, 5, 3))
    obs = rng.poisson(2, size=(3, 4)).astype(float)
    post = decode_calc_post(obs, rm, t_bin=0.5, normalise=True)
    assert np.allclose(post.sum(axis=(0, 1)), 1.0)


def test_decode_calc_post_rejects_cell_mismatch():
    import pytest

    with pytest.raises(ValueError):
        decode_calc_post(np.ones((2, 5)), np.ones((3, 3, 3)), t_bin=0.5)


def test_decode_get_spike_counts_no_overlap():
    spikes = np.array([0, 0, 5, 5, 9, 15])
    counts, win_lim = decode_get_spike_counts(spikes, (0, 15), win_width=5)
    assert win_lim.tolist() == [[0, 4], [5, 9], [10, 14]]
    assert counts.tolist() == [2.0, 3.0, 0.0]


def test_decode_get_spike_counts_overlap_sums_correctly():
    spikes = np.array([2.0])  # single spike at possamp 2
    counts, win_lim = decode_get_spike_counts(spikes, (0, 9), win_width=4, win_overlap=0.5)
    # the spike at possamp 2 should be counted in every window whose [start,end] contains it
    contains_spike = (win_lim[:, 0] <= 2) & (2 <= win_lim[:, 1])
    assert np.array_equal(counts > 0, contains_spike)
    assert counts[contains_spike].tolist() == [1.0] * contains_spike.sum()


def test_decode_get_spike_counts_rejects_full_overlap():
    import pytest

    with pytest.raises(ValueError):
        decode_get_spike_counts(np.array([0.0]), (0, 10), win_width=4, win_overlap=1.0)


def test_decode_get_spike_counts_smoothing_preserves_total_mass():
    spikes = np.array([5.0, 5.0, 5.0])
    counts_raw, _ = decode_get_spike_counts(spikes, (0, 19), win_width=20, win_smooth=0.0)
    counts_smooth, _ = decode_get_spike_counts(spikes, (0, 19), win_width=20, win_smooth=1.5)
    # a single window spanning the whole range: smoothing shouldn't create or destroy spikes
    assert np.isclose(counts_raw[0], 3.0)
    assert np.isclose(counts_smooth[0], 3.0, atol=0.05)


def test_decode_recovers_position_from_clean_place_fields():
    """The definitive correctness check: clean (non-periodic) place fields with
    known ground truth should decode far better than chance. Real grid cells
    are used elsewhere in this suite (see test_decoding integration below) but
    are a poor standalone correctness check -- their periodicity makes
    absolute-position decoding genuinely ambiguous even with perfect code."""
    rng = np.random.RandomState(0)
    ny, nx, n_cells = 20, 20, 12
    yy, xx = np.mgrid[0:ny, 0:nx]
    centres = rng.uniform(2, ny - 3, size=(n_cells, 2))
    sigma = 2.5
    rate_maps = np.zeros((ny, nx, n_cells))
    for c in range(n_cells):
        cy, cx = centres[c]
        rate_maps[:, :, c] = (
            15.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)) + 0.2
        )

    t_bin = 0.5
    n_windows = 150
    true_bins = rng.randint(3, ny - 3, size=(n_windows, 2))
    obs_spk = np.zeros((n_cells, n_windows))
    for w in range(n_windows):
        r, c = true_bins[w]
        obs_spk[:, w] = rng.poisson(rate_maps[r, c, :] * t_bin)

    post = decode_calc_post(obs_spk, rate_maps, t_bin)
    dec_bins = np.zeros((n_windows, 2), dtype=int)
    for w in range(n_windows):
        flat = np.nanargmax(post[:, :, w].ravel(order="F"))
        dec_bins[w] = np.unravel_index(flat, (ny, nx), order="F")

    err_bins = np.sqrt(np.sum((dec_bins - true_bins) ** 2, axis=1))
    chance_level = np.sqrt(ny**2 + nx**2) / 3  # rough chance-level scale
    assert err_bins.mean() < chance_level / 2


def test_decode_calc_bayes_post_normalises_and_is_finite():
    rng = np.random.RandomState(1)
    ny, nx, n_cells, n_time = 10, 10, 3, 25
    rate_maps = rng.uniform(0.5, 5.0, size=(ny, nx, n_cells))
    dwell = rng.uniform(0.5, 2.0, size=(ny, nx))
    obs = rng.poisson(2, size=(n_cells, n_time)).astype(float)
    post = decode_calc_bayes_post(obs, rate_maps, dwell, t_bin=0.5)
    assert post.shape == (ny, nx, n_time)
    sums = np.nansum(post, axis=(0, 1))
    assert np.allclose(sums, 1.0, atol=1e-6)


def test_decode_process_post_zero_error_when_post_matches_true_bin():
    """If the posterior is a clean delta at the animal's true bin, decode
    error should be ~0."""

    class _FakeRecording:
        pass

    ny, nx, bin_px = 5, 5, 10.0
    n_pos = 200
    rec = _FakeRecording()
    # place the animal at a fixed known pixel location for every sample
    rec.xy = np.tile([2.5 * bin_px, 3.5 * bin_px], (n_pos, 1))

    win_lim = np.array([[0, 19], [20, 39]])
    post = np.zeros((ny, nx, 2))
    post[3, 2, :] = 1.0  # row=3 (y), col=2 (x) -> matches the fixed true location

    err, dec_xy, true_xy, ml_val = decode_process_post(post, rec, bin_px, win_lim)
    assert np.allclose(err, 0.0, atol=1e-9)
    assert np.allclose(ml_val, 1.0)


# --- decode_calc_post / decode_calc_peak: the fast version against the original ---


def _calc_post_by_the_book(obs_spk, rate_maps, t_bin, normalise=True):
    """decode_calcPost.m line by line (multiplying over cells). Slow; the reference."""
    expected = (rate_maps + np.finfo(float).eps) * t_bin
    working = expected[:, :, :, None] ** obs_spk[None, None] / gamma(obs_spk + 1)[None, None]
    post = np.prod(working * np.exp(-expected)[:, :, :, None], axis=2)
    return post / np.nansum(post, axis=(0, 1), keepdims=True) if normalise else post


def _example(n_time=600, n_cells=12, unvisited=True, seed=0):
    """Gaussian place fields in a non-square box, with silent bins (0 Hz) and unvisited ones."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[:14, :9]
    cy, cx = rng.uniform(0, 14, n_cells), rng.uniform(0, 9, n_cells)
    rate_maps = 15 * np.exp(-((yy[..., None] - cy) ** 2 + (xx[..., None] - cx) ** 2) / 8)
    rate_maps[rate_maps < 0.05] = 0
    obs_spk = rng.poisson(0.4, (n_cells, n_time)).astype(float)
    obs_spk[:, n_time // 2] = 0  # a window in which nothing fires
    if unvisited:
        rate_maps[:2, :3] = np.nan
    return obs_spk, rate_maps


@pytest.mark.parametrize("unvisited", [True, False])
@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("whole_spikes", [True, False])
def test_fast_posterior_equals_original(unvisited, normalise, whole_spikes):
    obs, rm = _example(unvisited=unvisited)
    if not whole_spikes:  # smoothed spike trains give fractional counts
        obs = obs * 0.73
    post = decode_calc_post(obs, rm, 0.2, normalise=normalise)
    assert post.shape == (14, 9, 600)
    # equal_nan: unvisited bins must be NaN in both, and nowhere else
    np.testing.assert_allclose(
        post, _calc_post_by_the_book(obs, rm, 0.2, normalise), rtol=1e-9, atol=1e-300
    )


def test_silent_cells_count():
    # Two places, two cells. Cell 0 fires equally in both, cell 1 only at place 1.
    rm = np.array([[[5.0, 0.0], [5.0, 10.0]]])
    post = decode_calc_post(np.array([[1.0], [0.0]]), rm, 0.2)
    # cell 1 said nothing: place 1 is less likely by exp(-10 Hz * 0.2 s)
    assert np.isclose(post[0, 1, 0] / post[0, 0, 0], np.exp(-2.0))


def test_windows_of_different_length():
    obs, rm = _example(n_time=300)
    t_bin = np.random.RandomState(1).uniform(0.04, 0.5, 300)
    post = decode_calc_post(obs, rm, t_bin)
    for k in (0, 150, 255, 256, 299):  # 255/256: either side of a block edge
        one = decode_calc_post(obs[:, [k]], rm, t_bin[k])
        np.testing.assert_allclose(post[:, :, [k]], one, rtol=1e-10)


def test_many_spikes_do_not_underflow():
    # 400 cells in a long window: the original's product falls below the smallest number
    obs, rm = _example(n_time=3, n_cells=400, unvisited=False)
    obs = obs * 20
    with np.errstate(all="ignore"):
        assert np.isnan(_calc_post_by_the_book(obs, rm, 5.0)).all(axis=(0, 1)).any()
    post = decode_calc_post(obs, rm, 5.0)
    assert np.isfinite(post).all()
    np.testing.assert_allclose(post.sum(axis=(0, 1)), 1.0)


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_threads_and_single_precision(n_jobs):
    obs, rm = _example(n_time=1000)
    ref = decode_calc_post(obs, rm, 0.2)
    np.testing.assert_array_equal(decode_calc_post(obs, rm, 0.2, n_jobs=n_jobs), ref)
    single = decode_calc_post(obs, rm, 0.2, dtype=np.float32, n_jobs=n_jobs)
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, ref, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_peak_equals_peak_of_posterior(n_jobs):
    obs, rm = _example(n_time=700)
    post = decode_calc_post(obs, rm, 0.2)
    flat = np.nanargmax(post.reshape(-1, 700, order="F"), axis=0)
    expected = np.column_stack(np.unravel_index(flat, (14, 9), order="F"))
    np.testing.assert_array_equal(decode_calc_peak(obs, rm, 0.2, n_jobs=n_jobs), expected)


def test_peak_finds_the_true_place():
    # Spikes drawn at a known place: long windows must decode to it
    _, rm = _example(n_cells=60, unvisited=False)
    rng = np.random.RandomState(2)
    row, col = rng.randint(0, 14, 200), rng.randint(0, 9, 200)
    obs = rng.poisson(rm[row, col].T * 2.0).astype(float)
    peak = decode_calc_peak(obs, rm, 2.0)
    error = np.hypot(peak[:, 0] - row, peak[:, 1] - col)
    assert np.median(error) == 0 and error.mean() < 0.5


def test_peak_tie_goes_to_first_in_matlab_order():
    rm = np.ones((3, 4, 2))  # flat maps: every place is as likely as any other
    rm[0, 0] = np.nan
    assert decode_calc_peak(np.ones((2, 1)), rm, 0.5).tolist() == [[1.0, 0.0]]


def test_undecodable_windows_are_nan():
    obs, rm = _example(n_time=5)
    obs[2, 1] = np.nan
    post, peak = decode_calc_post(obs, rm, 0.2), decode_calc_peak(obs, rm, 0.2)
    assert np.isnan(post[:, :, 1]).all() and np.isnan(peak[1]).all()
    assert np.isfinite(peak[[0, 2, 3, 4]]).all()
    nowhere = np.full_like(rm, np.nan)  # no visited bin at all
    assert np.isnan(decode_calc_post(obs, nowhere, 0.2)).all()
    assert np.isnan(decode_calc_peak(obs, nowhere, 0.2)).all()


@pytest.mark.parametrize("t_bin", [0, -1, [0.1, 0.2], np.nan])
def test_bad_window_length_is_refused(t_bin):
    obs, rm = _example(n_time=5)
    with pytest.raises(ValueError):
        decode_calc_post(obs, rm, t_bin)
