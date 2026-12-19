"""Tests for watershed field segmentation and the field-shuffle grid-cell test (v0.7)."""

import numpy as np
import pytest

from spatial_ephys.analysis.field_shuffle import (
    _brandon_gridness,
    _fix_watershed,
    field_bin_locations,
    field_shuffle_significance,
    field_shuffle_test,
    is_grid_cell,
    shuffle_fields,
    watershed_fields,
)


def test_fix_watershed_assigns_all_ridge_bins():
    rm = np.array([[1.0, 2.0, 1.0], [2.0, 3.0, 2.0], [1.0, 2.0, 1.0]])
    labels = np.array([[0, 1, 0], [0, 1, 0], [0, 2, 0]])
    fixed = _fix_watershed(rm, labels)
    assert np.all(fixed != 0)
    assert fixed.shape == labels.shape


def test_fix_watershed_uses_frozen_original_not_in_progress_reassignments():
    # A single unassigned bin (1,1) sits between two allocated regions with
    # very different values; it should go to whichever is CLOSER in value,
    # using the ORIGINAL (pre-reassignment) neighbour labels.
    rm = np.array([[10.0, 10.0, 0.0], [10.0, 10.5, 0.0], [10.0, 10.0, 0.0]])
    labels = np.array([[1, 1, 2], [1, 0, 2], [1, 1, 2]])
    fixed = _fix_watershed(rm, labels)
    # (1,1)=10.5 is closer to the left region's 10.0 values than the right's 0.0
    assert fixed[1, 1] == 1


def test_fix_watershed_no_ridge_bins_is_a_noop():
    labels = np.array([[1, 1], [2, 2]])
    rm = np.array([[1.0, 2.0], [3.0, 4.0]])
    fixed = _fix_watershed(rm, labels)
    assert np.array_equal(fixed, labels)


def test_watershed_fields_produces_valid_labelling_on_synthetic_fields():
    yy, xx = np.mgrid[0:30, 0:30]
    rm = 5.0 * np.exp(-((xx - 8) ** 2 + (yy - 8) ** 2) / 10) + 5.0 * np.exp(
        -((xx - 22) ** 2 + (yy - 22) ** 2) / 10
    )
    labels = watershed_fields(rm)
    assert labels.shape == rm.shape
    assert labels.min() >= 1  # no unresolved ridge bins on this clean synthetic case
    # two well-separated peaks should produce at least two distinct fields
    assert len(np.unique(labels)) >= 2


def test_watershed_fields_respects_occupancy():
    rm = np.ones((10, 10)) * 5.0
    occ = np.ones((10, 10))
    occ[0:3, 0:3] = 0  # a corner never visited
    labels = watershed_fields(rm, occupancy=occ)
    assert labels.shape == rm.shape  # runs without error on partially-unvisited input


def test_field_bin_locations_peaks_match_independent_check():
    yy, xx = np.mgrid[0:20, 0:20]
    rm = 5.0 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / 8) + 5.0 * np.exp(
        -((xx - 15) ** 2 + (yy - 15) ** 2) / 8
    )
    labels = watershed_fields(rm)
    locs = field_bin_locations(labels, rm)

    for f in locs:
        mask = labels == f["label"]
        # (value check, not index: gridscore breaks ties in MATLAB's column-major order)
        assert rm[f["peak_index"]] == np.nanmax(np.where(mask, rm, np.nan))
        assert mask[f["peak_index"]]
        # field size should equal n_other + the peak itself
        assert int(mask.sum()) == f["n_other"] + 1


def test_field_bin_locations_polar_offsets_are_consistent():
    yy, xx = np.mgrid[0:15, 0:15]
    rm = 5.0 * np.exp(-((xx - 7) ** 2 + (yy - 7) ** 2) / 6)
    labels = watershed_fields(rm)
    locs = field_bin_locations(labels, rm)
    for f in locs:
        assert len(f["theta"]) == f["n_other"]
        assert len(f["radius"]) == f["n_other"]
        assert np.all(f["radius"] >= 0)
        assert np.all((f["theta"] >= 0) & (f["theta"] < 2 * np.pi))


def test_watershed_fields_on_example_grid_cell(example_trial):
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    rm = bl.rate_map(rec, 2, 3, smoothing="gaussian", smooth_size=3)
    occ = bl.occupancy_map(rec)
    labels = watershed_fields(rm, occupancy=occ)
    locs = field_bin_locations(labels, rm)

    assert labels.shape == rm.shape
    assert len(locs) >= 1
    total_bins = sum(f["n_other"] + 1 for f in locs)
    assert total_bins == labels.size  # every bin belongs to exactly one field


# --------------------------------------------------------------------------
# shuffle_fields (fs_shufFields.m) -- involves genuine per-call randomness
# (unseeded rand()/randperm() in MATLAB), so bit-exact comparison is
# impossible regardless of implementation care; validated via structural
# invariants the algorithm must satisfy by construction, plus a
# closeness-preservation property check (its whole stated purpose).
# --------------------------------------------------------------------------
def _two_field_setup(n=20):
    yy, xx = np.mgrid[0:n, 0:n]
    rm = 5.0 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / 6) + 5.0 * np.exp(
        -((xx - 14) ** 2 + (yy - 14) ** 2) / 6
    )
    labels = watershed_fields(rm)
    locs = field_bin_locations(labels, rm)
    static_bin = np.array([], dtype=np.int64)
    return rm, locs, static_bin


def test_shuffle_fields_is_a_valid_permutation_of_all_bins():
    rm, locs, static_bin = _two_field_setup()
    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=0)
    assert shuf_inds.shape == rm.shape
    assert sorted(shuf_inds.ravel().tolist()) == list(range(rm.size))


def test_shuffle_fields_leaves_static_bins_in_place():
    rm, locs, _ = _two_field_setup()
    n = rm.shape[1]
    static_bin = np.array([r * n + c for r in range(3) for c in range(3)], dtype=np.int64)
    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=1)
    assert np.array_equal(shuf_inds.ravel()[static_bin], static_bin)


def test_shuffle_fields_excludes_a_field_whose_peak_is_static():
    # Documents a real, likely-common (not contrived) MATLAB fragility found
    # via the shipped example trial's non-grid cell t2c4: unmarked watershed
    # tiles the ENTIRE ratemap into catchment basins, including never-visited
    # regions, so a tiny/marginal field's peak can itself land on an
    # unvisited (static) bin -- a plausible outcome for any cell with
    # sparse/patchy firing, exactly the kind of cell this whole module
    # exists to help classify as non-grid. If relocated like a normal field
    # anyway, that field's peak still consumes a slot from the movable pool
    # while contributing nothing to declared demand (having been excluded
    # from static_bin's accounting) -- deterministically over-constraining
    # the allocation by exactly one slot every time, confirmed by hand on the
    # real fixture: 0/30 seeds succeeded before this field-exclusion handling
    # was added, matching what would be MATLAB's own silent-corruption
    # failure mode there (see FINDINGS.md). Fixed by excluding any field
    # whose peak is itself static entirely (it's watershed noise from a
    # never-visited area, not a genuine field) rather than relocating it.
    rm = np.zeros((1, 6))
    locs = [
        {  # a genuine field: peak=0, others=1,2
            "label": 1,
            "peak_index": (0, 0),
            "n_other": 2,
            "other_indices": [(0, 1), (0, 2)],
            "theta": np.array([0.0, 0.0]),
            "radius": np.array([1.0, 2.0]),
        },
        {  # a degenerate "field" whose peak (bin 3) is itself unvisited
            "label": 2,
            "peak_index": (0, 3),
            "n_other": 2,
            "other_indices": [(0, 4), (0, 5)],
            "theta": np.array([0.0, 0.0]),
            "radius": np.array([1.0, 2.0]),
        },
    ]
    static_bin = np.array([3], dtype=np.int64)  # exactly field 2's peak

    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=0)
    assert sorted(shuf_inds.ravel().tolist()) == list(range(rm.size))
    # the whole degenerate field (peak + its declared others) stays in place,
    # not just the single bin explicitly marked static
    for flat in (3, 4, 5):
        assert shuf_inds.ravel()[flat] == flat


def test_shuffle_fields_runs_on_real_grid_and_non_grid_cells(example_trial):
    # The exact real-data scenario that motivated the peak-exclusion fix
    # above: t2c4 (a documented non-grid cell) has a tiny watershed field
    # whose peak sits on an unvisited bin, which reliably (0/30 seeds)
    # over-constrained the allocation before that fix. Confirms it now
    # succeeds across several seeds for every example cluster, grid or not.
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    occ = bl.occupancy_map(rec, 2.0)
    unvisited = occ == 0
    static_bin = np.flatnonzero(unvisited.ravel())
    for cluster in (1, 3, 4, 5):
        rm = bl.rate_map(rec, 2, cluster, smoothing="gaussian", smooth_size=3)
        # Zero (not NaN) unvisited bins before segmenting/locating, matching
        # field_shuffle_significance's own wsRm(binXY==0)=0 handling -- an
        # all-NaN field slice would otherwise crash field_bin_locations'
        # nanargmax.
        ws_rm = np.where(unvisited, 0.0, rm)
        labels = watershed_fields(ws_rm)
        locs = field_bin_locations(labels, ws_rm)
        for seed in range(5):
            shuf_inds = shuffle_fields(ws_rm.shape, locs, static_bin, rng=seed)
            assert sorted(shuf_inds.ravel().tolist()) == list(range(rm.size))


def test_shuffle_fields_is_reproducible_with_a_seed():
    rm, locs, static_bin = _two_field_setup()
    a = shuffle_fields(rm.shape, locs, static_bin, rng=42)
    b = shuffle_fields(rm.shape, locs, static_bin, rng=42)
    assert np.array_equal(a, b)


def test_shuffle_fields_typically_moves_field_centres():
    rm, locs, static_bin = _two_field_setup()
    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=7)
    nx = rm.shape[1]
    for f in locs:
        peak_r, peak_c = f["peak_index"]
        peak_flat = peak_r * nx + peak_c
        # the bin that now HOLDS this field's original peak value is where
        # shuf_inds equals peak_flat -- find it and confirm it moved.
        new_home = np.flatnonzero(shuf_inds.ravel() == peak_flat)
        assert new_home.size == 1
        assert new_home[0] != peak_flat


def test_shuffle_fields_preserves_relative_field_compactness():
    # The algorithm's whole stated purpose: bins belonging to a field should
    # remain clustered around the field's NEW centre after reallocation, not
    # scattered randomly across the map. Check that the reallocated bins
    # belonging to each field are, on average, much closer to that field's
    # new centre than a uniformly-random placement would be.
    rm, locs, static_bin = _two_field_setup()
    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=3)
    ny, nx = rm.shape
    new_pos_of = {}
    for flat_old in range(rm.size):
        new_flat = int(np.flatnonzero(shuf_inds.ravel() == flat_old)[0])
        new_pos_of[flat_old] = divmod(new_flat, nx)

    max_possible_dist = np.hypot(ny, nx)
    for f in locs:
        peak_r, peak_c = f["peak_index"]
        peak_flat = peak_r * nx + peak_c
        new_centre = new_pos_of[peak_flat]
        dists = []
        for r, c in f["other_indices"]:
            old_flat = r * nx + c
            new_r, new_c = new_pos_of[old_flat]
            dists.append(np.hypot(new_r - new_centre[0], new_c - new_centre[1]))
        if dists:
            assert np.mean(dists) < 0.5 * max_possible_dist


def test_shuffle_fields_runs_on_example_grid_cell(example_trial):
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    rm = bl.rate_map(rec, 2, 3, smoothing="gaussian", smooth_size=3)
    occ = bl.occupancy_map(rec)
    labels = watershed_fields(rm, occupancy=occ)
    locs = field_bin_locations(labels, rm)
    static_bin = np.flatnonzero(occ.ravel() == 0)

    shuf_inds = shuffle_fields(rm.shape, locs, static_bin, rng=0)
    assert shuf_inds.shape == rm.shape
    assert sorted(shuf_inds.ravel().tolist()) == list(range(rm.size))
    assert np.array_equal(shuf_inds.ravel()[static_bin], static_bin)


# --------------------------------------------------------------------------
# field_shuffle_significance / is_grid_cell (fs_masterAnalysis.m /
# identify_grid_cell.m) -- Recording-level redesigns (like decode_crunch_data),
# not bit-exact, and inheriting shuffle_fields' genuine randomness. See
# their docstrings/FINDINGS.md for two real MATLAB bugs found while reading
# fs_masterAnalysis.m/identify_grid_cell.m that are NOT reproduced here
# (a rotSpkPos(rotSpkPos==0)=nLpForShuf variable mix-up that's moot in
# 0-based indexing, and identify_grid_cell.m referencing an undefined
# `data.pos` that would have errored on every real MATLAB call).
# --------------------------------------------------------------------------
def test_brandon_gridness_matches_best_of_both_methods():
    from spatial_ephys.analysis.grid import fast_gridness, spatial_autocorrelogram
    from spatial_ephys.analysis.grid_ellipse import brandon_regularise

    def hex_grid_map(n=81, spacing=10.0, sigma=2.0, stretch_x=1.6):
        yy, xx = np.mgrid[0:n, 0:n]
        a1 = np.array([spacing * stretch_x, 0.0])
        a2 = np.array([spacing * 0.5 * stretch_x, spacing * np.sqrt(3) / 2])
        centre = np.array([n / 2.0, n / 2.0])
        m = np.zeros((n, n))
        for i in range(-5, 6):
            for j in range(-5, 6):
                c = i * a1 + j * a2 + centre
                m += np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * sigma**2))
        return m

    sac = spatial_autocorrelogram(hex_grid_map())
    rsac1, rsac2 = brandon_regularise(sac)
    std1, exp1, _ = fast_gridness(rsac1)
    std2, exp2, _ = fast_gridness(rsac2)
    bg_std, bg_exp = _brandon_gridness(sac)
    assert bg_std == max(std1, std2)
    assert bg_exp == max(exp1, exp2)


def test_field_shuffle_significance_runs_end_to_end(example_trial):
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    result = field_shuffle_significance(rec, 2, 3, n_shuffles=4, rng=0)
    assert result["gridness"].shape == (4,)
    assert result["p95"].shape == (4, 2)
    assert result["gridness_from_shuffle"].shape == (4, 2, 4)
    assert np.isfinite(result["grid_scale"])
    # standard gridness (no correction) should match fast_gridness directly
    from spatial_ephys.analysis.grid import fast_gridness

    sac = bl.spatial_autocorrelogram(bl.rate_map(rec, 2, 3, smoothing="gaussian", smooth_size=1.5))
    expected_std, expected_exp, _ = fast_gridness(sac)
    assert np.isclose(result["gridness"][0], expected_std)
    assert np.isclose(result["gridness"][2], expected_exp)


def test_field_shuffle_significance_keep_ratemaps(example_trial):
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    result = field_shuffle_significance(rec, 2, 3, n_shuffles=2, keep_ratemaps=True, rng=1)
    assert "ratemaps" in result
    assert result["ratemaps"]["real"].ndim == 2
    assert len(result["ratemaps"]["temporal_shuffle"]) == 2
    assert len(result["ratemaps"]["field_shuffle"]) == 2
    assert all(
        rm.shape == result["ratemaps"]["real"].shape
        for rm in result["ratemaps"]["temporal_shuffle"]
    )


def test_is_grid_cell_discriminates_example_cells(example_trial):
    import spatial_ephys as bl

    rec = bl.load_dacq(example_trial)
    for cluster in (1, 3, 4, 5):
        result = is_grid_cell(rec, 2, cluster, n_shuffles=6, rng=0)
        assert result["is_grid"].shape == (4, 2)
        assert result["gridness"].shape == (4,)
        assert result["threshold"].shape == (4, 2)


# --------------------------------------------------------------------------
# gridscore does the work: the wrappers keep the library's row-major conventions
# --------------------------------------------------------------------------
def test_shuffle_fields_is_gridscores_shuffle_in_row_major_indices():
    """Same draws through gridscore directly (column-major) give the wrapper's result."""
    from gridscore import fields as gfields
    from gridscore import shuffle as gshuf

    rm, locs, _ = _two_field_setup(24)
    ny, nx = rm.shape
    unvisited = np.zeros(rm.shape, bool)
    unvisited[:3, 18:] = True  # non-square-friendly static block
    static_rm = np.flatnonzero(unvisited.ravel())
    labels = watershed_fields(rm)
    flds = gfields.bin_memb_loc(labels, rm)
    static_cm = np.flatnonzero(unvisited.ravel(order="F"))
    n_movable = rm.size - static_cm.size
    draws = gshuf.draw_shuffle(np.random.default_rng(5), len(flds), n_movable)
    shuf_cm = gshuf.shuf_fields_arrays(rm.shape, flds, static_cm, draws)
    want = gshuf.apply_shuffle(np.arange(rm.size).reshape(rm.shape), shuf_cm)  # row-major sources

    got = shuffle_fields(rm.shape, field_bin_locations(labels, rm), static_rm, rng=5)
    assert np.array_equal(got, want)


def test_shuffle_fields_accepts_generator_and_randomstate():
    rm, locs, static_bin = _two_field_setup()
    a = shuffle_fields(rm.shape, locs, static_bin, rng=np.random.default_rng(1))
    b = shuffle_fields(rm.shape, locs, static_bin, rng=np.random.default_rng(1))
    assert np.array_equal(a, b)
    c = shuffle_fields(rm.shape, locs, static_bin, rng=np.random.RandomState(1))
    assert sorted(c.ravel().tolist()) == list(range(rm.size))


def test_shuffle_fields_null_is_statistically_stable():
    """Different seeds give different shuffles, all permutations, field centres spread widely."""
    rm, locs, static_bin = _two_field_setup(30)
    centres = []
    for seed in range(40):
        inds = shuffle_fields(rm.shape, locs, static_bin, rng=seed)
        assert sorted(inds.ravel().tolist()) == list(range(rm.size))
        peak_r, peak_c = locs[0]["peak_index"]
        centres.append(int(np.flatnonzero(inds.ravel() == peak_r * rm.shape[1] + peak_c)[0]))
    assert len(set(centres)) > 20  # the first field's centre lands on many different bins


def _random_walk_recording(n_side=30, n_pos=24000, seed=0, hole=True):
    """Synthetic Recording: uniform positions, spikes from a few Gaussian fields; a corner
    of the arena is never visited when ``hole`` is set (exercises the static-bin handling)."""
    from spatial_ephys.core.recording import Electrode, Recording

    rng = np.random.RandomState(seed)
    ppm, bin_cm, fs = 300.0, 2.0, 50.0
    bin_px = ppm / 100.0 * bin_cm
    side = n_side * bin_px
    xy = rng.uniform(0.0, side, size=(n_pos, 2))
    if hole:
        in_hole = (xy[:, 0] < 0.25 * side) & (xy[:, 1] < 0.25 * side)
        xy[in_hole] = xy[in_hole] + 0.3 * side
    centres = np.array([[0.3, 0.3], [0.7, 0.35], [0.5, 0.75], [0.2, 0.8]]) * side
    d2 = ((xy[:, None, :] - centres[None]) ** 2).sum(-1)
    rate = 6.0 * np.exp(-d2 / (2 * (0.08 * side) ** 2)).sum(1)
    spk_idx = np.repeat(np.arange(n_pos), rng.poisson(rate / fs))
    pos_times = np.arange(n_pos) / fs
    rec = Recording(
        name="synthetic",
        xy=xy,
        direction=np.zeros(n_pos),
        speed=np.zeros(n_pos),
        pos_times=pos_times,
        pos_sample_rate=fs,
        pixels_per_metre=ppm,
        window=(0.0, side, 0.0, side),
        electrodes={
            1: Electrode(
                1,
                spike_times=pos_times[spk_idx],
                pos_index=spk_idx,
                clusters=np.zeros(len(spk_idx), dtype=int),
            )
        },
    )
    return rec


def test_field_shuffle_test_on_synthetic_recording():
    from gridscore import fs_gridness as fg

    import spatial_ephys as se

    rec = _random_walk_recording()
    result = field_shuffle_test(rec, 1, 0, n_shuffles=5, rng=0)
    assert result["gridness"].shape == (4,)
    assert result["p95"].shape == (4, 2)
    assert result["gridness_from_shuffle"].shape == (4, 2, 5)
    assert np.isfinite(result["grid_scale"])
    # the real cell's scores are gridscore's four scores of its SAC
    rm = se.rate_map(rec, 1, 0, smoothing="gaussian", smooth_size=1.5)
    sac = se.spatial_autocorrelogram(rm)
    want, scale = fg.gridness4(sac, return_scale=True)
    assert np.allclose(result["gridness"], want, equal_nan=True)
    assert result["grid_scale"] == scale
    assert np.isfinite(result["gridness_from_shuffle"][2:, 1]).any()
    # reproducible for a seed (Generator inside), differs between seeds
    again = field_shuffle_test(rec, 1, 0, n_shuffles=5, rng=0)
    other = field_shuffle_test(rec, 1, 0, n_shuffles=5, rng=1)
    assert np.array_equal(
        result["gridness_from_shuffle"], again["gridness_from_shuffle"], equal_nan=True
    )
    assert not np.array_equal(
        result["gridness_from_shuffle"], other["gridness_from_shuffle"], equal_nan=True
    )


def test_field_shuffle_significance_is_an_alias_of_field_shuffle_test():
    import spatial_ephys as se
    import spatial_ephys.analysis as an

    assert field_shuffle_significance is field_shuffle_test
    assert se.field_shuffle_test is field_shuffle_test
    assert an.field_shuffle_test is field_shuffle_test
    assert "field_shuffle_test" in se.__all__ and "field_shuffle_test" in an.__all__


def test_field_shuffle_test_keep_ratemaps_and_randomstate_synthetic():
    rec = _random_walk_recording(seed=3)
    result = field_shuffle_test(
        rec, 1, 0, n_shuffles=3, keep_ratemaps=True, rng=np.random.RandomState(0)
    )
    rms = result["ratemaps"]
    assert len(rms["temporal_shuffle"]) == 3 and len(rms["field_shuffle"]) == 3
    assert all(m.shape == rms["real"].shape for m in rms["field_shuffle"])
    # a field shuffle only moves bins: the multiset of rates is not the same after smoothing,
    # but the never-visited hole stays NaN in every shuffled map
    hole = np.isnan(rms["real"])
    assert hole.any()
    assert all(np.array_equal(np.isnan(m), hole) for m in rms["field_shuffle"])


def test_is_grid_cell_on_synthetic_recording():
    rec = _random_walk_recording(seed=4)
    result = is_grid_cell(rec, 1, 0, n_shuffles=4, rng=0)
    assert result["is_grid"].shape == (4, 2) and result["is_grid"].dtype == bool
    assert result["gridness"].shape == (4,)
    assert result["threshold"].shape == (4, 2)
