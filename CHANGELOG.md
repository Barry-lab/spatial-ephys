# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- `decode_calc_post` (the lab's standard decoder, `decode_calcPost.m`) is about 100 times faster on
  one thread and no longer builds an [n_y, n_x, n_cells, n_time] array. Same arguments, and results
  equal to the original's to rounding error. Windows in which the old product was too small
  for the computer to hold came back as NaN; they are now decoded. `t_bin` may be one value per
  window; `dtype=np.float32` and `n_jobs` make it faster still.

### Added
- `decode_calc_peak`: the most likely location only, without keeping the posterior (faster
  again, almost no memory). Timings: `python validation/bench_decoding.py`.

## [0.2.0] - 2026-12-19

### Changed
- The repository is renamed from `PythonSpkAnalysis` to `spatial-ephys` (GitHub redirects the old
  URL), and the package from `barrylab` to `spatial_ephys` (distribution name
  `spatial-ephys`). `import barrylab` and every `barrylab.<submodule>` path keep
  working as an alias of the same module objects, with a `DeprecationWarning`; the
  alias will be removed in a future release.
- **Brandon gridness now matches MATLAB.** `brandon_regularise`, `regularise_elliptic_sac` and
  the Brandon scores used by the field-shuffle test are now gridscore's. The old Python port
  matched 44 of 201 stored MATLAB values; gridscore's matches 201 of 201. On the 242-map review
  set the Brandon standard score changed on 130 maps (by up to 0.91) and the Brandon expanding
  score on 95 maps (by up to 1.53). Anyone who reported Brandon scores from this library
  should recompute them. The corrected SACs follow MATLAB's `imrotate`/`interp2` conventions and
  can be one row/column smaller than the input (MATLAB's crop).
- `fast_gridness` (standard score): now gridscore's faithful `fs_fastGridness` port, which uses
  MATLAB's `imrotate` edge convention instead of `scipy.ndimage.rotate`. On the 242-map review set
  52 maps change, by at most 0.012; the expanding score (<= 5e-13) and the grid scale are
  unchanged.
- `spatial_autocorrelogram` / `cross_correlogram`: computed by `gridscore.sac.xpearson`; values
  change by at most 1.3e-8, only at low-overlap corner lags. `grid_properties`, `grid_score`,
  `square_grid_props` and the old `gridness(sac)` tuple are bit-identical to before for the same
  SAC (end to end, from rate maps, the legacy multiGridness values differ by <= 9e-13 on the
  242 maps).
- Field shuffle (`watershed_fields`, `field_bin_locations`, `shuffle_fields`,
  `field_shuffle_test`, `is_grid_cell`): uses gridscore's MATLAB-faithful segmentation and
  shuffle. The random draws come from a numpy `Generator`, so null distributions are
  statistically equivalent to before, not bit-identical (seeds give different shuffles). The
  watershed no longer comes from scikit-image, which fixes the hang with scikit-image >= 0.25;
  scikit-image is no longer used and the `fieldshuffle` extra is an empty alias.
- `gridness(sac)` without `method` is deprecated (it warns and still returns the old
  `(standard, expanding)` multiGridness tuple, numbers unchanged). Use
  `gridness(sac, method="multigridness")` / `"multigridness_expanding"` for these values, or
  `method="standard"` for the lab-default fs_fastGridness score. The no-method form will be removed.
- `tests/conftest.py` and `validation/validate_against_matlab.py` read the example-data location
  from `SPATIAL_EPHYS_EXAMPLE_DATA` (or `BARRYLAB_EXAMPLE_DATA`) only; no hard-coded fallback path.

### Added
- Dependency on [`gridscore`](https://github.com/Barry-lab/gridscore), which computes the
  autocorrelogram, every gridness score and the field shuffle; imported lazily inside the grid
  functions, with an ImportError naming it if missing.
- `gridness(sac, method=...)` with every gridscore method (`"standard"`, `"expanding"`,
  `"brandon"`, `"brandon_expanding"`, `"multigridness"`, `"multigridness_expanding"`, `"square"`,
  `"max_over_radii"`), returning a float.
- Clearer names, old names kept as aliases: `autocorrelogram` (= `spatial_autocorrelogram`),
  `field_shuffle_test` (= `field_shuffle_significance`).
