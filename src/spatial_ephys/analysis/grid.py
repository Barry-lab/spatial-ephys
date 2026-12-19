"""Grid-cell analysis: spatial autocorrelogram (SAC) and gridness.

Ports the lab's grid-cell canon from ``Universal_Matlab/Analysis_Grid`` (and
``xPearson.m`` from ``Analysis_General``):

- :func:`spatial_autocorrelogram` (clearer name: :func:`autocorrelogram`) — the 2-D
  Pearson autocorrelation of a rate map (``xPearson.m``), NaN-aware, normalised so the
  central peak is 1.
- :func:`gridness` — ``gridness(sac, method=...)`` scores a SAC with any of the lab's gridness
  definitions; the numbers are computed by the ``gridscore`` package. Without ``method`` it
  returns the old ``(standard, expanding)`` multiGridness tuple (deprecated).
- :func:`grid_properties` — grid scale, orientation, peak coordinates and mean
  peak r (``sacProps.m``).
- :func:`grid_score` — convenience: rate map -> SAC -> standard gridness.
- :func:`fast_gridness` — a leaner, DISTINCT standard/expanding-gridness
  implementation used inside the FieldShuffle significance loop
  (``fs_fastGridness.m``, Langston et al. 2011; see
  :mod:`spatial_ephys.analysis.field_shuffle`). Not a duplicate of
  :func:`gridness`/:func:`grid_properties` — see its docstring for several
  confirmed algorithmic divergences from ``multiGridness.m``, faithfully
  preserved rather than reconciled.
- :func:`square_grid_props` — a 4-fold/square-symmetric analogue of
  :func:`grid_properties`/:func:`gridness` for non-hexagonal grids
  (``sacProps90deg.m``).

The autocorrelogram and the gridness numbers come from the ``gridscore`` package
(https://github.com/Barry-lab/fieldshuffle-py), which this module imports lazily when a function is
called; this module keeps the library's function names and signatures.
"""

import warnings

import numpy as np
from scipy.ndimage import maximum_filter

from ._gridscore import gs
from .maps import rate_map

# --------------------------------------------------------------------------
# Spatial autocorrelogram (xPearson.m)
# --------------------------------------------------------------------------
def _correlogram(a, b, min_overlap):
    coef, n = gs("sac").xpearson(a, b, return_nbins=True)
    coef = np.real(coef)
    if min_overlap is not None:
        coef = np.where(n < min_overlap, np.nan, coef)
    return coef


def spatial_autocorrelogram(rate_map_2d, min_overlap=None):
    """Spatial autocorrelogram (SAC) of a rate map (clearer alias: :func:`autocorrelogram`).

    The SAC is the 2-D Pearson autocorrelation at all spatial lags; its central
    bin (zero lag) is 1 by construction, and a grid cell shows a hexagonal ring
    of six positive peaks around the centre. Output is ``(2*ny-1, 2*nx-1)``.
    Computed by ``gridscore.sac.xpearson`` (MATLAB ``xPearson``).

    Parameters
    ----------
    rate_map_2d : ndarray
        A (smoothed) firing-rate map; NaN bins (unvisited) are ignored.
    min_overlap : int, optional
        If given, SAC bins computed from fewer than this many overlapping map
        bins are set to NaN (Hafting et al. exclude very-low-overlap bins).

    Returns
    -------
    ndarray
        The spatial autocorrelogram.
    """
    rm = np.asarray(rate_map_2d, dtype=float)
    return _correlogram(rm, rm, min_overlap)


autocorrelogram = spatial_autocorrelogram


def cross_correlogram(rate_map_a, rate_map_b, min_overlap=None):
    """Cross spatial-correlogram between two rate maps (``xPearson.m``, cross mode).

    Like :func:`spatial_autocorrelogram` but between two distinct maps —
    typically two cells from the same grid module, whose cross-correlogram's
    central-peak offset from the geometric centre encodes their relative
    spatial phase (see :func:`~spatial_ephys.analysis.grid_phase.cross_sac_props`).
    Unlike an autocorrelogram, there is no guarantee the peak nearest the
    geometric centre sits exactly at it, and central-symmetry does not apply.

    Parameters
    ----------
    rate_map_a, rate_map_b : ndarray
        (Smoothed) firing-rate maps; NaN bins (unvisited) are ignored.
    min_overlap : int, optional
        If given, bins computed from fewer than this many overlapping map
        bins are set to NaN.

    Returns
    -------
    ndarray
        The cross spatial-correlogram, shape ``(ny_a+ny_b-1, nx_a+nx_b-1)``.
    """
    return _correlogram(
        np.asarray(rate_map_a, dtype=float), np.asarray(rate_map_b, dtype=float), min_overlap
    )


# --------------------------------------------------------------------------
# Gridness
# --------------------------------------------------------------------------
def gridness(sac, method=None, **kwargs):
    """Gridness of a spatial autocorrelogram. The numbers come from ``gridscore``.

    ``gridness(sac, method=...)`` returns one float. ``method`` is one of
    ``gridscore.METHODS``:

    - ``"standard"``: the lab-default Sargolini-style score of ``fs_fastGridness.m``
      (Barry & Burgess 2017; the literature threshold 0.3 refers to this kind of score),
    - ``"expanding"``: its expanding (Langston 2011) variant,
    - ``"brandon"``, ``"brandon_expanding"``: both after Brandon et al.'s (2011) ellipse
      correction (``brandonRegEcc.m``),
    - ``"multigridness"``, ``"multigridness_expanding"``: ``multiGridness.m`` (Killian-style
      peaks, continuous radius),
    - ``"square"``: 4-fold gridness of ``sacProps90deg.m``,
    - ``"max_over_radii"``: max over outer radii of the annulus gridness.

    Extra keyword arguments (``input="ratemap"``, ``backend``, ``legacy_peaks``, ``step``) go to
    ``gridscore.gridness``; see https://github.com/Barry-lab/fieldshuffle-py for the definitions.
    ``sac`` may also be a stack of SACs (3-D), which returns an array.

    .. deprecated:: 0.2.0
       Calling ``gridness(sac)`` **without** ``method`` is deprecated: it returns the old
       ``(standard, expanding)`` tuple of ``multiGridness.m`` (unchanged numbers) and warns.
       Use ``gridness(sac, method="multigridness")`` / ``"multigridness_expanding"`` for these
       values, or ``method="standard"`` for the lab-default fs_fastGridness score. The
       no-method form will be removed.

    Returns
    -------
    float (or array for a stack) when ``method`` is given; ``(standard, expanding)`` otherwise
    (``(nan, nan)`` if fewer than two peaks are found).
    """
    if method is None:
        if kwargs:
            raise TypeError("keyword arguments %s need an explicit method" % sorted(kwargs))
        warnings.warn(
            "gridness(sac) without `method` is deprecated and will be removed: call "
            'gridness(sac, method="multigridness") / method="multigridness_expanding" for these '
            'values, or method="standard" for the lab-default fs_fastGridness score.',
            DeprecationWarning,
            stacklevel=2,
        )
        return gs("multigridness").multigridness(sac)
    return gs().gridness(sac, method=method, **kwargs)


def grid_properties(sac):
    """Grid scale, orientation and peak geometry from a SAC. Port of ``sacProps.m``.

    Returns
    -------
    dict with keys:
        ``scale`` — grid scale in SAC bins (median distance of the 6 central
            peaks from the centre),
        ``gridness`` — standard gridness,
        ``orientation`` — sorted axis orientations (deg CCW from +x); the first
            is the grid's overall orientation,
        ``peak_coord`` — (n, 2) peak positions as (x, y), origin top-left,
        ``mean_r`` — mean SAC value at the six central peaks.
    """
    mg = gs("multigridness")
    peaks = mg.sac_peaks(sac)
    if peaks is None or len(peaks["label_ids"]) < 2:
        return {
            "scale": np.nan,
            "gridness": np.nan,
            "orientation": np.array([]),
            "peak_coord": np.empty((0, 2)),
            "mean_r": np.nan,
        }

    filled = peaks["filled"]
    scale = float(np.median(peaks["dist"][1:]))  # exclude central peak

    # Orientation: polar angle of peaks above the x-axis (y negated for image frame).
    xy = peaks["xy_central"]
    theta = np.arctan2(-xy[:, 1], xy[:, 0])
    keep = theta >= 0
    keep[0] = False  # drop the central point
    orientation = np.degrees(np.sort(theta[keep]))

    # Mean r at the peaks.
    mean_r = float(np.mean([filled[r, c] for r, c in peaks["peak_rc"]]))

    standard = mg.multigridness(sac)[0]
    # (x, y) with origin top-left = 0-based col, row + 1 back to MATLAB 1-based.
    peak_coord = np.column_stack([peaks["peak_rc"][:, 1] + 1, peaks["peak_rc"][:, 0] + 1])
    return {
        "scale": scale,
        "gridness": standard,
        "orientation": orientation,
        "peak_coord": peak_coord,
        "mean_r": mean_r,
    }


def grid_score(
    recording,
    electrode,
    cluster,
    bin_cm=2.0,
    smoothing="boxcar",
    smooth_size=None,
    min_overlap=None,
):
    """Convenience: rate map -> SAC -> standard gridness for one cluster.

    Returns
    -------
    (standard_gridness, scale_cm)
        Standard gridness and grid scale converted to cm (bins * ``bin_cm``).
    """
    rm = rate_map(
        recording, electrode, cluster, bin_cm=bin_cm, smoothing=smoothing, smooth_size=smooth_size
    )
    sac = spatial_autocorrelogram(rm, min_overlap=min_overlap)
    props = grid_properties(sac)
    return props["gridness"], props["scale"] * bin_cm


# --------------------------------------------------------------------------
# Square/4-fold-symmetric grid variant (sacProps90deg.m)
# --------------------------------------------------------------------------
def square_grid_props(sac):
    """Square/4-fold-symmetric grid metrics from a SAC. Port of ``sacProps90deg.m``.

    A variant of :func:`grid_properties`/:func:`gridness` for grids with
    4-fold (square -- e.g. some trained-network grid cells) rather than
    6-fold (hexagonal) symmetry: looks for the 4 peaks closest to the SAC
    centre (not 6), and measures gridness as the correlation at a 90-degree
    rotation minus the maximum correlation at 45/135 degrees (instead of the
    usual min(60,120) minus max(30,90,150) hexagonal split).

    Uses the *same* peak-detection convention as :func:`grid_properties`/
    :func:`gridness` (``multiGridness.m``/``sacProps.m``: ``imregionalmax``
    restricted to positive SAC bins, one candidate per connected plateau) --
    confirmed by direct inspection of ``sacProps90deg.m``, NOT the
    "raw"/unrestricted convention used by :func:`fast_gridness`/
    :func:`~spatial_ephys.analysis.grid_phase.cross_sac_props`/
    :func:`~spatial_ephys.analysis.grid_ellipse.brandon_regularise`.

    Parameters
    ----------
    sac : ndarray
        A spatial autocorrelogram (from :func:`spatial_autocorrelogram`).

    Returns
    -------
    dict with keys:
        ``scale`` -- array (up to 5,): mean distance of the up-to-4 central
            peaks from the centre (element 0), then each peak's own distance
            (``[nan]`` if only the central peak was found).
        ``gridness`` -- scalar 90-degree gridness (``nan`` if fewer than 2
            peaks found).
        ``orientation`` -- sorted axis orientations (deg CCW from +x) of
            peaks above the x-axis (``[nan]`` if only the central peak was
            found).
        ``peak_coord`` -- (n, 2) peak positions as (x, y), origin top-left.
    """
    mg = gs("multigridness")
    peaks = mg.sac_peaks(sac, n_closest=5)
    if peaks is None:
        return {
            "scale": np.array([np.nan]),
            "gridness": float("nan"),
            "orientation": np.array([np.nan]),
            "peak_coord": np.empty((0, 2)),
        }

    dist = peaks["dist"]
    if dist.size > 1:
        scale = np.concatenate(([float(np.mean(dist[1:]))], dist[1:]))
    else:
        scale = np.array([np.nan])

    if len(peaks["label_ids"]) == 1:  # only the central peak found (numPeaks==1)
        orientation = np.array([np.nan])
    else:
        xy = peaks["xy_central"]
        theta = np.arctan2(-xy[:, 1], xy[:, 0])  # y negated: image y-down frame
        keep = theta >= 0
        keep[0] = False  # drop the central point
        orientation = np.degrees(np.sort(theta[keep]))

    # gridscore.multigridness.square_gridness: the gridness moved there unchanged.
    if len(peaks["label_ids"]) < 2:
        gridness90 = float("nan")
    else:
        gridness90 = mg.square_gridness(sac)

    peak_coord = np.column_stack([peaks["peak_rc"][:, 1] + 1, peaks["peak_rc"][:, 0] + 1])
    return {
        "scale": scale,
        "gridness": gridness90,
        "orientation": orientation,
        "peak_coord": peak_coord,
    }


# --------------------------------------------------------------------------
# Standard / expanding gridness of fs_fastGridness.m
# --------------------------------------------------------------------------
def _raw_regional_max_peaks(filled, positive_only=False):
    """0-based ``(row, col)`` of every ``imregionalmax`` peak pixel.

    Used by :func:`~spatial_ephys.analysis.grid_phase.cross_sac_props`. Peaks are
    returned in MATLAB's column-major ``find()`` order, since that order
    matters for tie-breaking wherever a caller later truncates to the N
    closest peaks.

    ``positive_only`` restricts peaks to strictly-positive bins (the
    convention ``gridscore.multigridness.sac_peaks`` uses for :func:`gridness`/
    :func:`grid_properties` via ``multiGridness.m``). ``xSacProps.m`` was fixed
    upstream to do this -- without it, a large flat region of
    negative/NaN-substituted bins is treated as locally maximal everywhere,
    flooding the candidate list with spurious tied "peaks".
    """
    is_max = filled == maximum_filter(filled, size=3, mode="nearest")
    if positive_only:
        is_max = is_max & (filled > 0)
    flat_idx = np.flatnonzero(is_max.ravel(order="F"))
    return np.unravel_index(flat_idx, is_max.shape, order="F")


def fast_gridness(sac):
    """Standard + expanding (Langston 2011) gridness, and grid scale, of a SAC.

    Port of ``fs_fastGridness.m``, computed by ``gridscore.fs_gridness.fast_gridness`` (the same
    numbers as ``gridness(sac, method="standard")`` and ``method="expanding"``).

    .. versionchanged:: 0.2.0
       Now delegates to gridscore's faithful port. The *expanding* score and the grid scale are
       unchanged to round-off; the *standard* score changes by at most 0.012 on about a fifth of
       real maps, because the old code rotated with ``scipy.ndimage.rotate`` and gridscore uses
       MATLAB's ``imrotate`` edge convention (validated against MATLAB).

    .. warning::
       This is **not** numerically identical to the ``"multigridness"`` score of
       :func:`gridness`/:func:`grid_properties`, even for standard gridness on the same SAC
       (see ``gridscore.multigridness`` for the divergences): peaks are per pixel rather than
       plateau centroids, the radius is rounded to whole bins, grid scale is the **mean** distance
       to the closest ~6 peaks (:func:`grid_properties` uses the median), and the expanding score
       takes its inner radius from the SAC's radial profile (first minimum or negative crossing)
       rather than half the mean peak distance.

    Parameters
    ----------
    sac : ndarray
        A spatial autocorrelogram (from :func:`spatial_autocorrelogram`).

    Returns
    -------
    (std_g, exp_g, grid_scale)
        ``std_g``/``exp_g`` -- standard / expanding gridness (``nan`` if fewer
        than 2 peaks are found). ``grid_scale`` -- mean distance (in SAC bins)
        to the closest peaks, excluding the centre (``nan`` if none).
    """
    std_g, exp_g, scale = gs("fs_gridness").fast_gridness(sac)
    return float(std_g), float(exp_g), float(scale)
