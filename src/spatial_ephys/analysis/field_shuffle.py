"""Watershed field segmentation and the field-shuffle grid-cell test.

Ports the whole of ``FieldShuffle/``; the segmentation, the field shuffle and the four gridness
scores are computed by the ``gridscore`` package (https://github.com/Barry-lab/fieldshuffle-py),
the MATLAB-faithful port of the field shuffle. This module keeps the library's function names,
signatures and row-major index conventions and does the Recording-level binning.

- :func:`watershed_fields` — segment a rate map into firing fields
  (``watershed(-rm)`` + ``fs_fixWatershed.m``'s ridge-reassignment).
- :func:`field_bin_locations` — for each field, its peak and every other
  bin's polar offset from that peak (``fs_binMembLoc.m``).
- :func:`shuffle_fields` — randomly reallocate field centres and their
  member bins while preserving each field's internal shape as closely as
  possible (``fs_shufFields.m``).
- :func:`field_shuffle_test` (old name :func:`field_shuffle_significance`) — the
  Recording-level orchestration (``fs_masterAnalysis.m``): builds a ratemap, gets its four
  gridness measures (standard/expanding, each with and without Brandon-method ellipse
  correction), then compares them against ``n_shuffles`` iterations each of a temporal shuffle
  and this module's field shuffle.
- :func:`is_grid_cell` — compare a cell's gridness against its own shuffle
  distributions at a given percentile (``identify_grid_cell.m``).

No scikit-image is needed (the watershed is gridscore's); the ``fieldshuffle`` extra is kept as an
empty alias so that ``pip install "spatial-ephys[fieldshuffle]"`` still works.

.. note::
   Random draws come from a ``numpy.random.Generator`` inside gridscore (MATLAB's generator cannot
   be reproduced), so the null distributions are statistically equivalent to MATLAB's and to this
   module's earlier versions, not bit-identical. A ``numpy.random.RandomState`` passed as ``rng``
   is accepted and used to seed a Generator.
"""

import numpy as np

from ._gridscore import gs
from .grid import spatial_autocorrelogram
from .maps import occupancy_map, smooth_ratemap, spike_map


def _as_generator(rng):
    """``numpy.random.Generator`` from a seed, a Generator, a RandomState or None."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, np.random.RandomState):
        return np.random.default_rng(int(rng.randint(0, 2**31 - 1)))
    return np.random.default_rng(rng)


def _fix_watershed(rate_map, labels):
    """Reassign unallocated (0) watershed ridge bins to the 4-connected neighbour with the closest
    rate-map value. Port of ``fs_fixWatershed.m`` (``gridscore.fields.fix_watershed``).

    All reassignments are computed against the original ``labels`` (not bins already reassigned in
    this same call), matching the source's simultaneous (vectorised) computation.
    """
    return gs("fields").fix_watershed(rate_map, labels)


def watershed_fields(rate_map, occupancy=None):
    """Segment a smoothed rate map into firing fields via watershed.

    Port of the field-segmentation stage of ``fs_masterAnalysis.m``
    (``watershed(-wsRm)`` + ``fs_fixWatershed.m``), computed by ``gridscore``. Unvisited bins
    (NaN in ``rate_map``, or zero in ``occupancy`` if given) are set to zero before
    watershedding, matching ``wsRm(binXY==0) = 0``.

    Parameters
    ----------
    rate_map : ndarray
        A smoothed rate map (Gaussian smoothing recommended, matching the
        original's field-segmentation-specific smoothing choice).
    occupancy : ndarray, optional
        Dwell-time map, same shape; bins with zero occupancy are treated as
        unvisited. If omitted, only NaN in ``rate_map`` marks unvisited bins.

    Returns
    -------
    ndarray of int labels, same shape as ``rate_map``. Unvisited bins get
    whatever label the zeroed-out landscape naturally assigns them (matching
    MATLAB); label 0 should not normally remain after the ridge-fix step,
    except in the rare case of a ridge pixel with no allocated neighbour.
    """
    rm = np.asarray(rate_map, dtype=float).copy()
    unvisited = np.isnan(rm)
    if occupancy is not None:
        unvisited = unvisited | (np.asarray(occupancy) == 0)
    rm[unvisited] = 0.0
    raw_labels = gs("imgproc").watershed_matlab(-rm)
    return _fix_watershed(rm, raw_labels)


def field_bin_locations(labels, rate_map):
    """Each field's peak bin, and every other bin's polar offset from it.

    Port of ``fs_binMembLoc.m`` (``gridscore.fields.bin_memb_loc``). Indices here are
    ``(row, col)`` pairs; where several bins tie for the field's maximum the first in
    column-major order is the peak (MATLAB's ``max``).

    Parameters
    ----------
    labels : ndarray of int
        Field assignment from :func:`watershed_fields` (or any integer
        labelling, e.g. from ``scipy.ndimage.label``).
    rate_map : ndarray
        The rate map the labels were derived from.

    Returns
    -------
    list of dict, one per unique label, each with:
        ``label`` — the field id,
        ``peak_index`` — ``(row, col)`` of the field's peak bin,
        ``other_indices`` — list of ``(row, col)`` for the field's other bins (row-major order),
        ``theta`` — ndarray, angle (rad, CCW from +x) from peak to each other bin,
        ``radius`` — ndarray, distance from peak to each other bin,
        ``n_other`` — ``len(other_indices)``.
    """
    rate_map = np.asarray(rate_map, dtype=float)
    ny, nx = rate_map.shape
    result = []
    for f in gs("fields").bin_memb_loc(np.asarray(labels), rate_map):
        peak_r, peak_c = int(f.peak % ny), int(f.peak // ny)
        other_r, other_c = f.other % ny, f.other // ny
        order = np.lexsort((other_c, other_r))  # row-major order
        result.append(
            {
                "label": int(f.label),
                "peak_index": (peak_r, peak_c),
                "other_indices": list(zip(other_r[order].tolist(), other_c[order].tolist())),
                "theta": np.mod(f.theta[order], 2 * np.pi),
                "radius": f.r[order],
                "n_other": int(f.other.size),
            }
        )
    return result


def _gridscore_fields(shape, field_bin_loc, static_bin):
    """Library field dicts + row-major static bins -> gridscore ``Field`` list + column-major
    static bins.

    A field whose own *peak* is a static bin is a watershed artefact of a never-visited region,
    not a genuine firing field: it is dropped and all its bins become static (they stay where they
    are). Relocating it like a normal field would consume a movable slot without contributing
    supply, over-constraining the allocation (MATLAB errors or silently corrupts there).
    """
    ny, nx = shape
    static_rm = np.asarray(static_bin, dtype=np.int64).ravel()
    static_cm = (static_rm % nx) * ny + static_rm // nx
    fields = []
    for fld in field_bin_loc:
        peak_r, peak_c = fld["peak_index"]
        other = np.asarray(fld["other_indices"], dtype=np.int64).reshape(-1, 2)
        other_cm = other[:, 1] * ny + other[:, 0]
        order = np.argsort(other_cm, kind="stable")
        fields.append(
            gs("fields").Field(
                int(fld["label"]),
                int(peak_c * ny + peak_r),
                other_cm[order],
                np.asarray(fld["theta"], dtype=float)[order],
                np.asarray(fld["radius"], dtype=float)[order],
            )
        )
    return _drop_static_peak_fields(fields, static_cm)


def _drop_static_peak_fields(fields, static_cm):
    """See :func:`_gridscore_fields`; ``static_cm`` is column-major."""
    static_cm = np.asarray(static_cm, dtype=np.int64).ravel()
    is_static = set(static_cm.tolist())
    genuine, extra = [], []
    for f in fields:
        if int(f.peak) in is_static:
            extra.append(int(f.peak))
            extra.extend(f.other.tolist())
        else:
            genuine.append(f)
    if extra:
        static_cm = np.union1d(static_cm, np.array(extra, dtype=np.int64))
    return genuine, static_cm


def shuffle_fields(rate_map_shape, field_bin_loc, static_bin, rng=None):
    """Randomly reallocate field centres and their member bins.

    Port of ``fs_shufFields.m`` (``gridscore.shuffle``). Randomly picks new locations for every
    field's centre, then works through each field's other bins in order of
    closeness to its own peak (with a random per-field rotational offset,
    since many bins tie on distance and would otherwise always be placed in
    the same angular order), placing each one at the nearest still-available
    bin to the field's *new* centre (also with a random per-field rotational
    offset applied to that ranking). Fields are processed round-robin (one
    bin from each field in turn, in a random field order) rather than one
    field at a time, so no single field systematically claims the best
    positions.

    The randomness cannot be matched against MATLAB's (``rand``/``randperm``, unseeded, a
    different generator), so faithfulness means the *algorithm*, not specific numbers; draws come
    from a ``numpy.random.Generator`` inside gridscore, so for a given seed the result differs
    from this function's earlier versions (it is statistically equivalent).

    .. note::
       A field whose *peak* bin is itself in ``static_bin`` is treated as entirely static (none
       of its bins move) rather than relocated like a normal field. Unmarked watershed always
       tiles the *entire* ratemap into catchment basins, including never-visited regions -- a
       field whose single highest-rate bin happens to be one of those unvisited bins is a
       watershed artefact of a never-visited area, not a genuine firing field, and relocating it
       would over-constrain the allocation by one slot (this happens for cells with sparse or
       patchy firing, exactly the cells the test exists to call non-grid). MATLAB itself fails
       there; gridscore raises, and this wrapper excludes such fields first.

    Parameters
    ----------
    rate_map_shape : (int, int)
        Shape of the ratemap ``field_bin_loc`` was derived from (only the
        size is used, matching ``smthRm`` in the original -- it never reads
        the ratemap's actual values).
    field_bin_loc : list of dict
        Output of :func:`field_bin_locations`.
    static_bin : array-like of int
        0-based row-major flat indices of bins that must not move (typically
        unvisited bins, ``np.flatnonzero(occupancy_map == 0)``).
    rng : int, numpy.random.Generator, numpy.random.RandomState, or None
        Seed or random state for reproducibility.

    Returns
    -------
    ndarray of int, shape ``rate_map_shape``
        A gather-index array: ``shuf_inds[i, j]`` is the (row-major) flat index of the
        *original* bin whose value should now appear at ``(i, j)``. Apply to
        any same-shape array with
        ``values.ravel()[shuf_inds.ravel()].reshape(rate_map_shape)``.
    """
    shape = (int(rate_map_shape[0]), int(rate_map_shape[1]))
    ny, nx = shape
    fields, static_cm = _gridscore_fields(shape, field_bin_loc, static_bin)
    shuffle = gs("shuffle")
    n_movable = ny * nx - static_cm.size
    if len(fields) > n_movable:
        raise ValueError(
            f"shuffle_fields has more genuine fields ({len(fields)}) than movable "
            f"bins ({n_movable}) to give them new centres"
        )
    draws = shuffle.draw_shuffle(_as_generator(rng), len(fields), n_movable)
    try:
        shuf_cm = shuffle.shuf_fields_arrays(shape, fields, static_cm, draws)
    except shuffle.FieldShuffleError as exc:
        raise ValueError(
            "shuffle_fields ran out of available destination bins -- static_bin excludes too "
            "much of the map for all movable field bins to be reallocated"
        ) from exc
    # column-major target -> column-major source  to  row-major target -> row-major source
    src = shuf_cm.reshape((ny, nx), order="F")
    return (src % ny) * nx + src // ny


def _brandon_gridness(sac):
    """Best-of-two-methods Brandon-corrected gridness ``(standard, expanding)``; MATLAB's
    ``sf_getBrandonG``. Computed by ``gridscore.fs_gridness.brandon_gridness`` (matches the stored
    MATLAB values; the earlier port in this module did not)."""
    std, exp = gs("fs_gridness").brandon_gridness(sac)
    return float(std), float(exp)


def field_shuffle_test(
    recording,
    electrode,
    cluster,
    bin_cm=2.0,
    n_shuffles=100,
    smooth_kern_size=1.5,
    smooth_kern_type="gaussian",
    min_temporal_rotation_s=30.0,
    keep_ratemaps=False,
    rng=None,
):
    """Gridness of a cell vs. its own temporal- and field-shuffle distributions.

    A ``Recording``-level redesign of ``fs_masterAnalysis.m`` (like
    :func:`~spatial_ephys.analysis.decoding.decode_crunch_data`). The old name
    ``field_shuffle_significance`` is kept as an alias. The gridness scores, the field
    segmentation and the shuffles are gridscore's; the random draws differ from MATLAB's, so the
    null distributions are statistically, not bit-wise, equivalent (see :func:`shuffle_fields`).

    For the real cell, builds a ratemap and gets four gridness measures
    (standard and expanding, each with and without Brandon-method ellipse
    correction — see :func:`~spatial_ephys.analysis.grid.fast_gridness` and
    ``gridscore.fs_gridness.brandon_gridness``). Then repeats
    this ``n_shuffles`` times for two null distributions: a **temporal**
    shuffle (spikes' position-sample indices rotated by a random amount,
    with at least ``min_temporal_rotation_s`` seconds either side of zero)
    and a **field** shuffle (:func:`shuffle_fields`, on fields segmented once
    from the real, Gaussian-smoothed ratemap).

    .. note::
       The original MATLAB hardcodes a 50 Hz position sample rate in this
       rotation-range calculation (``trlLgth=trlLgthPosSamp/(50*60)``,
       ``rotRng=[...]*50``) rather than reading it from the data -- fine for
       its DACQ-only context (always 50 Hz) but not generalisable. This
       ``Recording``-based redesign uses ``recording.pos_sample_rate``
       directly instead, consistent with how ``decode_crunch_data`` already
       generalises the same kind of MATLAB DACQ-specific assumption
       elsewhere in this package.

       Also **does not reproduce** a genuine MATLAB bug found while reading
       ``fs_masterAnalysis.m``: ``rotSpkPos(rotSpkPos==0)=nLpForShuf`` -- the
       modulo-wrapped position index 0 should remap to ``trlLgthPosSamp``
       (MATLAB is 1-based, so 0 is never a valid position index and must
       wrap to the *last* one), but the code substitutes the unrelated
       shuffle-iteration count instead, corrupting a small number of spikes
       per shuffle iteration (whichever land exactly on a multiple of the
       trial length after rotation). In 0-based Python this whole
       remapping step is moot -- ``0`` is already a perfectly valid index --
       so ``(spk_idx + rotation) % n_pos`` is used directly with no special
       case, sidestepping the bug entirely rather than needing to replicate
       or explicitly avoid it. See ``FINDINGS.md``.

    Parameters
    ----------
    recording : Recording
    electrode, cluster : int
    bin_cm : float
        Spatial bin size in cm for both the ratemap and field segmentation.
    n_shuffles : int
        Number of temporal and field shuffle iterations (MATLAB default 100,
        via ``identify_grid_cell.m``).
    smooth_kern_size, smooth_kern_type : float, str
        Smoothing for the *gridness* ratemaps (field segmentation always
        uses Gaussian smoothing with sigma 3, matching the original's fixed
        choice for that specific step).
    min_temporal_rotation_s : float
        Minimum temporal-shuffle rotation magnitude, in seconds.
    keep_ratemaps : bool
        If ``True``, also return every shuffle's ratemap (slower; mirrors
        MATLAB's ``nargout==5`` conditional via an explicit parameter instead
        of output-count introspection).
    rng : int, numpy.random.Generator, numpy.random.RandomState, or None
        Seed or random state.

    Returns
    -------
    dict with:
        ``gridness`` -- ``(4,)`` ``[standard, standard_brandon, expanding,
            expanding_brandon]`` for the real cell.
        ``grid_scale`` -- grid scale (bins) of the real cell's SAC.
        ``p95`` -- ``(4, 2)`` 95th-percentile shuffle threshold, columns
            ``[temporal, field]``.
        ``gridness_from_shuffle`` -- ``(4, 2, n_shuffles)`` every shuffle's
            gridness.
        ``ratemaps`` -- (only if ``keep_ratemaps``) dict with ``real``,
            ``temporal_shuffle`` (list), ``field_shuffle`` (list).
    """
    gsh = gs("shuffle")
    fg = gs("fs_gridness")
    rng = _as_generator(rng)
    elec = recording.electrode(electrode)
    spk_idx = elec.spike_pos_index(cluster)
    n_pos = recording.n_pos

    bin_occ = occupancy_map(recording, bin_cm)
    bin_spk = spike_map(recording, spk_idx, bin_cm)

    rm, _, _ = smooth_ratemap(bin_occ, bin_spk, smooth_kern_size, smooth_kern_type, "norm")

    sac = spatial_autocorrelogram(rm)
    grid, grid_scale = fg.gridness4(sac, return_scale=True)  # [std, std_brandon, exp, exp_brandon]
    grid = np.asarray(grid, dtype=float)
    grid_scale = float(grid_scale)

    # --- field segmentation, once, on the real (Gaussian sigma 3) ratemap, by gridscore ---
    seg = gs("fields").segment_fields(np.asarray(bin_occ, dtype=float), bin_spk, 3.0)
    fields, static_cm = _drop_static_peak_fields(seg.fields, seg.static_bin)
    plan = gsh.ShufflePlan(seg.shape, fields, static_cm) if fields else None
    n_movable = rm.size - static_cm.size

    min_rot_samp = int(round(min_temporal_rotation_s * recording.pos_sample_rate))
    rot_low, rot_high = min_rot_samp, n_pos - min_rot_samp

    grid_from_shuffle = np.zeros((4, 2, n_shuffles))
    time_rms = [] if keep_ratemaps else None
    space_rms = [] if keep_ratemaps else None

    for h in range(n_shuffles):
        # 1) temporal shuffle
        rot_amount = int(rng.integers(rot_low, rot_high + 1))
        rot_spk_idx = (spk_idx + rot_amount) % n_pos
        bin_spk_rot = spike_map(recording, rot_spk_idx, bin_cm)
        rm_t, _, _ = smooth_ratemap(
            bin_occ, bin_spk_rot, smooth_kern_size, smooth_kern_type, "norm"
        )
        if keep_ratemaps:
            time_rms.append(rm_t)
        grid_from_shuffle[:, 0, h] = fg.gridness4(spatial_autocorrelogram(rm_t))

        # 2) field shuffle
        draws = gsh.draw_shuffle(rng, len(fields), n_movable)
        shuf_cm = plan.shuffle(draws) if plan is not None else np.arange(rm.size)
        rm_s, _, _ = smooth_ratemap(
            gsh.apply_shuffle(bin_occ, shuf_cm),
            gsh.apply_shuffle(bin_spk, shuf_cm),
            smooth_kern_size,
            smooth_kern_type,
            "norm",
        )
        if keep_ratemaps:
            space_rms.append(rm_s)
        grid_from_shuffle[:, 1, h] = fg.gridness4(spatial_autocorrelogram(rm_s))

    p95 = np.nanpercentile(grid_from_shuffle, 95, axis=2)

    result = {
        "gridness": grid,
        "grid_scale": grid_scale,
        "p95": p95,
        "gridness_from_shuffle": grid_from_shuffle,
    }
    if keep_ratemaps:
        result["ratemaps"] = {"real": rm, "temporal_shuffle": time_rms, "field_shuffle": space_rms}
    return result


field_shuffle_significance = field_shuffle_test  # the original name


def is_grid_cell(recording, electrode, cluster, n_shuffles=100, bin_cm=2.0, rng=None):
    """Is this cell a grid cell, by comparison to its own shuffle distributions?

    Port of ``identify_grid_cell.m`` (redesigned around ``Recording``, like
    :func:`field_shuffle_test`). The original hardcodes its shuffle
    count (100) and bin size (2 cm) rather than exposing them as arguments;
    kept as the defaults here but overridable.

    .. note::
       The original MATLAB calls ``fs_masterAnalysis(data.pos, spkPos, ...)``,
       referencing an undefined variable ``data`` (the function's own
       parameter is named ``pos``, not ``data.pos``) -- this would raise
       "undefined variable" in MATLAB on every single call, meaning
       ``identify_grid_cell.m`` was very likely never actually run as a
       standalone function (only ever exercised, if at all, by pasting its
       body into a script/workspace context where a variable happened to be
       named ``data``). Not something that can be "faithfully reproduced" --
       there is no well-defined numerical behaviour to preserve, only a
       crash -- so this redesign simply calls
       :func:`field_shuffle_test` with the actual ``recording``
       argument. See ``FINDINGS.md``.

    Parameters
    ----------
    recording : Recording
    electrode, cluster : int
    n_shuffles : int
    bin_cm : float
    rng : int, numpy.random.Generator, numpy.random.RandomState, or None

    Returns
    -------
    dict with:
        ``is_grid`` -- ``(4, 2)`` bool, rows ``[standard, standard_brandon,
            expanding, expanding_brandon]``, columns ``[temporal, field]``
            shuffle -- whether the real cell's gridness exceeds that
            shuffle's 95th percentile.
        ``gridness`` -- ``(4,)`` the cell's own gridness values.
        ``threshold`` -- ``(4, 2)`` the 95th-percentile threshold used.
    """
    result = field_shuffle_test(
        recording, electrode, cluster, bin_cm=bin_cm, n_shuffles=n_shuffles, rng=rng
    )
    is_grid = result["gridness"][:, None] > result["p95"]
    return {"is_grid": is_grid, "gridness": result["gridness"], "threshold": result["p95"]}
