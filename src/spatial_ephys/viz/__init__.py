"""Optional plotting helpers (requires the ``plot`` extra: ``pip install "spatial-ephys[plot]"``).

Not imported by the top-level ``spatial_ephys`` package (matching the
``analysis/field_shuffle.py``/``scikit-image`` precedent), so ``import
spatial_ephys`` never requires ``matplotlib``. Import directly, e.g.::

    from spatial_ephys.viz.plots import image_rm
    from spatial_ephys.viz.colormaps import TINT_CMAP
"""
