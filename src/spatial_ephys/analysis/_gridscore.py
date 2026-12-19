"""Lazy access to the ``gridscore`` package, which supplies the grid-cell scores.

``gridscore`` is imported only when a grid function is called, so ``import spatial_ephys`` keeps
working in an environment without it (for example an older Python); calling a grid function
then raises an ImportError that names the package.
"""

from importlib import import_module


def gs(submodule=None):
    """Return ``gridscore`` (or ``gridscore.<submodule>``), with a clear error if missing."""
    name = "gridscore" if submodule is None else "gridscore." + submodule
    try:
        return import_module(name)
    except ImportError as exc:  # pragma: no cover - exercised only without gridscore
        if getattr(exc, "name", None) not in (None, "gridscore", name):
            raise
        raise ImportError(
            "this function needs the 'gridscore' package (grid scores and the field shuffle "
            "live there): pip install "
            "'gridscore @ git+https://github.com/Barry-lab/fieldshuffle-py' (Python >= 3.9)"
        ) from exc
