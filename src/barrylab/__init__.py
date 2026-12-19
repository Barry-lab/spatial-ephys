"""Compatibility alias: the ``barrylab`` package is now called ``spatial_ephys``.

``import barrylab`` keeps working (with a DeprecationWarning). The public API is
re-exported, and every ``barrylab.<sub.module>`` path resolves lazily to the
*same module object* as ``spatial_ephys.<sub.module>`` (so pickles written under
the old names still load, and optional submodules such as
``barrylab.analysis.field_shuffle`` only import their extra dependencies when
actually requested).

Kept syntax-compatible with old Pythons (no f-string specifiers, no walrus).
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings

warnings.warn(
    "the barrylab package is now called spatial_ephys; `import barrylab` still "
    "works but will be removed in a future release; use `import spatial_ephys`",
    DeprecationWarning,
    stacklevel=2,
)

import spatial_ephys  # noqa: E402
from spatial_ephys import *  # noqa: E402,F401,F403
from spatial_ephys import __all__, __version__  # noqa: E402,F401

_OLD = "barrylab"
_NEW = "spatial_ephys"


class _AliasLoader(importlib.abc.Loader):
    """Hand back the already-imported real module under the old name."""

    def __init__(self, real_name):
        self._real_name = real_name
        self._real_spec = None

    def create_module(self, spec):
        module = importlib.import_module(self._real_name)
        self._real_spec = getattr(module, "__spec__", None)
        return module

    def exec_module(self, module):
        # The import machinery overwrote module.__spec__ with the alias spec;
        # restore the real one so the module still identifies as spatial_ephys.
        if self._real_spec is not None:
            module.__spec__ = self._real_spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Map ``barrylab.<x>`` onto ``spatial_ephys.<x>``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_OLD + "."):
            return None
        real_name = _NEW + fullname[len(_OLD):]
        try:
            real_spec = importlib.util.find_spec(real_name)
        except (ImportError, ValueError):
            return None
        if real_spec is None:
            return None
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(real_name),
            is_package=real_spec.submodule_search_locations is not None,
        )
        return spec


sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_AliasFinder"]
sys.meta_path.insert(0, _AliasFinder())

# Subpackages that spatial_ephys imports eagerly: alias them up front so that
# plain attribute access (``barrylab.analysis``) works on every Python version.
for _sub in ("core", "io", "analysis"):
    importlib.import_module(_OLD + "." + _sub)
del _sub


def __getattr__(name):
    # PEP 562 (Python 3.7+): lazily resolve e.g. ``barrylab.viz`` without an
    # explicit ``import barrylab.viz``.
    if name.startswith("_"):
        raise AttributeError(name)
    fullname = _OLD + "." + name
    try:
        return importlib.import_module(fullname)
    except ModuleNotFoundError as exc:
        if exc.name in (fullname, _NEW + "." + name):
            raise AttributeError("module %r has no attribute %r" % (_OLD, name))
        raise
