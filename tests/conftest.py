"""Shared test fixtures.

Golden-master tests need the example DACQ trial + reference ``.mat`` that ship
with the MATLAB ``Universal_Matlab`` repo. If they are not found (e.g. in CI
without the data) those tests skip; the synthetic invariant tests always run.

Point ``SPATIAL_EPHYS_EXAMPLE_DATA`` (or the old name ``BARRYLAB_EXAMPLE_DATA``) at the
``Example_data`` directory to enable them. The decoding golden test additionally needs
``SPATIAL_EPHYS_PMAT_DATA`` to point at ``pMat_data.mat``. Without the variables those tests skip.
"""

import os

# Ensure the src/ layout is importable without an editable install.
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

_ENV_NAMES = ("SPATIAL_EPHYS_EXAMPLE_DATA", "BARRYLAB_EXAMPLE_DATA")


def _example_dir():
    for name in _ENV_NAMES:
        cand = os.environ.get(name, "")
        if cand and os.path.isdir(cand):
            return cand
    return None


@pytest.fixture(scope="session")
def example_trial():
    d = _example_dir()
    trial = None if d is None else os.path.join(d, "r1838_10-12-14", "83812141")
    if trial is None or not os.path.exists(trial + ".set"):
        pytest.skip("example DACQ trial not available")
    return trial


@pytest.fixture(scope="session")
def golden_mat():
    d = _example_dir()
    path = None if d is None else os.path.join(d, "gridCell1838_t2c3_14-12-10.mat")
    if path is None or not os.path.exists(path):
        pytest.skip("golden .mat not available")
    sio = pytest.importorskip("scipy.io")
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)


@pytest.fixture(scope="session")
def pmat_data():
    path = os.environ.get("SPATIAL_EPHYS_PMAT_DATA", "")
    if not path or not os.path.exists(path):
        pytest.skip("pMat_data.mat not available")
    sio = pytest.importorskip("scipy.io")
    return sio.loadmat(path)["t2POS_popVect_pMat"]
