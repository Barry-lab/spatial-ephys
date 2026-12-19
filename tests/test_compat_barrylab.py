"""The legacy ``barrylab`` import name must keep working as an alias of ``spatial_ephys``."""

import importlib
import pickle
import pkgutil
import subprocess
import sys
import warnings

import numpy as np
import pytest

import spatial_ephys

# Frozen copy of the public API of the old package (do not edit).
OLD_TOP_ALL = [
    "Recording",
    "Electrode",
    "load_dacq",
    "load_neuropixels",
    "read_inp",
    "read_stm",
    "write_cut",
    "eeg_convert_to_volts",
    "rate_map",
    "occupancy_map",
    "spike_map",
    "smooth_ratemap",
    "spatial_information",
    "adaptive_binning",
    "true_ppm_bounding_box",
    "spatial_autocorrelogram",
    "gridness",
    "grid_properties",
    "grid_score",
    "fast_gridness",
    "cross_correlogram",
    "cross_sac_props",
    "square_grid_props",
    "head_direction_map",
    "head_direction_stats",
    "directional_occupancy",
    "circular_mean",
    "resultant_vector",
    "directionality",
    "directional_fft",
    "led2v1_dir_offset",
    "field_stats",
    "spatial_coherence",
    "spatial_correlation",
    "nan_corr",
    "pxd",
    "place_by_direction",
    "decode_calc_post",
    "decode_calc_bayes_post",
    "decode_get_spike_counts",
    "decode_process_post",
    "decode_crunch_data",
    "circular_linear_regression",
    "fit_grid_ellipse",
    "regularise_elliptic_sac",
    "brandon_regularise",
    "power_spectrum",
    "instant_freq_power",
    "detect_ripples",
    "best_line",
    "reget_line_band",
    "line_residual",
    "FFTParams",
    "power_spectrum_2d",
    "to_polar_fft",
    "grid_fft_components",
]

OLD_ANALYSIS_ALL = [
    "rate_map",
    "occupancy_map",
    "spike_map",
    "smooth_ratemap",
    "spatial_information",
    "adaptive_binning",
    "true_ppm_bounding_box",
    "spatial_autocorrelogram",
    "gridness",
    "grid_properties",
    "grid_score",
    "square_grid_props",
    "head_direction_map",
    "head_direction_stats",
    "directional_occupancy",
    "circular_mean",
    "resultant_vector",
    "directionality",
    "directional_fft",
    "led2v1_dir_offset",
    "field_stats",
    "spatial_coherence",
    "spatial_correlation",
    "nan_corr",
    "pxd",
    "place_by_direction",
    "decode_calc_post",
    "decode_calc_bayes_post",
    "decode_get_spike_counts",
    "decode_process_post",
    "decode_crunch_data",
    "circular_linear_regression",
    "fit_grid_ellipse",
    "regularise_elliptic_sac",
    "power_spectrum",
    "FFTParams",
    "power_spectrum_2d",
    "to_polar_fft",
    "grid_fft_components",
]


def _purge_barrylab():
    for name in [n for n in sys.modules if n == "barrylab" or n.startswith("barrylab.")]:
        del sys.modules[name]


@pytest.fixture
def barrylab():
    _purge_barrylab()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mod = importlib.import_module("barrylab")
    yield mod
    _purge_barrylab()


def test_import_emits_one_deprecation_warning():
    _purge_barrylab()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            importlib.import_module("barrylab")
            importlib.import_module("barrylab.analysis.grid")
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(dep) == 1
        assert "spatial_ephys" in str(dep[0].message)
    finally:
        _purge_barrylab()


def test_warning_points_at_user_import_line(tmp_path):
    script = tmp_path / "user_script.py"
    script.write_text("import warnings\nwarnings.simplefilter('always')\nimport barrylab\n")
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, universal_newlines=True
    )
    assert out.returncode == 0, out.stderr
    assert "user_script.py:3" in out.stderr, out.stderr
    assert "DeprecationWarning" in out.stderr


def _all_modules():
    return sorted(
        info.name
        for info in pkgutil.walk_packages(spatial_ephys.__path__, "spatial_ephys.", onerror=lambda n: None)
    )


@pytest.mark.parametrize("real_name", _all_modules())
def test_every_submodule_aliased_with_identity(barrylab, real_name):
    try:
        real = importlib.import_module(real_name)
    except ImportError as exc:  # optional third-party dependency missing
        if exc.name and not exc.name.startswith("spatial_ephys"):
            pytest.skip("optional dependency %r not installed" % exc.name)
        raise
    old_name = "barrylab" + real_name[len("spatial_ephys"):]
    old = importlib.import_module(old_name)
    assert old is real
    assert sys.modules[old_name] is real
    # importing under the old name must not clobber the real module's identity
    assert real.__spec__.name == real_name


def test_from_import_and_attribute_access(barrylab):
    from barrylab.analysis.grid import gridness
    from barrylab.io.axona import load_dacq

    assert gridness is spatial_ephys.analysis.grid.gridness
    assert load_dacq is spatial_ephys.load_dacq
    assert barrylab.analysis is spatial_ephys.analysis
    assert barrylab.core is spatial_ephys.core
    assert barrylab.io is spatial_ephys.io
    assert barrylab.viz is spatial_ephys.viz  # lazily resolved
    with pytest.raises(AttributeError):
        barrylab.no_such_thing
    with pytest.raises(ImportError):
        importlib.import_module("barrylab.no_such_module")


def test_version_and_all_match(barrylab):
    assert barrylab.__version__ == spatial_ephys.__version__
    assert list(barrylab.__all__) == list(spatial_ephys.__all__)


@pytest.mark.parametrize("name", OLD_TOP_ALL)
def test_old_top_level_names(barrylab, name):
    assert getattr(barrylab, name) is getattr(spatial_ephys, name)


@pytest.mark.parametrize("name", OLD_ANALYSIS_ALL)
def test_old_analysis_names(barrylab, name):
    assert getattr(barrylab.analysis, name) is getattr(spatial_ephys.analysis, name)


def test_pickle_written_under_old_name_loads(barrylab, monkeypatch):
    from spatial_ephys.core.recording import Electrode, Recording

    n = 50
    elec = Electrode(
        identifier=1,
        spike_times=np.arange(5) / 10.0,
        pos_index=np.arange(5),
        clusters=np.ones(5, dtype=int),
    )
    rec = Recording(
        name="pickled",
        xy=np.random.RandomState(0).uniform(0, 100, (n, 2)),
        direction=np.zeros(n),
        pos_sample_rate=50.0,
        pixels_per_metre=100.0,
        window=(0.0, 100.0, 0.0, 100.0),
        electrodes={1: elec},
    )
    # Simulate a pickle created by the old package: classes lived in barrylab.*
    monkeypatch.setattr(Recording, "__module__", "barrylab.core.recording")
    monkeypatch.setattr(Electrode, "__module__", "barrylab.core.recording")
    data = pickle.dumps(rec, protocol=2)
    monkeypatch.undo()
    assert b"barrylab.core.recording" in data
    _purge_barrylab()  # unpickling must import the alias itself
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        back = pickle.loads(data)
    assert type(back) is Recording
    assert back.name == "pickled"
    np.testing.assert_array_equal(back.xy, rec.xy)
    assert type(back.electrodes[1]) is Electrode
    _purge_barrylab()
