"""How fast is the lab's decoder? Run: python validation/bench_decoding.py   (about 20 s)

Compares decode_calc_post / decode_calc_peak with the original way of computing
the same thing (multiplying over cells, as in decode_calcPost.m).
"""

import time
from functools import partial

import numpy as np
from scipy.special import gamma

from spatial_ephys import decode_calc_peak, decode_calc_post

N_CELLS, SIDE, T_BIN = 150, 50, 0.06  # 150 cells, 50 x 50 bins, half a theta cycle


def original(obs_spk, rate_maps, t_bin):
    expected = (rate_maps + np.finfo(float).eps) * t_bin
    working = expected[:, :, :, None] ** obs_spk[None, None] / gamma(obs_spk + 1)[None, None]
    post = np.prod(working * np.exp(-expected)[:, :, :, None], axis=2)
    return post / np.nansum(post, axis=(0, 1), keepdims=True)


def per_window(fn, n, repeats=3):
    """Best time of a few runs, in microseconds per time window."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best / n * 1e6


rng = np.random.RandomState(0)
yy, xx = np.mgrid[:SIDE, :SIDE]
cy, cx = rng.uniform(0, SIDE, (2, N_CELLS))
rate_maps = 0.1 + 10 * np.exp(-((yy[..., None] - cy) ** 2 + (xx[..., None] - cx) ** 2) / 50)
obs = rng.poisson(0.05, (N_CELLS, 20000)).astype(float)

few = obs[:, :200]  # the original needs 600 MB for these 200 windows alone
base = per_window(lambda: original(few, rate_maps, T_BIN), 200, 2)
print(f"{'original':34s}{base:10.1f} us per window")
np.testing.assert_allclose(
    decode_calc_post(few, rate_maps, T_BIN), original(few, rate_maps, T_BIN), rtol=1e-8
)
for name, fn in {
    "posterior": decode_calc_post,
    "peak only": decode_calc_peak,
}.items():
    for dtype in (np.float64, np.float32):
        for n_jobs in (1, 4):
            run = partial(fn, obs, rate_maps, T_BIN, dtype=dtype, n_jobs=n_jobs)
            t = per_window(run, 20000)
            label = f"{name}, {dtype.__name__}, {n_jobs} thread(s)"
            print(f"{label:34s}{t:10.1f} us per window   x {base / t:.0f}")
