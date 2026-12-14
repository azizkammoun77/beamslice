#!/usr/bin/env python3
"""Unit tests for beam/data/dataset.py: SNR-drop label and no-leakage of the views.

Run:  ~/venvs/sionna/bin/python beam/tests/test_dataset.py      (or: pytest beam/tests)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from dataset import horizon_label, snr_drop_blockage, ssb_sweep_view  # noqa: E402

DT = 10.0  # ms


def _base(T, level=30.0, sigma=0.5, seed=0):
    return level + sigma * np.random.default_rng(seed).standard_normal(T)


def _on_interval(lab):
    idx = np.flatnonzero(lab)
    return (int(idx[0]), int(idx[-1]) + 1) if idx.size else None


# --------------------------------------------------------------------------- #
# SNR-drop label
# --------------------------------------------------------------------------- #
def test_step_drop_full_duration():
    """A 1.5 s, 30 dB drop is labelled for exactly its whole duration."""
    x = _base(600)
    x[100:250] -= 30.0
    lab = snr_drop_blockage(x, DT)
    assert _on_interval(lab) == (100, 250), _on_interval(lab)
    assert lab.sum() == 150


def test_short_dip_short_label():
    """A 50 ms dip gives a 50 ms label, nothing more."""
    x = _base(400)
    x[200:205] -= 20.0
    lab = snr_drop_blockage(x, DT)
    assert _on_interval(lab) == (200, 205) and lab.sum() == 5


def test_drop_at_start_of_run():
    """Before min_history samples there is no baseline -> 0 (documented, no crash).
    A drop starting right once the baseline exists is labelled in full."""
    x = _base(300)
    x[2:150] -= 30.0                       # starts before any baseline
    assert snr_drop_blockage(x, DT).sum() == 0
    y = _base(300)
    y[5:150] -= 30.0                       # starts exactly at min_history
    assert _on_interval(snr_drop_blockage(y, DT)) == (5, 150)


def test_never_recovers_hold_is_bounded():
    """A permanent drop is labelled for max_hold_ms, then the reference re-baselines."""
    x = _base(1000)
    x[100:] -= 30.0
    lab = snr_drop_blockage(x, DT, max_hold_ms=3000.0)
    assert _on_interval(lab) == (100, 400), _on_interval(lab)
    assert lab[400:].sum() == 0
    # without the bound it would stick to the end of the run
    assert snr_drop_blockage(x, DT, max_hold_ms=None)[100:].all()


def test_noise_without_drop_is_off():
    """Small-scale fading (2 dB std) never crosses the 10 dB threshold."""
    x = _base(20000, sigma=2.0, seed=1)
    assert snr_drop_blockage(x, DT).sum() == 0


def test_multi_ue_shape_and_independence():
    x = np.stack([_base(500, seed=s) for s in range(3)], axis=1)
    x[100:200, 1] -= 30.0
    lab = snr_drop_blockage(x, DT)
    assert lab.shape == (500, 3) and lab.dtype == np.uint8
    assert lab[:, 0].sum() == 0 and lab[:, 2].sum() == 0
    assert _on_interval(lab[:, 1]) == (100, 200)


# --------------------------------------------------------------------------- #
# No leakage: inputs/labels at t depend only on data <= t
# --------------------------------------------------------------------------- #
def test_label_is_causal():
    rng = np.random.default_rng(2)
    x = _base(800)
    x[300:450] -= 25.0
    ref = snr_drop_blockage(x, DT)
    for t in rng.integers(10, 790, 20):
        y = x.copy()
        y[t + 1:] = rng.uniform(-80, 80, y.size - t - 1)   # scramble the future
        assert np.array_equal(snr_drop_blockage(y, DT)[: t + 1], ref[: t + 1])


def test_ssb_view_is_causal_and_held():
    rng = np.random.default_rng(3)
    T, U, B = 300, 2, 64
    v = rng.normal(20, 5, (T, U, B)).astype(np.float32)
    ref = ssb_sweep_view(v, DT, sweep_period_ms=20.0)
    for t in rng.integers(0, T - 1, 20):
        w = v.copy()
        w[t + 1:] = rng.normal(20, 5, w[t + 1:].shape)
        got = ssb_sweep_view(w, DT, sweep_period_ms=20.0)
        for k in ("serving_snr_db", "held_sweep_vec", "held_best_beam", "time_since_sweep_ms"):
            assert np.array_equal(got[k][: t + 1], ref[k][: t + 1]), k
    # held beam = argmax at the most recent sweep step <= t; serving SNR uses current t
    step = 2
    for t in range(T):
        ts = (t // step) * step
        assert np.array_equal(ref["held_best_beam"][t], np.argmax(v[ts], axis=1))
        assert ref["time_since_sweep_ms"][t] == (t - ts) * DT < 20.0
        assert np.allclose(ref["serving_snr_db"][t],
                           v[t, np.arange(U), ref["held_best_beam"][t]])


def test_horizon_label_uses_future_only_as_target():
    arr = np.arange(100)
    for h_ms, h in ((100, 10), (200, 20), (300, 30)):
        lab, valid = horizon_label(arr, h_ms, DT)
        assert np.array_equal(lab[:-h], arr[h:])          # label[t] = arr[t+h]
        assert valid[:-h].all() and not valid[-h:].any()   # no future -> masked


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
