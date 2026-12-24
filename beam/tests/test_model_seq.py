#!/usr/bin/env python3
"""Unit tests for the stage-2 torch measurement model (beam/model/seq.py).

Without augmentation, the batched torch path must reproduce data.process_run and
Split.targets exactly (on one real val run); with augmentation, the clips must stay
physical (monotone time, held sweeps, floor/quantization). Needs data/raw/beam/full.

Run: python beam/tests/test_model_seq.py   (or pytest)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
import data as D  # noqa: E402
import features as F  # noqa: E402
import seq as Q  # noqa: E402

_CACHE = {}


def _val():
    if "val" not in _CACHE:
        sp = D.load_split("val", max_runs=1)
        _CACHE["val"] = (sp, Q.Bank([sp]))
    return _CACHE["val"]


def _pick(sp, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(sp), n, replace=False)
    sel[:8] = np.flatnonzero(sp.index[:, 2] == sp.index[:, 2].min())[:8]   # earliest t
    return np.sort(sel)


def test_measure_matches_process_run():
    sp, bank = _val()
    sel = _pick(sp)
    idx = torch.from_numpy(sp.index[sel])
    m = Q.measure(bank, idx)
    d = sp.runs[0]
    i_now = Q.LEAD + D.WINDOW - 1
    for k in range(-D.WINDOW + 1, Q.MAX_H + 1, 7):           # window and horizon steps
        t = sp.index[sel, 2] + k
        u = sp.index[sel, 1]
        assert np.array_equal(m["sweep_obs"][:, i_now + k].numpy(), d["sweep_obs"][t, u])
        assert np.array_equal(m["serving_obs"][:, i_now + k].numpy(), d["serving_obs"][t, u])
        assert np.array_equal(m["serving_beam"][:, i_now + k].numpy(), d["serving_beam"][t, u])
        assert np.array_equal(m["tss_ms"][:, i_now + k].numpy(), d["tss_ms"][t])
        np.testing.assert_allclose(m["raw_serv"][:, i_now + k].numpy(), d["serving_true"][t, u])
        assert np.array_equal(m["obs_drop"][:, i_now + k].numpy(), d["obs_drop"][t, u])
    # the observable drop state is stage 1's obs_drop_now (label rule on the reported SNR)
    assert np.array_equal(d["obs_drop"], D.snr_drop_blockage(d["serving_obs"], D.DT_MS))


def test_targets_match_split_targets():
    sp, bank = _val()
    sel = _pick(sp, seed=1)
    x, tg, m = Q.batch(bank, torch.from_numpy(sp.index[sel]))
    assert x.shape == (len(sel), D.WINDOW, Q.N_STEP_FEATURES) and torch.isfinite(x).all()
    d, u, t = sp.runs[0], sp.index[sel, 1], sp.index[sel, 2]
    for j, h in enumerate(D.HORIZONS_MS):
        ref = sp.targets(h)
        assert np.array_equal(tg["drop"][:, j].numpy(), ref["drop"][sel])
        assert np.array_equal(tg["beam"][:, j].numpy(), ref["beam"][sel])
        np.testing.assert_allclose(tg["snr"][:, j].numpy(),
                                   ref["serving_snr"][sel] - d["serving_obs"][t, u], atol=1e-4)
        np.testing.assert_allclose(tg["snr"][:, 3 + j].numpy(),
                                   ref["best_snr"][sel] - d["sweep_obs"][t, u].max(1), atol=1e-4)
    order = F.sweep_order(d["sweep_obs"][t, u], d["serving_beam"][t, u])[:, :Q.TOPK]
    assert np.array_equal(tg["cand"].numpy(), order)


def test_features_scene_independent():
    """Without the absolute block, a global SNR shift that keeps every beam's detection
    state changes no input (only relative values, deltas, positions and timing)."""
    sp, bank = _val()
    sel = _pick(sp, n=500, seed=2)
    idx = torch.from_numpy(sp.index[sel])
    m = Q.measure(bank, idx)
    m2 = dict(m, sweep_obs=torch.where(m["sweep_obs"] >= D.DETECT_DB, m["sweep_obs"] + 3,
                                       m["sweep_obs"]),
              serving_obs=torch.where(m["serving_obs"] >= D.DETECT_DB, m["serving_obs"] + 3,
                                      m["serving_obs"]))
    keep = ((m["serving_obs"] >= D.DETECT_DB).all(1))
    a, b = Q.step_features(m)[keep], Q.step_features(m2)[keep]
    assert torch.allclose(a, b, atol=1e-5)
    assert Q.step_features(m, absolute=True).shape[2] == Q.N_STEP_FEATURES + Q.N_ABS_FEATURES


def test_augmented_clips_are_physical():
    sp, bank = _val()
    rng = np.random.default_rng(3)
    idx = bank.train_times(rng, n=2000)
    m = Q.measure(bank, idx, aug=True, rng=rng)
    assert (m["real"][:, 1:] >= m["real"][:, :-1]).all()            # time runs forward
    assert ((m["real"][:, -1] < bank.T) & (m["real"][:, 0] >= 0)).all()
    sw = m["sweep_obs"]
    det = sw >= D.DETECT_DB
    assert torch.equal(sw[~det], torch.full_like(sw[~det], D.FLOOR_DB))
    assert torch.equal(sw, torch.round(sw))
    # between new sweeps the reported vector and beam are held, tss grows by 10 ms
    held = m["new_sweep"][:, 1:] == 0
    assert torch.equal(sw[:, 1:][held], sw[:, :-1][held])
    assert torch.equal(m["serving_beam"][:, 1:][held], m["serving_beam"][:, :-1][held])
    assert torch.equal((m["tss_ms"][:, 1:] - m["tss_ms"][:, :-1])[held],
                       torch.full_like(m["tss_ms"][:, 1:][held], D.DT_MS))
    assert m["tss_ms"].max() > D.SWEEP_MS                         # some sweeps were dropped
    x, tg, _ = Q.batch(bank, idx, aug=True, rng=rng)
    assert torch.isfinite(x).all() and torch.isfinite(tg["snr"]).all()


def test_window_target_matches_split():
    """Onset-window target (no augmentation): torch path = Split.onset_within; the
    tolerance band only zeroes weights of negatives, never flips a label."""
    sp, bank = _val()
    sel = _pick(sp)
    idx = torch.from_numpy(sp.index[sel])
    try:
        Q.TARGET = "window"
        for tol in (0, 2):
            Q.WINDOW_TOL = tol
            _, tg, _ = Q.batch(bank, idx)
            for j, h in enumerate(D.HORIZONS_MS):
                ref = sp.onset_within(h)[sel]
                assert np.array_equal(tg["drop"][:, j].numpy(), ref), (tol, h)
                w = tg["drop_w"][:, j].numpy()
                assert np.all(w[ref == 1] == 1)
                if tol == 0:
                    assert np.all(w == 1)
    finally:
        Q.TARGET, Q.WINDOW_TOL = "exact", 0

def test_hand_features_causal_and_batched():
    """Hybrid inputs: the stage-1 features at t do not depend on anything after t, and a
    hand batch carries them (standardized) as the last per-step channels."""
    import copy
    import features as F
    sp, bank = _val()
    d = sp.runs[0]
    t = 600
    e = copy.deepcopy(d)
    rng = np.random.default_rng(0)
    for k in ("serving_obs", "sweep_obs", "obs_drop", "obs_gap"):
        e[k][t + 1:] = rng.normal(0, 20, e[k][t + 1:].shape).astype(e[k].dtype)
    e["serving_beam"][t + 1:] = rng.integers(0, D.N_BEAM, e["serving_beam"][t + 1:].shape)
    fa, fb = F.run_features(d), F.run_features(e)
    for k in fa:
        assert np.allclose(np.asarray(fa[k])[: t + 1], np.asarray(fb[k])[: t + 1]), k
    names = Q.hand_names("abs", list(fa))
    b = Q.Bank([sp])
    mean, std = b.add_hand([sp], names)
    idx = torch.from_numpy(sp.index[_pick(sp, 64)])
    x0, _, _ = Q.batch(b, idx)
    x1, _, _ = Q.batch(b, idx, hand=True)
    assert x1.shape[2] == x0.shape[2] + len(names)
    assert torch.equal(x1[:, :, :x0.shape[2]], x0)
    r, u, tt = idx[0].tolist()
    ref = (np.asarray([np.asarray(fa[k])[tt, u] for k in names]) - mean) / std
    assert np.allclose(x1[0, -1, x0.shape[2]:].numpy(), ref, atol=2e-2)

if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("PASS", name)
    print(f"{n}/{n} passed")
