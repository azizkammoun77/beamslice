#!/usr/bin/env python3
"""Unit tests for the phase-1.4 dataloader (beam/model/data.py, features.py).

Run: python beam/tests/test_model_data.py   (or pytest)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
import data as D  # noqa: E402
import features as F  # noqa: E402

T, U = 400, 3


def synth(seed=0, T=T, U=U):
    """Smooth per-beam SNR with a bus-like 25 dB drop for UE 0 at steps 200..260."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None, None]
    peak = rng.uniform(0, 63, (1, U, 1)) + 0.02 * t
    b = np.arange(64)[None, None, :]
    v = 50 - 0.5 * (b - peak) ** 2 + rng.normal(0, 0.7, (T, U, 64))
    v[200:260, 0] -= 25
    v[:, 2, 40:] = -73.0                       # undetectable beams
    return v.astype(np.float32)


def test_realistic_floor_and_quantization():
    x = np.array([-73, -20, -6.01, -6.0, -5.6, 0.49, 0.51, 3.5, 12.26, 64.9], np.float32)
    got = D.realistic(x)
    want = np.array([-10, -10, -10, -6, -6, 0, 1, 4, 12, 65], np.float32)
    assert np.array_equal(got, want), got
    d = D.process_run(synth())
    for k in ("serving_obs", "sweep_obs"):
        a = d[k]
        assert np.all(a == np.round(a)), k                     # 1 dB steps
        assert np.all((a >= D.DETECT_DB) | (a == D.FLOOR_DB)), k
    # ground truth is NOT quantized
    assert not np.all(d["best_snr"] == np.round(d["best_snr"]))
    assert not np.all(d["serving_true"] == np.round(d["serving_true"]))


def test_no_future_leakage():
    v = synth()
    rng = np.random.default_rng(1)
    for t0 in (120, 199, 230, 301):
        w = v.copy()
        w[t0 + 1:] = rng.normal(0, 30, w[t0 + 1:].shape)      # scramble the future
        a, b = D.process_run(v), D.process_run(w)
        for k in ("serving_obs", "sweep_obs", "serving_beam", "tss_ms"):
            assert np.array_equal(a[k][:t0 + 1], b[k][:t0 + 1]), (k, t0)
        ca, cb = D.step_channels(a), D.step_channels(b)
        for u in range(U):
            assert np.array_equal(D.window(ca, u, t0), D.window(cb, u, t0)), t0
        fa, fb = F.run_features(a), F.run_features(b)
        for k in fa:
            assert np.array_equal(fa[k][:t0 + 1], fb[k][:t0 + 1]), (k, t0)
        sa = D.Split("val", [a], 1)
        sb = D.Split("val", [b], 1)
        keep = sa.index[:, 2] <= t0
        Xa, names = F.split_features(sa)
        Xb, _ = F.split_features(sb)
        assert np.array_equal(Xa[keep], Xb[keep])
        Ca, Ba, _ = F.candidates(sa, Xa, names, 5)
        Cb, Bb, _ = F.candidates(sb, Xb, names, 5)
        assert np.array_equal(Ba[keep], Bb[keep])
        assert np.array_equal(Ca.reshape(len(sa), 5, -1)[keep], Cb.reshape(len(sb), 5, -1)[keep])


def test_window_is_last_second():
    d = D.process_run(synth())
    ch = D.step_channels(d)
    w = D.window(ch, 1, 150)
    assert w.shape == (D.WINDOW, D.N_CHANNELS)
    assert np.array_equal(w[-1, :, ], ch[150, 1]) and np.array_equal(w[0], ch[51, 1])
    assert np.array_equal(w[:, 0], d["serving_obs"][51:151, 1])


def test_label_alignment():
    runs = [D.process_run(synth(s)) for s in (0, 1)]
    sp = D.Split("val", runs, 1)
    ts = sp.index[:, 2]
    assert ts.min() == D.WINDOW - 1 and ts.max() == T - 1 - D.MAX_H
    assert len(sp) == 2 * U * (T - D.MAX_H - D.WINDOW + 1)
    for h in D.HORIZONS_MS:
        k = D.h_steps(h)
        tg = sp.targets(h)
        for i in np.random.default_rng(h).integers(0, len(sp), 300):
            r, u, t = sp.index[i]
            d = runs[r]
            assert tg["drop"][i] == d["drop"][t + k, u]
            assert tg["beam"][i] == np.argmax(d["beam_snr"][t + k, u])
            assert tg["best_snr"][i] == d["beam_snr"][t + k, u].max()
            assert tg["serving_snr"][i] == d["serving_true"][t + k, u]
            assert np.array_equal(tg["beam_snr"][i], d["beam_snr"][t + k, u])
    # the injected drop (steps 200..259, UE 0) is labelled and seen 10 steps ahead
    tg = sp.targets(100)
    m = (sp.index[:, 0] == 0) & (sp.index[:, 1] == 0)
    t = sp.index[m, 2]
    assert tg["drop"][m][t == 190] == 1 and tg["drop"][m][t == 189] == 0
    assert sp.drop_now()[m][t == 200] == 1 and sp.drop_now()[m][t == 199] == 0
    # train stride
    tr = D.Split("train", runs, D.TRAIN_STRIDE)
    assert np.all(np.diff(tr.index[tr.index[:, 1] == 0][:5, 2]) == D.TRAIN_STRIDE)


def test_normalization_from_train_only():
    train = D.Split("train", [D.process_run(synth(s)) for s in (0, 1)], D.TRAIN_STRIDE)
    val = D.Split("val", [D.process_run(synth(7))], 1)
    nz = D.Normalizer().fit(train)
    ch = np.concatenate([D.step_channels(d)[D.WINDOW - 1:T - D.MAX_H].reshape(-1, D.N_CHANNELS)
                         for d in train.runs])
    assert np.allclose(nz.mean, ch.mean(0), atol=1e-4)
    assert np.allclose(nz.std, np.maximum(ch.std(0), 1e-6), rtol=1e-4, atol=1e-5)
    m0 = nz.mean.copy()
    val.runs[0]["serving_obs"] += 100                      # val changes, stats do not
    assert np.array_equal(nz.mean, m0)
    try:
        D.Normalizer().fit(val)
    except AssertionError:
        pass
    else:
        raise AssertionError("fit on a non-train split must be refused")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} passed")
