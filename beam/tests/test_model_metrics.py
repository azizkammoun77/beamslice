#!/usr/bin/env python3
"""Unit tests for beam/model/metrics.py.  Run: python beam/tests/test_model_metrics.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
import data as D  # noqa: E402
import metrics as M  # noqa: E402

T = 6000


def split_with_events(starts, length=100):
    """One run, one UE, drop label = 1 on [s, s+length) for each start."""
    drop = np.zeros((T, 1), np.uint8)
    for s in starts:
        drop[s:s + length] = 1
    return D.Split("val", [dict(serving_obs=np.zeros((T, 1), np.float32), drop=drop)], 1)


def test_event_perfect_and_constant_alarm():
    starts = [1000, 2500, 4000]
    sp = split_with_events(starts)
    t = sp.index[:, 2]
    for h in (10, 20, 30):
        perfect = sp.runs[0]["drop"][t + h, 0] == 1
        e = M.event_metrics(sp, h, perfect)
        assert e["events"] == 3 and e["event_recall"] == 1.0 and e["false_alarms"] == 0, e
        e = M.event_metrics(sp, h, np.zeros(len(t), bool))
        assert e["event_recall"] == 0.0 and e["false_alarms"] == 0
        e = M.event_metrics(sp, h, np.ones(len(t), bool))
        assert e["event_recall"] == 1.0
        assert 50 < e["false_alarms_per_min"] < 61, e      # a constant alarm is penalized
        late = np.zeros(len(t), bool)                       # alarm only after onset - h
        for s in starts:
            late[(t >= s - h + 1) & (t < s + 50)] = True
        assert M.event_metrics(sp, h, late)["event_recall"] == 0.0
    # an isolated alarm far from any drop = 1 false alarm; 2.5 s long = 3
    a = np.zeros(len(t), bool)
    a[(t >= 200) & (t < 210)] = True
    a[(t >= 5000) & (t < 5250)] = True
    assert M.event_metrics(sp, 10, a)["false_alarms"] == 4


def test_thresholds():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
    s = np.array([.1, .2, .3, .4, .5, .6, .7, .8])
    assert M.threshold_max_f1(y, s) == .5
    thr = M.threshold_at_fpr(np.r_[np.zeros(100), 1], np.r_[np.arange(100) / 100, 2], 0.05)
    assert ((np.arange(100) / 100) >= thr).sum() == 5
    assert M.ece(np.array([0, 1, 1, 0]), np.array([0., 1., 1., 0.])) == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} passed")
