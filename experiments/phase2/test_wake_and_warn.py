#!/usr/bin/env python3
"""Hand-made cases for wake_and_warn.py. Run: python experiments/phase2/test_wake_and_warn.py"""
import numpy as np

import wake_and_warn as W

T, U = 6000, 2
C = W.CONF["A1"]


def case(on=1000, n=50, obs_from=None):
    low = np.zeros((T, U), bool); low[on:on + n, 0] = True
    obs = np.zeros((T, U), bool); obs[obs_from or on:on + n, 0] = True
    return dict(low=low, obs=obs, ok2=np.ones((T, U), bool), score={"k": np.full((T, U), -np.inf)})


x = case()
one, _ = W.serve(x, np.zeros((T, U), bool), 68, C)
assert one["n_int"] == 1 and one["dur"] == 500 and one["wakes"] == 0 and one["viol"] == 5
r, d = W.serve(x, W.react(x, 20), 68, C)                    # 10 ms reaction + 70 ms (7 steps) wake-up
assert d == [80] and r["wakes"] == 1 and r["false_wakes"] == 0 and r["viol"] == 1
on, d = W.serve(x, W.react(x, 20), 0, C, always=True)
assert d == [10], d
o, d = W.serve(x, W.oracle(x, 68), 68, C)
assert d == [] and o["wakes"] == 1 and o["false_wakes"] == 0
assert abs(on["energy"] / 5800 - W.avg(38, 1, 20)) < 0.1 and r["energy"] < 0.25 * on["energy"]
# asleep all the time = the average sleep power
assert abs(one["energy"] / 5800 - C["sleep"]) < 1e-9
# alarm 150 ms before the loss, held 200 ms: warned >= 100 ms ahead, not >= 200 ms
x["score"]["k"][985, 0] = 1.0
s = W.warn_stats(x, W.alarms(x, "k", 0.5, 20))
assert s["ev"] == 1 and s["w100"] == 1 and s["w200"] == 0 and s["fa"] == 0 and s["ep"] == 1
x["score"]["k"][3000, 1] = 1.0                                # false alarm of the other robot
s = W.warn_stats(x, W.alarms(x, "k", 0.5, 20))
assert s["fa"] == 1 and abs(s["min"] - 2 * 58 / 60) < 1e-9
dur = 0.21; assert abs(s["t_false"] - dur ** 2 / 1.5) < 1e-9 and abs(s["t_false_min2"] - 2.0) < 1e-9
r2, _ = W.serve(x, W.alarms(x, "k", 0.5, 20) | W.react(x, 20), 68, C)
assert r2["n_int"] == 0 and r2["wakes"] == 2 and r2["false_wakes"] == 1
# a warning stays up during a measured drop that leads to the outage
y = case(obs_from=950); y["score"]["k"][940, 0] = 1.0
s = W.warn_stats(y, W.alarms(y, "k", 0.5, 20)); assert s["w200"] == 1
# interpolation
assert abs(W.at_fa(np.array([0, .5, 1.5]), np.array([0, 10, 30.]), 1.0) - 20) < 1e-9
print("ok")
