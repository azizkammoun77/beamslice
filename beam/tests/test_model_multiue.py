#!/usr/bin/env python3
"""Leakage and structure tests for the multi-UE stage-2 model (stage2.Net "tcnx": a TCN
per UE + attention across the UEs of one run at one time step).

- The future of ANY UE (every series of the bank after t, all UEs) must not change the
  outputs at t, with and without augmentation.
- Groups are independent: changing the data between two groups' times changes the later
  group only.
- The cross-UE attention is live (the past of UE 1 changes the output of UE 0) and
  permutation-equivariant (no positions, no UE ids).
- predict() groups and un-groups rows correctly.
Needs data/raw/beam/full (one val run).

Run: python beam/tests/test_model_multiue.py   (or pytest)
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
import data as D  # noqa: E402
import seq as Q  # noqa: E402
import stage2 as S2  # noqa: E402

_CACHE = {}
SERIES = Q.Bank.SERIES


def _setup():
    if "v" not in _CACHE:
        sp = D.load_split("val", max_runs=1)
        bank = Q.Bank([sp])
        torch.manual_seed(0)
        net = S2.Net("tcnx", Q.N_STEP_FEATURES, bank.U).eval()
        _CACHE["v"] = (sp, bank, net)
    return _CACHE["v"]


def _groups(bank, times, run=0):
    """Index rows [len(times) * U, 3]: every UE of `run` at each time, group-major."""
    return torch.tensor([[run, u, t] for t in times for u in range(bank.U)], dtype=torch.long)


def _perturbed(bank, after, before=None, ues=None, seed=1):
    """Copy of the bank with every series replaced by noise at steps in (after, before]."""
    b = copy.deepcopy(bank)
    g = torch.Generator().manual_seed(seed)
    sl = slice(after + 1, None if before is None else before + 1)
    us = slice(None) if ues is None else ues
    for k in SERIES:
        x = getattr(b, k)
        part = x[:, sl][:, :, us]
        if x.dtype.is_floating_point:
            noise = torch.randn(part.shape, generator=g) * 20
        else:
            noise = torch.randint(0, 2 if k == "drop" else D.N_BEAM, part.shape, generator=g)
        x[:, sl, us] = noise.to(x.dtype)
    return b


def _out(net, bank, idx, aug=False, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, _, _ = Q.batch(bank, idx, aug=aug, rng=rng, tie=bank.U)
    with torch.no_grad():
        o = net(x)
    return torch.cat([o["drop"], o["beam"].flatten(1), o["snr"]], 1)


def test_future_of_any_ue_does_not_change_outputs():
    _, bank, net = _setup()
    t = 400
    idx = _groups(bank, [t, t - 7, t - 50])          # all groups at or before t
    fut = _perturbed(bank, after=t)                   # every UE, every series, after t
    for aug in (False, True):
        a, b = _out(net, bank, idx, aug), _out(net, fut, idx, aug)
        assert torch.equal(a, b), f"future leaks into t (aug={aug})"


def test_groups_are_independent():
    _, bank, net = _setup()
    ta, tb = 300, 420
    idx = _groups(bank, [ta, tb])
    mid = _perturbed(bank, after=ta, before=tb)        # data between the two times
    a, b = _out(net, bank, idx), _out(net, mid, idx)
    U = bank.U
    assert torch.equal(a[:U], b[:U]), "a later group's data reached an earlier group"
    assert not torch.allclose(a[U:], b[U:]), "the later group should see its own past"


def test_cross_ue_attention_live_and_equivariant():
    _, bank, net = _setup()
    t, U = 400, bank.U
    idx = _groups(bank, [t])
    a = _out(net, bank, idx)
    other = _perturbed(bank, after=t - 60, before=t, ues=slice(1, 2))   # UE 1's past only
    b = _out(net, other, idx)
    assert not torch.allclose(a[0], b[0]), "UE 0 should depend on UE 1's measurements"
    perm = torch.tensor(np.random.default_rng(3).permutation(U))
    c = _out(net, bank, idx[perm])
    assert torch.allclose(a[perm], c, atol=1e-5), "outputs must permute with the UEs"


def test_predict_groups_and_restores_order():
    sp, bank, net = _setup()
    rows = torch.from_numpy(np.flatnonzero(bank.index[:, 2].numpy() % 97 == 0))
    p, rk, _, _ = S2.predict(net, sp, bank, False, rows)
    idx = bank.index[rows]
    for t in np.unique(idx[:, 2].numpy())[:3]:
        m = np.flatnonzero(idx[:, 2].numpy() == t)
        order = m[np.argsort(idx[m, 1].numpy())]
        direct = torch.sigmoid(_out(net, bank, idx[order])[:, :len(Q.H_STEPS)]).numpy()
        assert np.allclose(p[order], direct, atol=1e-5)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("PASS", name)
    print(f"{n}/{n} passed")
