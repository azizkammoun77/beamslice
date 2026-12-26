#!/usr/bin/env python3
"""Unit tests for the procedural street generator (beam/data/scenes/procedural.py).

Geometry only (no Sionna): determinism, layout invariants over many seeds, valid PLY
files, disjoint plan. The ray-traced checks are beam/tests/preflight_positions.py.

Run: python beam/tests/test_procedural.py   (or pytest)
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, os.path.join(HERE, "..", "colab"))
from scenes import procedural as P  # noqa: E402

SEEDS = range(1000, 1500)


def test_deterministic_and_seed_dependent():
    a, b, c = P.sample_street(1007), P.sample_street(1007), P.sample_street(1008)
    assert a == b
    assert a != c


def test_layout_invariants():
    for seed in SEEDS:
        p = P.sample_street(seed)
        W, s, c, g = p["width"], p["sidewalk"], p["carriageway_half"], p["gnb"]
        m = -1.0 if p["mirrored"] else 1.0         # checks below in the un-mirrored frame
        gy, ue_far, ue_near = m * g["y"], m * p["sidewalk_y"], m * p["sidewalk_y_neg"]
        lanes = [m * p["bus_lane_y"], m * p["truck_lane_y"]]
        assert 12 <= W <= 30 and 2.5 <= s <= 5.0 and abs(c - (W / 2 - s)) < 1e-9
        assert 6.0 <= g["z"] <= 15.0 and -40 <= g["x"] <= 40 and g["z"] <= g["h_cap"]
        assert -W / 2 < gy < -c                              # on the gNB-side sidewalk
        assert g["side"] == ("+y" if p["mirrored"] else "-y") and (g["y"] > 0) == p["mirrored"]
        w = max(p["bus"]["width"], p["truck"]["width"])
        for ly in lanes:                                     # whole vehicle on the road
            assert w / 2 < ly and ly + w / 2 < c, (seed, ly, c)
        assert c < ue_far < W / 2 and -W / 2 < ue_near < -c
        for k, base in (("bus", P.BUS), ("truck", P.TRUCK)):
            for d, v in base.items():
                assert 0.85 * v - 1e-9 <= p[k][d] <= 1.15 * v + 1e-9
        # blockable: the LOS to a far-side UE crosses some far-side lane below the roof
        roof = min(p["bus"]["height"], p["truck"]["height"])
        z = [g["z"] - (g["z"] - P.UE_HEIGHT) * (ly - gy) / (ue_far - gy) for ly in lanes]
        assert min(z) <= roof - P.LOS_MARGIN + 1e-9, (seed, z, roof)
        # buildings never enter the street and do not overlap on one side
        for side in (+1, -1):
            bs = sorted((b for b in p["buildings"] if b["side"] == side), key=lambda b: b["x0"])
            for b, nxt in zip(bs, bs[1:]):
                assert b["x1"] <= nxt["x0"] + 1e-9
            for b in bs:
                lo, hi = P.building_box(b, W)
                assert (lo[1] >= W / 2 - 1e-9) if side > 0 else (hi[1] <= -W / 2 + 1e-9)
                assert -P.STREET_HALF - 1e-9 <= lo[0] < hi[0] <= P.STREET_HALF + 1e-9
                assert 8 <= b["h"] <= 40 and b["mat"] in P.MATERIALS
        # cross streets: no building of either side overlaps the gap
        for cx, cw in p["cross_streets"]:
            assert all(b["x1"] <= cx - cw / 2 + 1e-9 or b["x0"] >= cx + cw / 2 - 1e-9
                       for b in p["buildings"])


def test_mirroring():
    ps = [P.sample_street(seed) for seed in SEEDS]
    frac = np.mean([p["mirrored"] for p in ps])
    assert 0.4 < frac < 0.6, frac
    for p in ps:
        # far-side UEs and the gNB on opposite sides; +x vehicles on the far side's half
        # in the un-mirrored layout, i.e. the lane sign follows the far side
        assert p["sidewalk_y"] * p["gnb"]["y"] < 0 and p["sidewalk_y_neg"] * p["gnb"]["y"] > 0
        assert p["bus_lane_y"] * p["sidewalk_y"] > 0 and p["truck_lane_y"] * p["sidewalk_y"] > 0
    # a mirrored scene has buildings on both sides, and box y follows the flipped side
    a = next(p for p in ps if p["mirrored"])
    sides = [b["side"] for b in a["buildings"]]
    assert sides.count(1) > 0 and sides.count(-1) > 0
    lo, hi = P.building_box(a["buildings"][0], a["width"])
    assert (lo[1] > 0) == (a["buildings"][0]["side"] > 0)


def test_ply_and_xml():
    with tempfile.TemporaryDirectory() as d:
        xml = P.write_scene(P.sample_street(1003), d)
        text = open(xml).read()
        for m in P.MATERIALS:
            assert f'id="{m}"' in text
        p = P.sample_street(1003)
        for name in os.listdir(os.path.join(d, "meshes")):
            raw = open(os.path.join(d, "meshes", name), "rb").read()
            head, body = raw.split(b"end_header\n", 1)
            nv = int(head.split(b"element vertex ")[1].split(b"\n")[0])
            nf = int(head.split(b"element face ")[1].split(b"\n")[0])
            assert len(body) == nv * 12 + nf * 13
            if name.startswith("buildings_"):
                mat = name[len("buildings_"):-4]
                assert nv == 8 * sum(b["mat"] == mat for b in p["buildings"])
                assert nf == 12 * sum(b["mat"] == mat for b in p["buildings"])


def test_outward_normals():
    C, ctr = P._CORNERS, P._CORNERS.mean(0)
    for a, b, c in P._TRIS:
        n = np.cross(C[b] - C[a], C[c] - C[a])
        assert np.dot(n, (C[a] + C[b] + C[c]) / 3 - ctr) > 0


def test_plan_disjoint():
    import run_plan
    run_plan.check_disjoint()
    tr = set(run_plan.TRAIN_GEN.values())
    va = set(run_plan.VAL_GEN.values())
    tr2 = set(run_plan.TRAIN_GEN2.values())
    assert len(tr) == 20 and len(va) == 5 and not tr & va
    assert len(tr2) == 20 and not tr2 & (tr | va)
    builtin = {sc for _, sc, _ in run_plan.PLAN if isinstance(sc, str)}
    assert not any(P.is_procedural(s) for s in builtin)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
