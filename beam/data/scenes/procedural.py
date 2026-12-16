"""Procedural urban street canyons as Sionna RT scenes, reproducible from a scene seed.

A scene is named ``gen_<scene_seed>`` (e.g. ``gen_1003``). Everything is derived from the
seed with numpy's default_rng, so Kaggle, Colab and the local pre-flight checks build the
same geometry; the meshes are written on demand to a cache directory and never committed.

Layout (local street frame = scene frame: x along the street, y across, z up):
  * one straight street, facade-to-facade width W ~ U(12, 30) m, buildings x in
    [-STREET_HALF, STREET_HALF]; ground plane (concrete) beyond them;
  * cross streets: gaps of 10-20 m on BOTH sides every 50-90 m; inside a block,
    buildings 15-60 m long, alleys 0-4 m, setback 0-1.5 m behind the facade line;
    height 8-40 m, depth 12-30 m; facade material per building from the ITU
    concrete / glass / brick (closed boxes, one PLY per material);
  * sidewalks s ~ U(2.5, min(5, W/4)) m wide, carriageway half-width c = W/2 - s with
    max(1, floor(c / 3.25)) lanes per direction; the bus lane is the kerb-side lane
    with p 0.7 (else any), the truck lane any (opposite direction on the other side of the centre line, as in the canyon);
  * UEs: a line inside each sidewalk; 6 of 8 on the far sidewalk (config `sidewalk_y`),
    2 on the gNB side (`sidewalk_y_neg`);
  * gNB: facade-mounted (0.6 m off the facade line, as in the canyon, p 0.6) or on a
    kerb pole, x offset U(-40, 40) m, height U(6, 15) m; the layout (lanes, UE sidewalk
    y, mount) is redrawn until a bus on a far-side lane can block the LOS of the
    far-side UEs (the pre-flight lane check, `blockable_height`); if none fits, the
    height is redrawn, so narrow streets get lower gNBs;
  * gNB side: drawn on -y, then the whole layout (buildings, gNB, UE lines, lanes and
    driving directions) is mirrored y -> -y with p 0.5, so the gNB is on +y in about
    half the scenes; the gNB array always faces +x (no yaw), so mirroring flips the
    direction in which blockages move across the beam map;
  * bus and truck length / width / height each scaled by U(0.85, 1.15) per scene.
Deliberately absent: roundabouts, open plazas, curved streets (etoile is the held-out
test scene) and any built-in Sionna scene (munich is the shift-validation scene).
"""
import json
import os
import shutil
import tempfile

import numpy as np

GEN_VERSION = 2           # bump when the sampling below changes (cache key, HDF5 attr)
RNG_STREAM = 1            # seed stream of sample_street; v2 = v1 draws + the mirror draw
PREFIX = "gen_"
STREET_HALF = 110.0       # buildings along x in [-110, 110]
FLOOR_HALF_X = 125.0
FLOOR_MARGIN_Y = 35.0     # ground plane extends this far behind each facade line
MATERIALS = ("concrete", "glass", "brick")
MATERIAL_P = (0.4, 0.3, 0.3)
THICKNESS = 0.1           # as in the built-in canyon
UE_HEIGHT = 1.5
LANE_W = 3.25
# base blocker sizes, as in beam/data/pilot.yaml
BUS = dict(len=12.0, width=2.5, height=3.4)
TRUCK = dict(len=10.0, width=2.6, height=4.0)
LOS_MARGIN = 0.3          # LOS must cross the lane at least this far below the roof


def is_procedural(name):
    return isinstance(name, str) and name.startswith(PREFIX)


def scene_name(scene_seed):
    return f"{PREFIX}{int(scene_seed):04d}"


def scene_seed(name):
    assert is_procedural(name), name
    return int(name[len(PREFIX):])


def blockable_height(y_tx, y_ue, lane_y, h_roof):
    """Highest gNB for which the LOS gNB -> UE crosses y = lane_y below h_roof - margin.

    The LOS height at the lane depends only on the across-street fraction
    f = (lane_y - y_tx) / (y_ue - y_tx): z = h - (h - UE_HEIGHT) f.
    """
    f = (lane_y - y_tx) / (y_ue - y_tx)
    if not 0.0 < f < 1.0:
        return -np.inf
    return (h_roof - LOS_MARGIN - UE_HEIGHT * f) / (1.0 - f)


def _buildings(rng, cross):
    """Building boxes on both sides: dicts side (+1/-1), x0, x1, setback, depth, h, mat."""
    out = []
    for side in (+1, -1):
        x = -STREET_HALF
        for cx, cw in cross + [(STREET_HALF, 0.0)]:
            block_end = cx - cw / 2
            while x < block_end - 5.0:
                L = min(rng.uniform(15.0, 60.0), block_end - x)
                if L >= 5.0:
                    out.append(dict(
                        side=side, x0=float(x), x1=float(x + L),
                        setback=float(rng.uniform(0.0, 1.5) if rng.random() < 0.5 else 0.0),
                        depth=float(rng.uniform(12.0, 30.0)),
                        h=float(rng.uniform(8.0, 40.0)),
                        mat=str(rng.choice(MATERIALS, p=MATERIAL_P))))
                x += L + (rng.uniform(0.0, 4.0) if rng.random() < 0.5 else 0.0)
            x = cx + cw / 2
    return out


def sample_street(seed):
    """All parameters of scene `seed` (a JSON-serialisable dict)."""
    # stream id 1 = the version-1 draws; version 2 only appends the mirror draw, so every
    # scene keeps its version-1 geometry (reflected y -> -y when mirrored)
    rng = np.random.default_rng([RNG_STREAM, int(seed)])
    W = float(rng.uniform(12.0, 30.0))
    s = float(rng.uniform(2.5, max(2.5, min(5.0, W / 4, W / 2 - 3.4))))
    c = W / 2 - s
    # cross streets (both sides), first one somewhere in the first 90 m
    cross, x = [], -STREET_HALF + rng.uniform(20.0, 90.0)
    while x < STREET_HALF - 20.0:
        cross.append((float(x), float(rng.uniform(10.0, 20.0))))
        x += rng.uniform(50.0, 90.0)
    buildings = _buildings(rng, cross)
    n_lanes = max(1, int(c // LANE_W))
    gx = float(rng.uniform(-40.0, 40.0))
    # blocker sizes and gNB height first, then a layout in which a bus can still block the
    # +y UEs; narrow streets cannot host a tall blockable gNB (nor a small bus with a 6 m
    # gNB), so sizes and height are redrawn if no layout fits (the width, street and buildings never are)
    for _ in range(500):
        scale = {k: {d: float(v * rng.uniform(0.85, 1.15)) for d, v in base.items()}
                 for k, base in (("bus", BUS), ("truck", TRUCK))}
        w_max = max(scale["bus"]["width"], scale["truck"]["width"])
        h_roof = min(scale["bus"]["height"], scale["truck"]["height"])
        lo, hi = w_max / 2 + 0.15, c - w_max / 2 - 0.15
        if lo > hi:
            continue
        gz = float(rng.uniform(6.0, 15.0))
        for _ in range(100):
            # bus lane: kerb-side lane with p 0.7 (bus stops), else any; truck: any
            k_bus = n_lanes - 1 if rng.random() < 0.7 else rng.integers(n_lanes)
            lanes = [float(np.clip((k + 0.5) * c / n_lanes, lo, hi))
                     for k in (k_bus, rng.integers(n_lanes))]     # bus, truck
            ue_plus = float(W / 2 - rng.uniform(0.6, s - 0.5))
            ue_neg = float(-(W / 2 - rng.uniform(0.6, s - 0.5)))
            mount = "facade" if rng.random() < 0.6 else "pole"
            gy = float(-W / 2 + 0.6 if mount == "facade" else -c - rng.uniform(0.3, 0.8))
            h_cap = max(blockable_height(gy, ue_plus, ly, h_roof) for ly in lanes)
            if gz <= h_cap:
                break
        else:
            continue
        break
    else:
        raise RuntimeError(f"scene {seed}: no blockable gNB placement found")
    # gNB side: mirror the whole layout (y -> -y) in half of the scenes, drawn last so the
    # rest of the scene does not depend on it. The array still faces +x, so the far-side
    # blockage now sweeps the beam map the other way; lanes and driving directions mirror
    # too (the +x-moving vehicles drive at -lane_y).
    m = -1.0 if rng.random() < 0.5 else 1.0
    for b in buildings:
        b["side"] = int(m * b["side"])
    return dict(gen_version=GEN_VERSION, seed=int(seed), width=W, sidewalk=s,
                carriageway_half=c, n_lanes_per_dir=n_lanes, cross_streets=cross,
                buildings=buildings, bus=scale["bus"], truck=scale["truck"],
                mirrored=bool(m < 0),
                bus_lane_y=m * lanes[0], truck_lane_y=m * lanes[1],
                sidewalk_y=m * ue_plus, sidewalk_y_neg=m * ue_neg,
                gnb=dict(x=gx, y=m * gy, z=gz, mount=mount, h_cap=float(h_cap),
                         side="+y" if m < 0 else "-y"))


def placement(name):
    """Config keys (beam/data/pilot.yaml names) for scene `name`."""
    p = sample_street(scene_seed(name))
    ue_x = [-STREET_HALF + 25.0, STREET_HALF - 25.0]      # [-85, 85] as in the canyon
    return dict(tx_pos=[p["gnb"]["x"], p["gnb"]["y"], p["gnb"]["z"]],
                ue_x_range=ue_x, bus_x_range=ue_x,
                sidewalk_y=p["sidewalk_y"], sidewalk_y_neg=p["sidewalk_y_neg"],
                bus_lane_y=p["bus_lane_y"], truck_lane_y=p["truck_lane_y"],
                bus_len=p["bus"]["len"], bus_width=p["bus"]["width"],
                bus_height=p["bus"]["height"], truck_len=p["truck"]["len"],
                truck_width=p["truck"]["width"], truck_height=p["truck"]["height"],
                ue_height=UE_HEIGHT, street_frame=None)


# --------------------------------------------------------------------------- #
# meshes
# --------------------------------------------------------------------------- #
# unit-box corners and outward (counter-clockwise seen from outside) triangles
_CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
_TRIS = np.array([[0, 2, 1], [1, 2, 3],      # bottom (z=0), normal -z
                  [4, 5, 6], [5, 7, 6],      # top, +z
                  [0, 1, 4], [1, 5, 4],      # y=0, -y
                  [2, 6, 3], [3, 6, 7],      # y=1, +y
                  [0, 4, 2], [2, 4, 6],      # x=0, -x
                  [1, 3, 5], [3, 7, 5]])     # x=1, +x


def building_box(b, W):
    """(min corner, max corner) of building b."""
    near = W / 2 + b["setback"]
    y0, y1 = (near, near + b["depth"]) if b["side"] > 0 else (-near - b["depth"], -near)
    return np.array([b["x0"], y0, 0.0]), np.array([b["x1"], y1, b["h"]])


def _write_ply(path, verts, faces):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 f"element face {len(faces)}\nproperty list uchar int vertex_indices\n"
                 "end_header\n").encode())
        f.write(np.asarray(verts, "<f4").tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, faces
        f.write(rec.tobytes())


def write_scene(p, out_dir):
    """Write meshes/*.ply + scene.xml + params.json for parameters p; return the XML path."""
    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    shapes = []
    for mat in MATERIALS:
        boxes = [building_box(b, p["width"]) for b in p["buildings"] if b["mat"] == mat]
        if not boxes:
            continue
        verts = np.concatenate([lo + _CORNERS * (hi - lo) for lo, hi in boxes])
        faces = np.concatenate([_TRIS + 8 * i for i in range(len(boxes))])
        _write_ply(os.path.join(out_dir, "meshes", f"buildings_{mat}.ply"), verts, faces)
        shapes.append((f"buildings_{mat}", mat))
    fy = p["width"] / 2 + FLOOR_MARGIN_Y
    floor = np.array([[-FLOOR_HALF_X, -fy, 0], [FLOOR_HALF_X, -fy, 0],
                      [FLOOR_HALF_X, fy, 0], [-FLOOR_HALF_X, fy, 0]], float)
    _write_ply(os.path.join(out_dir, "meshes", "floor.ply"), floor, [[0, 1, 2], [0, 2, 3]])
    shapes.append(("floor", "concrete"))
    mats = "".join(
        f'\t<bsdf type="itu-radio-material" id="{m}">\n'
        f'\t\t<string name="type" value="{m}"/>\n'
        f'\t\t<float name="thickness" value="{THICKNESS}"/>\n\t</bsdf>\n' for m in MATERIALS)
    shp = "".join(
        f'\t<shape type="ply" id="mesh-{n}">\n'
        f'\t\t<string name="filename" value="meshes/{n}.ply"/>\n'
        f'\t\t<boolean name="face_normals" value="true"/>\n'
        f'\t\t<ref id="{m}" name="bsdf"/>\n\t</shape>\n' for n, m in shapes)
    xml = os.path.join(out_dir, "scene.xml")
    with open(xml, "w") as f:
        f.write(f'<scene version="2.1.0">\n{mats}{shp}</scene>\n')
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(p, f, indent=1)
    return xml


def cache_root():
    return os.environ.get("BEAMSLICE_SCENE_CACHE",
                          os.path.join(tempfile.gettempdir(), "beamslice_scenes"))


def scene_xml(name, root=None):
    """Path of scene `name`'s XML, building it in the cache on first use.

    Built in a temporary sibling directory and renamed into place, so concurrent workers
    (one per GPU) never read a half-written scene.
    """
    d = os.path.join(root or cache_root(), f"v{GEN_VERSION}", name)
    xml = os.path.join(d, "scene.xml")
    if not os.path.isfile(xml):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=name + ".", dir=os.path.dirname(d))
        write_scene(sample_street(scene_seed(name)), tmp)
        try:
            os.rename(tmp, d)
        except OSError:                     # another worker won the race
            shutil.rmtree(tmp, ignore_errors=True)
    return xml


def summary(name):
    """One-line description (for logs and the plan table)."""
    p = sample_street(scene_seed(name))
    g = p["gnb"]
    hs = [b["h"] for b in p["buildings"]]
    mats = {m: sum(b["mat"] == m for b in p["buildings"]) for m in MATERIALS}
    return (f"{name}: W {p['width']:.1f} m, sidewalk {p['sidewalk']:.1f}, "
            f"{p['n_lanes_per_dir']} lane(s)/dir, {len(p['cross_streets'])} cross st, "
            f"{len(hs)} bldg h {min(hs):.0f}-{max(hs):.0f} m {mats}, gNB {g['side']} {g['mount']} "
            f"x {g['x']:+.0f} h {g['z']:.1f} (cap {min(g['h_cap'], 99):.1f})")


if __name__ == "__main__":
    import sys
    for a in sys.argv[1:] or ["gen_1000"]:
        print(summary(a if is_procedural(a) else scene_name(a)))
