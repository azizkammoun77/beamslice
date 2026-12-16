#!/usr/bin/env python3
"""Dataset views, labels and transforms for the phase-1 beam dataset.

The raw HDF5 (beam/data/generate_dataset.py) stores the FULL 64-beam SNR vector at
every 10 ms step. That full vector is GROUND TRUTH for labels/analysis only — a real
gNB does not measure all 64 beams every step. The model inputs are produced here by a
view/transform, so the realism knobs (sweep period, blockage threshold, horizon) can
change WITHOUT regenerating the ray-traced data.

Model inputs (SSB-like):
  * serving_snr_db  : the SNR on the UE's CURRENT (held) beam at every step — the UE
                      monitors its serving beam continuously, so this drops during a
                      blockage even if the last sweep is stale.
  * held_sweep_vec  : the full 64-beam SNR vector from the most recent periodic sweep
                      (every `sweep_period_ms`, default 20 ms), HELD between sweeps.
  * held_best_beam  : the beam chosen at the last sweep.
  * time_since_sweep_ms.

Labels (ground truth, from the full vector):
  * best_beam[t+h], future_snr[t+h]     (beam / link-quality targets)
  * blockage[t+h]  PRIMARY = SNR-drop label (see snr_drop_blockage); los is secondary.
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_run(h5path, run="run_000"):
    import h5py
    with h5py.File(h5path, "r") as h:
        meta = dict(h.attrs)
        g = h[run]
        d = {k: g[k][:] for k in g.keys()}
        d["attrs"] = dict(g.attrs)
        d["meta"] = meta
    return d


# --------------------------------------------------------------------------- #
# PRIMARY blockage label: SNR drop vs a precise recent reference
# --------------------------------------------------------------------------- #
def snr_drop_blockage(best_snr_db, dt_ms, ref_window_ms=200.0, drop_db=10.0,
                      min_history=5, max_hold_ms=3000.0, return_ref=False):
    """Binary blockage label from the best-achievable SNR, held over the whole drop.

    Reference R(t) = MEDIAN of best_snr over the UNBLOCKED samples (label 0) of the
    strictly-causal trailing window [t - ref_window, t) (not including t).
    blockage[t] = 1 iff best_snr[t] < R(t) - drop_db.

    While a drop is in progress the window fills with blocked samples, which are
    excluded, so R stays at its PRE-DROP value until the SNR recovers to within
    drop_db of it. The label therefore covers the whole blockage, not just its first
    ~W/2 (a plain trailing median adapts to the dropped level after ~100 ms).
    If fewer than `min_history` unblocked samples are in the window, R is held from
    the previous step; before any baseline exists (start of run) the label is 0.

    The hold is bounded: after `max_hold_ms` of continuous label (default 3 s, ~2x the
    longest bus/truck blockage) R is re-baselined to the median of ALL samples in the
    window, i.e. the new level, so a permanent drop (UE walks into deep NLOS) is not
    flagged forever. Set max_hold_ms=None to disable.

    best_snr_db is the SNR of the best beam in the codebook at each step (= the
    dataset's `snr_db`), i.e. degradation of the *link itself*, not of a stale beam.

    Shapes: best_snr_db [T] or [T, U] -> same-shaped uint8 label.
    return_ref=True also returns the reference R used at each step (NaN before any
    baseline exists), same shape, float64.
    """
    x = np.asarray(best_snr_db, dtype=np.float64)
    single = x.ndim == 1
    if single:
        x = x[:, None]
    T, U = x.shape
    w = max(1, int(round(ref_window_ms / dt_ms)))
    out = np.zeros((T, U), dtype=np.uint8)
    max_hold = None if max_hold_ms is None else max(1, int(round(max_hold_ms / dt_ms)))
    ref = np.full(U, np.nan)                   # held reference per UE
    run = np.zeros(U, dtype=np.int64)          # consecutive labelled steps before t
    refs = np.full((T, U), np.nan) if return_ref else None
    for t in range(T):
        lo = max(0, t - w)
        for u in range(U):
            clean = x[lo:t, u][out[lo:t, u] == 0]
            if max_hold is not None and run[u] >= max_hold:
                ref[u] = np.median(x[lo:t, u])  # hold expired: re-baseline to new level
            elif clean.size >= min_history:
                ref[u] = np.median(clean)
            if not np.isnan(ref[u]):
                out[t, u] = x[t, u] < ref[u] - drop_db
            run[u] = run[u] + 1 if out[t, u] else 0
        if return_ref:
            refs[t] = ref
    if return_ref:
        return (out[:, 0], refs[:, 0]) if single else (out, refs)
    return out[:, 0] if single else out


# --------------------------------------------------------------------------- #
# SSB-like periodic-sweep model-input view
# --------------------------------------------------------------------------- #
def ssb_sweep_view(beam_snr_db, dt_ms, sweep_period_ms=20.0):
    """Turn the full per-step 64-beam vector into realistic held-sweep inputs.

    At sweep steps (every `sweep_period_ms`) the gNB measures the full codebook and
    picks the best beam; between sweeps that beam and that vector are HELD, while the
    serving-beam SNR keeps being monitored at every step.

    beam_snr_db: [T, U, B]. Returns dict with
      serving_snr_db [T, U], held_sweep_vec [T, U, B], held_best_beam [T, U],
      time_since_sweep_ms [T], is_sweep_step [T] (bool).
    """
    v = np.asarray(beam_snr_db)
    T, U, B = v.shape
    step = max(1, int(round(sweep_period_ms / dt_ms)))
    is_sweep = (np.arange(T) % step) == 0

    held_vec = np.zeros_like(v)
    held_best = np.zeros((T, U), dtype=np.int16)
    tss = np.zeros(T, dtype=np.float32)

    last_vec = v[0]
    last_best = np.argmax(v[0], axis=1).astype(np.int16)
    last_sweep_t = 0
    for t in range(T):
        if is_sweep[t]:
            last_vec = v[t]
            last_best = np.argmax(v[t], axis=1).astype(np.int16)
            last_sweep_t = t
        held_vec[t] = last_vec
        held_best[t] = last_best
        tss[t] = (t - last_sweep_t) * dt_ms

    # serving SNR = SNR on the HELD beam at the *current* step (continuous monitoring)
    serving = np.take_along_axis(v, held_best[:, :, None], axis=2)[:, :, 0].astype(np.float32)
    return dict(serving_snr_db=serving, held_sweep_vec=held_vec.astype(np.float32),
                held_best_beam=held_best, time_since_sweep_ms=tss, is_sweep_step=is_sweep)


# --------------------------------------------------------------------------- #
# Horizon-shifted labels
# --------------------------------------------------------------------------- #
def horizon_label(arr, horizon_ms, dt_ms):
    """Return (label[t] = arr[t + h], valid_mask). h = horizon_ms/dt_ms steps.
    The last h entries have no future and are marked invalid."""
    h = int(round(horizon_ms / dt_ms))
    arr = np.asarray(arr)
    out = np.empty_like(arr)
    valid = np.zeros(arr.shape[0], dtype=bool)
    if h < arr.shape[0]:
        out[:-h] = arr[h:]
        valid[:-h] = True
        out[-h:] = arr[-1]  # pad (masked out by `valid`)
    return out, valid


# --------------------------------------------------------------------------- #
# Label-agreement report
# --------------------------------------------------------------------------- #
def label_disagreement(los_blocked, snr_drop):
    """Fractions comparing the geometric LOS-lost flag and the SNR-drop label.

    Returns a dict of percentages over all UE-steps:
      los_rate, snr_rate, both, los_only (LOS lost but SNR held -> strong reflection),
      snr_only (SNR dropped but LOS present -> fading / beam), agree.
    """
    los = np.asarray(los_blocked).astype(bool).ravel()
    snr = np.asarray(snr_drop).astype(bool).ravel()
    n = los.size
    both = np.sum(los & snr)
    los_only = np.sum(los & ~snr)
    snr_only = np.sum(~los & snr)
    agree = np.sum(los == snr)
    return dict(los_rate=100 * los.mean(), snr_rate=100 * snr.mean(),
                both=100 * both / n, los_only=100 * los_only / n,
                snr_only=100 * snr_only / n, agree=100 * agree / n)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Summarize labels/inputs for one HDF5 run.")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--sweep-ms", type=float, default=20.0)
    ap.add_argument("--drop-db", type=float, default=10.0)
    ap.add_argument("--ref-ms", type=float, default=200.0)
    args = ap.parse_args()

    d = load_run(args.h5)
    dt = float(d["meta"]["dt_ms"])
    snr_drop = snr_drop_blockage(d["snr_db"], dt, args.ref_ms, args.drop_db)
    dis = label_disagreement(d["los_blocked"], snr_drop)
    view = ssb_sweep_view(d["beam_snr_db"], dt, args.sweep_ms)
    print(f"{args.h5}  dt={dt}ms  sweep={args.sweep_ms}ms  drop={args.drop_db}dB ref={args.ref_ms}ms")
    print(f"  SNR-drop blockage : {dis['snr_rate']:.1f}% of UE-steps (PRIMARY)")
    print(f"  LOS-lost (geom)   : {dis['los_rate']:.1f}% (secondary)")
    print(f"  disagree: LOS-only {dis['los_only']:.1f}% | SNR-only {dis['snr_only']:.1f}% "
          f"| both {dis['both']:.1f}% | agree {dis['agree']:.1f}%")
    print(f"  input serving_snr range: {view['serving_snr_db'].min():.1f}..{view['serving_snr_db'].max():.1f} dB")
