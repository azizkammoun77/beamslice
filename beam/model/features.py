"""Hand-crafted causal features for the baselines and LightGBM.

Every feature at step t uses only the realistic inputs at steps <= t (serving_obs,
sweep_obs, serving_beam, tss_ms) and at most WINDOW-1 steps back.
"""
import numpy as np

from data import FLOOR_DB, N_AZ, WINDOW, beam_az_el, snr_drop_blockage, DT_MS

ROLL_W = (5, 10, 20, 50, 100)         # 50 ms .. 1 s
SLOPE_W = (5, 10, 20, 50)
LAGS = (1, 2, 5, 10, 20, 50, 99)
SWEEP_LAGS = (10, 20, 50)             # 100/200/500 ms back = 5/10/25 sweeps


def _lag(x, k):
    """x[t-k] with the first k steps edge-padded (never sampled: t >= WINDOW-1)."""
    out = np.empty_like(x)
    out[k:] = x[:-k]
    out[:k] = x[:1]
    return out


def _windows(x, w):
    """[T, U, w] trailing windows ending at t (inclusive); first w-1 rows edge-padded."""
    pad = np.concatenate([np.repeat(x[:1], w - 1, axis=0), x], axis=0)
    return np.lib.stride_tricks.sliding_window_view(pad, w, axis=0)


def slope(x, w):
    """Least-squares slope (dB per 10 ms step) of x over the trailing w steps."""
    win = _windows(x, w)
    i = np.arange(w, dtype=np.float32) - (w - 1) / 2
    return (win * i).sum(-1) / (i ** 2).sum()


def run_features(d):
    """Dict name -> [T, U] float32 for one processed run."""
    s = d["serving_obs"]
    sw = d["sweep_obs"]
    sb = d["serving_beam"].astype(np.int64)
    T, U = s.shape
    f = {"serving": s, "tss_ms": np.broadcast_to(d["tss_ms"][:, None], (T, U))}

    for k in LAGS:
        f[f"d_serving_{k}"] = s - _lag(s, k)
    for w in ROLL_W:
        win = _windows(s, w)
        f[f"mean_{w}"] = win.mean(-1)
        f[f"std_{w}"] = win.std(-1)
        f[f"min_{w}"] = win.min(-1)
        f[f"max_{w}"] = win.max(-1)
        f[f"serving_minus_max_{w}"] = s - f[f"max_{w}"]
    for w in SLOPE_W:
        f[f"slope_{w}"] = slope(s, w)
    f["serving_minus_med_20"] = s - np.median(_windows(_lag(s, 1), 20), -1)
    f["n_floor_100"] = (_windows(s, 100) <= FLOOR_DB).sum(-1)
    # observable drop state: the SNR-drop rule applied to the reported serving SNR
    f["obs_drop_now"] = snr_drop_blockage(s, DT_MS)

    srt = np.sort(sw, axis=2)
    top1, top2 = srt[..., -1], srt[..., -2]
    order = np.argsort(-sw, axis=2, kind="stable")
    b2 = order[..., 1]
    f.update(sweep_top1=top1, sweep_top2=top2, sweep_gap12=top1 - top2,
             sweep_min=srt[..., 0], sweep_mean=sw.mean(2),
             sweep_n_detected=(sw > FLOOR_DB).sum(2),
             serving_minus_top2=s - top2,
             serving_minus_sweep=s - np.take_along_axis(sw, sb[..., None], 2)[..., 0])
    for k in SWEEP_LAGS:
        f[f"top1_trend_{k}"] = top1 - _lag(top1, k)
        f[f"top2_trend_{k}"] = top2 - _lag(top2, k)
    az, el = beam_az_el(sb)
    az2, el2 = beam_az_el(b2)
    f.update(beam=sb, beam_az=az, beam_el=el, beam2_daz=az2 - az, beam2_del=el2 - el)
    ch = np.zeros((T, U), dtype=np.float32)
    ch[1:] = sb[1:] != sb[:-1]
    f["beam_changes_100"] = _windows(ch, 100).sum(-1)
    last = np.zeros((T, U), dtype=np.float32)          # steps since last beam change
    for t in range(1, T):
        last[t] = np.where(ch[t] > 0, 0, np.minimum(last[t - 1] + 1, WINDOW))
    f["since_beam_change"] = last
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in f.items()}


def split_features(split):
    """(X [N, F], names) for the samples of a Split."""
    cols, names = [], None
    for r, d in enumerate(split.runs):
        f = run_features(d)
        names = names or list(f)
        m = split.index[:, 0] == r
        u, t = split.index[m, 1], split.index[m, 2]
        cols.append(np.stack([f[k][t, u] for k in names], 1))
    return np.concatenate(cols), names


def sweep_order(sweep_t, serving_beam):
    """Beams of the held sweep, best first. The serving beam is the best of the last
    sweep (chosen on the unquantized measurement), so it wins ties of the 1 dB report."""
    key = sweep_t + 0.5 * (np.arange(sweep_t.shape[-1]) == serving_beam[..., None])
    return np.argsort(-key, axis=-1, kind="stable")


# --------------------------------------------------------------------------- #
# Beam re-ranking candidates
# --------------------------------------------------------------------------- #
CONTEXT = ["serving", "tss_ms", "slope_5", "slope_10", "slope_20", "d_serving_10",
           "std_20", "serving_minus_sweep", "sweep_gap12", "beam_changes_100",
           "since_beam_change", "sweep_n_detected"]


def candidates(split, X, names, k):
    """Top-k beams of the current held sweep per sample, with per-candidate features.

    Returns (C [N*k, F'], cand_beam [N, k], cand_names).
    """
    ci = [names.index(c) for c in CONTEXT]
    rows, beams = [], []
    for r, d in enumerate(split.runs):
        m = np.flatnonzero(split.index[:, 0] == r)
        u, t = split.index[m, 1], split.index[m, 2]
        sw = d["sweep_obs"]
        cur = sw[t, u]                                            # [n, 64]
        sb = d["serving_beam"][t, u].astype(np.int64)[:, None]
        order = sweep_order(cur, sb[:, 0])[:, :k]                # [n, k]
        val = np.take_along_axis(cur, order, 1)
        serving = d["serving_obs"][t, u][:, None]
        trends = [val - np.take_along_axis(sw[np.maximum(t - L, 0), u], order, 1)
                  for L in (10, 20, 50)]
        az, el = beam_az_el(order)
        saz, sel = beam_az_el(sb)
        rank = np.broadcast_to(np.arange(k), order.shape)
        per = np.stack([rank, val - serving, val - val[:, :1], *trends,
                        az, el, az - saz, el - sel, (order == sb)], -1).astype(np.float32)
        ctx = np.broadcast_to(X[m][:, None, ci], (len(m), k, len(ci)))
        rows.append(np.concatenate([per, ctx], -1).reshape(len(m) * k, -1))
        beams.append(order)
    cand_names = (["rank", "rel_serving", "rel_top1", "trend_10", "trend_20", "trend_50",
                   "az", "el", "daz", "del", "is_serving"] + CONTEXT)
    return np.concatenate(rows), np.concatenate(beams), cand_names
