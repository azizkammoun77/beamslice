"""Phase 1.4 data: realistic per-UE inputs, horizon targets, samples, normalization.

Inputs at time t use only steps <= t of what a UE/gNB measures (see
docs/phase1-model.md §2): the serving-beam SNR at every step, the held SSB sweep
(64 beams, refreshed every 20 ms) and the serving-beam index, after a measurement floor
and 1 dB quantization. Targets come from the unquantized ground truth.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from dataset import snr_drop_blockage, ssb_sweep_view  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from runspec import (ALL_TRAIN_SPLITS, DEFAULT_ROOT, DEV_TEST_SPLITS, FINAL_SPLIT, SELECT_SPLITS,  # noqa: E402,F401
                     TRAIN_SPLITS, available, data_root)

SPLITS = ["train", "val", "test_seen", "test_cars", "test_etoile"]
EVAL_SPLITS = ["val", "test_seen", "test_cars", "test_etoile"]
# TRAIN_SPLITS, SELECT_SPLITS, DEV_TEST_SPLITS, FINAL_SPLIT, DEFAULT_ROOT, available():
# runspec.py (standard library only)
HORIZONS_MS = (100, 200, 300)
DT_MS = 10.0
WINDOW = 100                      # 1 s of 10 ms steps, t-99 .. t
SWEEP_MS = 20.0
DETECT_DB = -6.0                  # below this a beam is not detected ...
FLOOR_DB = -10.0                  # ... and is reported as this value
QUANT_DB = 1.0                    # RSRP-like reporting step
N_AZ = N_EL = 8
N_BEAM = N_AZ * N_EL
TRAIN_STRIDE = 5
EVAL_STRIDE = 1


def h_steps(h_ms):
    return int(round(h_ms / DT_MS))


MAX_H = max(h_steps(h) for h in HORIZONS_MS)


def realistic(x, detect_db=DETECT_DB, floor_db=FLOOR_DB, quant_db=QUANT_DB):
    """Measurement floor then quantization. Values below `detect_db` are not detected
    and reported as `floor_db`; the rest are rounded to `quant_db` steps."""
    x = np.asarray(x, dtype=np.float32)
    q = np.round(x / quant_db) * quant_db
    return np.where(x < detect_db, np.float32(floor_db), q).astype(np.float32)


def beam_az_el(beam):
    """Codebook index -> (az, el) grid coordinates (W = kron(dft(n_el), dft(n_az)))."""
    beam = np.asarray(beam)
    return beam % N_AZ, beam // N_AZ


def process_run(beam_snr_db, dt_ms=DT_MS, sweep_ms=SWEEP_MS):
    """Raw [T, U, 64] beam SNR -> inputs and ground-truth series of one run.

    Inputs (realistic): serving_obs [T,U], sweep_obs [T,U,64], serving_beam [T,U],
    tss_ms [T], obs_drop [T,U] and obs_gap [T,U] (observable drop state and serving minus
    its held reference, causal over the run). Ground truth (unquantized): drop [T,U], best_beam [T,U],
    best_snr [T,U], serving_true [T,U].
    The serving beam is chosen from the raw sweep (the gNB's internal measurement is
    finer than the 1 dB report); only the reported values are floored/quantized.
    """
    v = np.asarray(beam_snr_db, dtype=np.float32)
    view = ssb_sweep_view(v, dt_ms, sweep_ms)
    best_snr = v.max(axis=2)
    serving_obs = realistic(view["serving_snr_db"])
    # observable drop state: the label rule on the REPORTED serving SNR, causal over the
    # run's whole history (its held reference remembers the pre-drop level for up to 3 s)
    obs_drop, obs_ref = snr_drop_blockage(serving_obs, dt_ms, return_ref=True)
    return dict(
        serving_obs=serving_obs,
        obs_drop=obs_drop.astype(np.uint8),
        obs_gap=np.nan_to_num(serving_obs - obs_ref, nan=0.0).astype(np.float32),
        sweep_obs=realistic(view["held_sweep_vec"]),
        serving_beam=view["held_best_beam"].astype(np.int16),
        tss_ms=view["time_since_sweep_ms"].astype(np.float32),
        drop=snr_drop_blockage(best_snr, dt_ms).astype(np.uint8),
        best_beam=v.argmax(axis=2).astype(np.int16),
        best_snr=best_snr.astype(np.float32),
        serving_true=view["serving_snr_db"].astype(np.float32),
        beam_snr=v,
    )


def sample_times(T, stride):
    """Valid t: a full window behind and the longest horizon ahead, inside the run."""
    return np.arange(WINDOW - 1, T - MAX_H, stride)


class Split:
    """All runs of one split, processed, plus a flat sample index (run, ue, t)."""

    def __init__(self, name, runs, stride):
        self.name, self.runs, self.stride = name, runs, stride
        idx = []
        for r, d in enumerate(runs):
            T, U = d["serving_obs"].shape
            ts = sample_times(T, stride)
            for u in range(U):
                idx.append(np.stack([np.full_like(ts, r), np.full_like(ts, u), ts], 1))
        self.index = np.concatenate(idx).astype(np.int64)   # [N, 3] run, ue, t

    def __len__(self):
        return len(self.index)

    def gather(self, key, offset=0):
        """Per-sample value of a [T, U, ...] run series at t + offset."""
        out = []
        for r, d in enumerate(self.runs):
            m = self.index[:, 0] == r
            u, t = self.index[m, 1], self.index[m, 2] + offset
            out.append(d[key][t, u])
        return np.concatenate(out)

    def targets(self, h_ms):
        """Targets at t+h, from the unquantized ground truth."""
        k = h_steps(h_ms)
        return dict(drop=self.gather("drop", k), beam=self.gather("best_beam", k),
                    serving_snr=self.gather("serving_true", k),
                    best_snr=self.gather("best_snr", k),
                    beam_snr=self.gather("beam_snr", k))

    def onset_within(self, h_ms):
        """Onset-window target: a drop onset (label 0 -> 1) at some step in (t, t+h]."""
        k = h_steps(h_ms)
        out = []
        for r, d in enumerate(self.runs):
            lab = d["drop"].astype(np.int32)
            on = np.zeros_like(lab)
            on[1:] = (lab[1:] == 1) & (lab[:-1] == 0)
            cs = np.cumsum(on, axis=0)
            m = self.index[:, 0] == r
            u, t = self.index[m, 1], self.index[m, 2]
            out.append(cs[t + k, u] - cs[t, u] > 0)
        return np.concatenate(out).astype(np.uint8)

    def drop_now(self):
        """Ground-truth drop state at t: defines the onset subset (drop_now == 0)."""
        return self.gather("drop", 0)


def load_split(name, root=None, stride=None, max_runs=None, final=False):
    """final=True is required for test_etoile_final (evaluated once, at the very end)."""
    root = root or data_root()
    import h5py
    if name == FINAL_SPLIT and not final:
        raise PermissionError(f"{FINAL_SPLIT} is the one-shot final test: pass final=True")
    stride = stride or (TRAIN_STRIDE if name in ALL_TRAIN_SPLITS else EVAL_STRIDE)
    runs = []
    with h5py.File(os.path.join(root, f"{name}.h5"), "r") as f:
        dt = float(f.attrs["dt_ms"])
        assert dt == DT_MS, dt
        names = sorted(k for k in f if k.startswith("run_"))[:max_runs]
        for rn in names:
            d = process_run(f[rn]["beam_snr_db"][:], dt)
            d["run"] = rn
            runs.append(d)
    return Split(name, runs, stride)


# --------------------------------------------------------------------------- #
# Per-step channels and windows (for the sequence models)
# --------------------------------------------------------------------------- #
def step_channels(d):
    """Per-step input channels of a run, [T, U, C], using only step t at step t
    (window features are built by stacking steps <= t).

    0 serving_obs, 1 d_serving (vs previous step), 2 tss_ms, 3 serving az, 4 serving el,
    5..68 sweep_obs[64], 69..132 sweep_obs - serving_obs (relative).
    """
    s = d["serving_obs"]
    T, U = s.shape
    ds = np.zeros_like(s)
    ds[1:] = s[1:] - s[:-1]
    az, el = beam_az_el(d["serving_beam"])
    tss = np.broadcast_to(d["tss_ms"][:, None], (T, U))
    sw = d["sweep_obs"]
    return np.concatenate([s[..., None], ds[..., None], tss[..., None],
                           az[..., None].astype(np.float32), el[..., None].astype(np.float32),
                           sw, sw - s[..., None]], axis=2).astype(np.float32)


N_CHANNELS = 5 + 2 * N_BEAM


def window(chan, u, t):
    """[WINDOW, C] input window of UE u ending at t (inclusive)."""
    return chan[t - WINDOW + 1: t + 1, u]


class Normalizer:
    """Per-channel mean/std. Fit only from the train split."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, train_split):
        assert train_split.name == "train", "normalization statistics come from train only"
        x = []
        for r, d in enumerate(train_split.runs):
            ch = step_channels(d)
            T = ch.shape[0]
            x.append(ch[WINDOW - 1: T - MAX_H].reshape(-1, ch.shape[2]))
        x = np.concatenate(x).astype(np.float64)
        self.mean = x.mean(0).astype(np.float32)
        self.std = np.maximum(x.std(0), 1e-6).astype(np.float32)
        return self

    def __call__(self, x):
        return (x - self.mean) / self.std
