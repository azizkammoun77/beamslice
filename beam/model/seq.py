"""Stage-2 sequence data: raw-SNR run bank, a batched torch measurement model (with the
train-only augmentations), scene-independent per-step features and multi-task targets.

The measurement model re-does, per batch, what data.process_run does once per run:
20 ms SSB sweep held between sweeps, serving beam = argmax of the (internal, unquantized)
sweep, serving SNR measured every step on the held beam, then the detection floor and
1 dB quantization of everything reported. Working from the raw per-beam SNR lets the
augmentations act where they physically happen:
  * measurement noise  N(0, sigma) dB, sigma ~ U(1, 2) per sample, independent for every
    sweep entry and every serving measurement, before floor/quantization;
  * global SNR offset  U(-6, 6) dB per sample (link budget), shifts what is detected; the
    SNR targets move with it;
  * time stretch       the clip replays the channel at speed s ~ U(0.8, 1.25) (vehicle /
    UE speed variety) while the SSB sweep stays every 20 ms of clip time;
  * dropped sweeps     each sweep is missed with p ~ U(0, 0.2) per sample (beam and
    vector held 20 ms longer, time-since-sweep grows).
Without augmentation the inputs equal data.process_run exactly
(beam/tests/test_model_seq.py).

Inputs are scene-independent (docs/phase1-model.md §5): per step the 8x8 sweep map
relative to the serving SNR (undetected beams -> a fixed value plus a detection mask), the
serving-beam position on the grid, the serving-SNR delta, time since the last sweep and
a new-sweep flag. Absolute SNR levels only with absolute=True (ablation).
"""
import numpy as np
import torch

import data as D

LEAD = 10                 # steps of history before the window (sweep hold warm-up)
STRETCH = (0.8, 1.25)
NOISE_DB = (1.0, 2.0)
OFFSET_DB = 6.0
DROP_P = 0.2
REL_MIN, REL_MAX = -40.0, 20.0      # relative map clip (dB); undetected -> REL_MIN
REL_SCALE = 10.0
H_STEPS = tuple(D.h_steps(h) for h in D.HORIZONS_MS)
MAX_H = max(H_STEPS)
TOPK = 12                 # candidate beams for the re-ranking head (stage-1 choice)
TARGET = "exact"          # drop target: "exact" = in drop at t+h; "window" = a drop onset in
WINDOW_TOL = 0            # (t, t+h], onsets within WINDOW_TOL steps outside it ignored (stage2
                          # --target / --tol set both)
SWEEP_MS = D.SWEEP_MS     # sweep period of the measurements (reduced_sweep.py sets it
                          # for evaluation; tss stays scaled by D.SWEEP_MS as in training)


class Bank:
    """Raw per-beam SNR and ground-truth series of all runs of one or more splits.

    raw [R, T, U, 64] float32, drop [R, T, U] uint8, best_beam [R, T, U] int64,
    best_snr [R, T, U] float32. All runs must have the same T and U.
    index [N, 3] (bank run, ue, t): the split's sample index, runs renumbered.
    """

    def __init__(self, splits):
        runs = [d for sp in splits for d in sp.runs]
        self.raw = torch.from_numpy(np.stack([d["beam_snr"] for d in runs]))
        self.drop = torch.from_numpy(np.stack([d["drop"] for d in runs]))
        self.best_beam = torch.from_numpy(np.stack([d["best_beam"] for d in runs]).astype(np.int64))
        self.best_snr = torch.from_numpy(np.stack([d["best_snr"] for d in runs]))
        self.obs_drop = torch.from_numpy(np.stack([d["obs_drop"] for d in runs]).astype(np.float32))
        self.obs_gap = torch.from_numpy(np.stack([d["obs_gap"] for d in runs]))
        idx, off = [], 0
        for sp in splits:
            i = sp.index.copy()
            i[:, 0] += off
            idx.append(i)
            off += len(sp.runs)
        self.index = torch.from_numpy(np.concatenate(idx))
        self.R, self.T, self.U, _ = self.raw.shape
        self.names = [sp.name for sp in splits]
        self.hand = None              # hand-crafted features [R, T, U, Fh] (add_hand)

    def add_hand(self, splits, names, mean=None, std=None):
        """Stage-1 hand-crafted features (features.run_features: causal, from the reported
        un-augmented measurements) for every step, standardized (mean / std from these
        runs if not given: the training bank's), stored as float16. Returns (mean, std)."""
        import features as F
        arr = []
        for sp in splits:
            for d in sp.runs:
                f = F.run_features(d)
                arr.append(np.stack([np.asarray(f[k], np.float32) for k in names], -1))
        H = np.stack(arr)
        if mean is None:
            flat = H.reshape(-1, len(names))
            mean, std = flat.mean(0), flat.std(0) + 1e-6
        H = np.clip((H - mean) / std, -10, 10).astype(np.float16)
        self.hand = torch.from_numpy(H).to(self.device)
        return np.asarray(mean, np.float32), np.asarray(std, np.float32)

    SERIES = ("raw", "drop", "best_beam", "best_snr", "obs_drop", "obs_gap")

    def to(self, device):
        """Move the series to `device` (batches are then built there); the sample index
        stays on the CPU (it is drawn with the numpy rng)."""
        for k in self.SERIES:
            setattr(self, k, getattr(self, k).to(device))
        if self.hand is not None:
            self.hand = self.hand.to(device)
        return self

    @property
    def device(self):
        return self.raw.device

    def train_times(self, rng, n=None):
        """Training samples (run, ue, t): the split index (stride 5) jittered by 0-4 steps
        and kept where a fully stretched clip (history and horizon) fits in the run."""
        i = self.index.clone()
        if n is not None:
            i = i[torch.from_numpy(rng.integers(0, len(i), n))]
        i[:, 2] += torch.from_numpy(rng.integers(0, D.TRAIN_STRIDE, len(i)))
        lo = int(np.ceil((LEAD + D.WINDOW) * STRETCH[1]))
        hi = self.T - 1 - int(np.ceil(MAX_H * STRETCH[1])) - 2
        return i[(i[:, 2] >= lo) & (i[:, 2] <= hi)]

    def group_times(self, rng):
        """Multi-UE training samples: the jittered times of UE 0 (train_times), each
        expanded to all U UEs of its run at that same time, group-major [G * U, 3]."""
        i = self.train_times(rng)
        i = i[i[:, 1] == 0]
        g = i[:, None, :].repeat(1, self.U, 1)
        g[:, :, 1] = torch.arange(self.U)
        return g.reshape(-1, 3)


def clip_real_index(t, n_hist, n_fut, s):
    """Real step of every clip step: [B, n_hist + n_fut]; clip step n_hist-1 is real t.

    s [B] speed factors (1 = no stretch). Indices before 0 are clamped (start of run)."""
    i = torch.arange(-(n_hist - 1), n_fut + 1, dtype=torch.float64, device=t.device)
    real = t[:, None].double() + torch.round(i[None, :] * s[:, None].double())
    return real.clamp(min=0).long()


def realistic_t(x):
    """Torch twin of data.realistic: floor below DETECT_DB, then 1 dB quantization."""
    q = torch.round(x / D.QUANT_DB) * D.QUANT_DB
    return torch.where(x < D.DETECT_DB, torch.full_like(x, D.FLOOR_DB), q)


from runspec import AUG_PARTS  # noqa: E402,F401


def measure(bank, idx, aug=False, rng=None, aug_off=(), tie=1, hand=False):
    """Batch of samples -> realistic measurements over the clip (and the horizon).

    idx [B, 3] (run, ue, t). Returns dict of clip tensors over L = LEAD + WINDOW + MAX_H
    steps (the last MAX_H steps are future, for targets only): sweep_obs [B, L, 64],
    serving_obs [B, L], serving_beam [B, L], tss_ms [B, L], new_sweep [B, L], raw_serv
    [B, L] (unquantized SNR on the held beam, without noise: the serving target), plus
    real [B, L] (real step of each clip step), s [B], offset [B].
    aug_off: augmentation parts (AUG_PARTS) switched off, for the ablations.
    tie: samples come in groups of `tie` consecutive rows (the UEs of one run at one time,
    multi-UE models); the time stretch and the sweep phase are shared within a group (one
    clock, one gNB sweep), offset / noise / dropped sweeps stay per UE. tie=1: unchanged.
    hand: also the bank's hand-crafted features at every clip step's real time (hybrid
    models; un-augmented, like LightGBM's).
    """
    B = len(idx)
    dev = bank.device                   # the numpy draws are made on the CPU, then moved:
    g = lambda a: torch.from_numpy(a).to(dev)   # same random stream on every device  # noqa: E731
    idx = idx.to(dev)
    r, u, t = idx[:, 0], idx[:, 1], idx[:, 2]
    n_hist = LEAD + D.WINDOW
    if aug:
        s = g(np.repeat(rng.uniform(*STRETCH, B // tie), tie))
        offset = g(rng.uniform(-OFFSET_DB, OFFSET_DB, B)).float()
        sigma = g(rng.uniform(*NOISE_DB, B)).float()
        p_drop = g(rng.uniform(0, DROP_P, B))
        if "stretch" in aug_off:
            s = torch.ones(B, dtype=torch.float64, device=dev)
        if "offset" in aug_off:
            offset = torch.zeros(B, device=dev)
        if "noise" in aug_off:
            sigma = torch.zeros(B, device=dev)
        if "drop" in aug_off:
            p_drop = torch.zeros(B, dtype=torch.float64, device=dev)
    else:
        s = torch.ones(B, dtype=torch.float64, device=dev)
        offset = torch.zeros(B, device=dev)
    real = clip_real_index(t, n_hist, MAX_H, s)                      # [B, L]
    L = real.shape[1]
    raw = bank.raw[r[:, None], real, u[:, None]] + offset[:, None, None]   # [B, L, 64]
    step = int(round(SWEEP_MS / D.DT_MS))
    if aug:
        phase = g(np.repeat(rng.integers(0, step, B // tie), tie))
        sw = ((torch.arange(L, device=dev)[None, :] + phase[:, None]) % step) == 0
        drop = g(rng.random((B, L))) < p_drop[:, None]
        sw = sw & ~drop
        # measurement noise from torch's generator of the device (seeded by manual_seed)
        meas_sweep = raw + sigma[:, None, None] * torch.randn(B, L, 64, device=dev)
        meas_serv = raw + sigma[:, None, None] * torch.randn(B, L, 64, device=dev)
    else:
        sw = (real % step) == 0                    # global sweep phase, as process_run
        meas_sweep = meas_serv = raw
    sw[:, 0] = True                                # a held sweep exists from clip start
    ar = torch.arange(L, device=dev)[None, :].expand(B, L)
    last = torch.cummax(torch.where(sw, ar, torch.zeros_like(ar)), dim=1).values   # [B, L]
    held = torch.gather(meas_sweep, 1, last[:, :, None].expand(B, L, 64))
    beam = held.argmax(dim=2)                                         # internal, unquantized
    serv = torch.gather(meas_serv, 2, beam[:, :, None])[:, :, 0]
    raw_serv = torch.gather(raw, 2, beam[:, :, None])[:, :, 0]
    tss = (ar - last).float() * D.DT_MS
    # observable drop state over the run's history, at each clip step's real time (from the
    # un-augmented reported serving SNR: exact without augmentation, an approximation
    # under noise / dropped sweeps; the gap is offset-invariant)
    obs_drop = bank.obs_drop[r[:, None], real, u[:, None]]
    obs_gap = bank.obs_gap[r[:, None], real, u[:, None]]
    out = dict(sweep_obs=realistic_t(held), serving_obs=realistic_t(serv), serving_beam=beam,
               tss_ms=tss, new_sweep=sw.float(), raw_serv=raw_serv, real=real, s=s,
               offset=offset, obs_drop=obs_drop, obs_gap=obs_gap)
    if hand:
        assert bank.hand is not None, "hybrid model: call bank.add_hand first"
        out["hand"] = bank.hand[r[:, None], real, u[:, None]].float()
    return out


N_STEP_FEATURES = 3 * D.N_BEAM + 7
N_ABS_FEATURES = D.N_BEAM + 1
HAND_SETS = ("abs", "all")    # --hand: the stage-1 absolute features, or all 62


def hand_names(kind, all_names):
    """Stage-1 feature names of a --hand set (all_names: features.run_features order)."""
    if kind == "all":
        return list(all_names)
    from ablation import ABSOLUTE
    assert kind == "abs", kind
    return [n for n in all_names if n in ABSOLUTE]


def step_features(m, absolute=False):
    """Per-step inputs over the input window: [B, WINDOW, F] (clip steps LEAD..LEAD+W-1).

    Layout: rel map (64) | detection mask (64) | serving-beam one-hot (64) |
    d_serving, tss, new_sweep, top1-minus-serving, serving-minus-serving-now, obs_drop,
    obs_gap |
    [absolute: sweep (64), serving]. serving-minus-serving-now (the serving trajectory
    over the window relative to t) is scene-independent like the deltas, but gives the
    level changes over 100-1000 ms directly instead of as a sum of 10 ms deltas.
    obs_drop, obs_gap: the observable drop state and serving minus its held reference
    (data.process_run), causal over the whole run: they remember the pre-drop level beyond
    the 1 s window (the stage-1 LightGBM's dominant feature, obs_drop_now).
    The three 64-blocks reshape to [3, 8, 8] (el, az) for the CNN.
    """
    sl = slice(LEAD, LEAD + D.WINDOW)
    sw, sv = m["sweep_obs"][:, sl], m["serving_obs"][:, sl]
    det = sw >= D.DETECT_DB
    rel = torch.where(det, (sw - sv[:, :, None]).clamp(REL_MIN, REL_MAX),
                      torch.full_like(sw, REL_MIN)) / REL_SCALE
    onehot = torch.nn.functional.one_hot(m["serving_beam"][:, sl], D.N_BEAM).float()
    dsv = (m["serving_obs"][:, LEAD:LEAD + D.WINDOW] - m["serving_obs"][:, LEAD - 1:LEAD - 1 + D.WINDOW])
    top1 = torch.where(det, sw, torch.full_like(sw, -1e3)).max(2).values
    top1_rel = torch.where(det.any(2), (top1 - sv).clamp(REL_MIN, REL_MAX),
                           torch.zeros_like(sv))
    traj = (sv - sv[:, -1:]).clamp(REL_MIN, REL_MAX)
    scal = torch.stack([dsv.clamp(-20, 20) / 5.0, m["tss_ms"][:, sl] / D.SWEEP_MS,
                        m["new_sweep"][:, sl], top1_rel / REL_SCALE, traj / REL_SCALE,
                        m["obs_drop"][:, sl], m["obs_gap"][:, sl].clamp(REL_MIN, REL_MAX) / REL_SCALE],
                       dim=2)
    feats = [rel, det.float(), onehot, scal]
    if absolute:
        feats += [sw / 50.0, sv[:, :, None] / 50.0]
    if "hand" in m:                   # hybrid: standardized hand-crafted features
        feats.append(m["hand"][:, sl])
    return torch.cat(feats, dim=2)


def candidates_t(m, k=TOPK):
    """Top-k beams of the held sweep at t (reported values; serving beam first on ties),
    as features.sweep_order: [B, k]."""
    i = LEAD + D.WINDOW - 1
    sw = m["sweep_obs"][:, i].clone()
    sw.scatter_add_(1, m["serving_beam"][:, i:i + 1], torch.full((len(sw), 1), 0.5, device=sw.device))
    return torch.sort(sw, dim=1, descending=True, stable=True).indices[:, :k]


def targets(bank, idx, m):
    """Multi-task targets at the horizons H_STEPS of clip time (real step t + round(h*s)).

    drop [B, 3] (ground truth of the real channel), beam [B, 3] (true best beam),
    beam_in_cand [B, 3], snr [B, 6] = (serving SNR at t+h on the held beam - serving obs
    now, best SNR at t+h - best reported sweep beam now) for the 3 horizons, in dB (the
    global offset moves both terms of the best-SNR change and the serving target)."""
    idx = idx.to(bank.device)
    r, u = idx[:, 0], idx[:, 1]
    i_now = LEAD + D.WINDOW - 1
    cand = candidates_t(m)
    sv_now = m["serving_obs"][:, i_now]
    sw_now = m["sweep_obs"][:, i_now].max(1).values
    out = dict(drop=[], beam=[], in_cand=[], d_serv=[], d_best=[])
    for h in H_STEPS:
        rt = m["real"][:, i_now + h]
        out["drop"].append(bank.drop[r, rt, u].float())
        b = bank.best_beam[r, rt, u]
        out["beam"].append(b)
        out["in_cand"].append((cand == b[:, None]).any(1))
        out["d_serv"].append(m["raw_serv"][:, i_now + h] - sv_now)
        out["d_best"].append(bank.best_snr[r, rt, u] + m["offset"] - sw_now)
    extra = {}
    if TARGET == "window":
        w = [window_target(bank, r, u, m["real"][:, i_now], m["s"], h, WINDOW_TOL)
             for h in H_STEPS]
        out["drop"] = [y for y, _ in w]
        extra["drop_w"] = torch.stack([wt for _, wt in w], 1)
    return dict(**extra, drop=torch.stack(out["drop"], 1), beam=torch.stack(out["beam"], 1),
                in_cand=torch.stack(out["in_cand"], 1),
                snr=torch.cat([torch.stack(out["d_serv"], 1), torch.stack(out["d_best"], 1)], 1),
                cand=cand, serving_now=sv_now, best_now=sw_now)


def window_target(bank, r, u, t_now, s, h, tol):
    """Onset-window target and loss weight for horizon h (clip steps; real offsets scaled
    by the stretch s): y = 1 if a drop onset (label 0 -> 1) falls at a real step in
    (t, t + round(h*s)]; weight 0 (ignored) for a negative with an onset within `tol`
    steps outside the window, in (t + h, t + h + tol] or (t - tol, t]."""
    s = s.to(t_now.device).double()
    K = int(np.ceil((MAX_H + tol) * STRETCH[1])) + 1
    off = torch.arange(-tol + 1, K + 1, device=t_now.device)
    j = (t_now[:, None] + off[None, :]).clamp(1, bank.T - 1)
    on = (bank.drop[r[:, None], j, u[:, None]] == 1) & (bank.drop[r[:, None], j - 1, u[:, None]] == 0)
    hi = torch.round(h * s)[:, None]
    hi_t = torch.round((h + tol) * s)[:, None]
    o = off[None, :].double()
    pos = (on & (o >= 1) & (o <= hi)).any(1)
    near = (on & (((o > hi) & (o <= hi_t)) | (o <= 0))).any(1)
    return pos.float(), torch.where(pos | ~near, 1.0, 0.0).to(pos.device)


def next_sweep_target(m):
    """Self-supervised target: the next reported sweep after t, relative to the serving
    SNR at t (map [B, 64], scaled like the inputs) and its detection mask [B, 64]."""
    i_now = LEAD + D.WINDOW - 1
    fut = m["new_sweep"][:, i_now + 1:].bool()
    j = i_now + 1 + fut.float().argmax(1)          # first new sweep after t
    nxt = m["sweep_obs"][torch.arange(len(j), device=j.device), j]
    det = nxt >= D.DETECT_DB
    rel = torch.where(det, (nxt - m["serving_obs"][:, i_now:i_now + 1]).clamp(REL_MIN, REL_MAX),
                      torch.full_like(nxt, REL_MIN)) / REL_SCALE
    return rel, det.float()


def batch(bank, idx, aug=False, rng=None, absolute=False, aug_off=(), tie=1, hand=False):
    """(inputs [B, W, F], targets dict, measurement dict) for one batch of samples."""
    if tie > 1:
        assert len(idx) % tie == 0
    m = measure(bank, idx, aug=aug, rng=rng, aug_off=aug_off, tie=tie, hand=hand)
    return step_features(m, absolute), targets(bank, idx, m), m
