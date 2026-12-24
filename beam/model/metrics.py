"""Phase 1.4 metrics, identical for every model (docs/phase1-model.md §3).

Blockage metrics are computed on two subsets: ONSET (samples not in a drop at t,
the headline) and ALL samples. Thresholds are always fixed on val and passed in.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET_FPR = 0.05
EVENT_TOL = 20            # steps (200 ms) of tolerance for event warnings / false alarms
ECE_BINS = 15
SUBSETS = ("onset", "all")


def subset_mask(drop_now, subset):
    return drop_now == 0 if subset == "onset" else np.ones_like(drop_now, dtype=bool)


# --------------------------------------------------------------------------- #
# Thresholds (fit on val only)
# --------------------------------------------------------------------------- #
def threshold_max_f1(y, score):
    """Threshold maximizing F1 (predict 1 iff score >= thr)."""
    o = np.argsort(-score, kind="stable")
    s, yy = score[o], y[o].astype(np.float64)
    tp = np.cumsum(yy)
    k = np.arange(1, len(s) + 1)
    last = np.r_[s[1:] != s[:-1], True]          # only cut between distinct scores
    f1 = np.where(last, 2 * tp / (k + yy.sum()), -1)
    i = int(np.argmax(f1))
    return float(s[i])


def threshold_at_fpr(y, score, fpr=TARGET_FPR):
    """Smallest threshold whose false-positive rate on (y, score) is <= fpr."""
    neg = np.sort(score[y == 0])[::-1]
    if len(neg) == 0:
        return float(np.inf)
    n = int(np.floor(fpr * len(neg)))
    if n >= len(neg):
        return float(neg[-1])
    return float(np.nextafter(neg[n], np.inf))   # strictly above the (n+1)-th highest negative


def fit_thresholds(y, score, drop_now):
    """{subset: {"f1": thr, "fpr": thr}} from val data."""
    out = {}
    for sub in SUBSETS:
        m = subset_mask(drop_now, sub)
        out[sub] = {"f1": threshold_max_f1(y[m], score[m]),
                    "fpr": threshold_at_fpr(y[m], score[m])}
    return out


# --------------------------------------------------------------------------- #
# Sample-level blockage metrics
# --------------------------------------------------------------------------- #
def ece(y, p, bins=ECE_BINS):
    p = np.clip(p, 0, 1)
    b = np.minimum((p * bins).astype(int), bins - 1)
    tot = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            tot += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(tot / len(y))


def blockage_sample_metrics(y, score, drop_now, thresholds, is_prob):
    out = {}
    for sub in SUBSETS:
        m = subset_mask(drop_now, sub)
        yy, ss = y[m].astype(int), score[m]
        th = thresholds[sub]
        pred = ss >= th["f1"]
        tp = int((pred & (yy == 1)).sum())
        prec = tp / max(pred.sum(), 1)
        rec = tp / max(yy.sum(), 1)
        a = ss >= th["fpr"]
        two = len(np.unique(yy)) == 2
        out[sub] = dict(
            n=int(m.sum()), prevalence=float(yy.mean()),
            pr_auc=float(average_precision_score(yy, ss)) if two else float("nan"),
            roc_auc=float(roc_auc_score(yy, ss)) if two else float("nan"),
            f1=float(2 * prec * rec / max(prec + rec, 1e-12)), precision=float(prec),
            recall=float(rec),
            recall_at_fpr=float((a & (yy == 1)).sum() / max(yy.sum(), 1)),
            fpr_reached=float((a & (yy == 0)).sum() / max((yy == 0).sum(), 1)),
            ece=ece(yy, ss) if is_prob else float("nan"))
    return out


# --------------------------------------------------------------------------- #
# Event-level metrics
# --------------------------------------------------------------------------- #
def _runs_of_ones(x):
    """(starts, ends_exclusive) of maximal runs of x == 1."""
    z = np.r_[0, x.astype(np.int8), 0]
    d = np.diff(z)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def event_metrics(split, h, alarm, dt_ms=10.0, tol=EVENT_TOL, mode="exact"):
    """Event warnings and false alarms for one horizon (stride-1 splits only).

    mode "exact" (default, matched to the in-drop-at-t+h target) is described below.
    mode "window" (matched to the onset-window target): warned event = an alarm at some t
    in [onset-h, onset-1]; false alarm = an alarm at t, not in drop at t, with no drop onset
    in (t - tol, t + h + tol] (alarms during an ongoing drop are neither warnings nor false
    alarms, as the onset subset of the AP metrics).

    alarm: bool per sample of split.index (the model's prediction for t+h).
    Warned event: an alarm at some t in [onset-h-tol, onset-h].
    False alarm: an alarm at t with no drop sample in [t+h-tol, t+h+tol]. Consecutive
    false-alarm samples form one false alarm per started second (so a constant alarm
    costs ~60 per UE-minute instead of hiding as one long episode).
    """
    assert split.stride == 1, "event metrics need every step"
    n_ev = n_warn = n_ep = n_false = 0
    minutes = 0.0
    for r, d in enumerate(split.runs):
        mr = split.index[:, 0] == r
        T = d["drop"].shape[0]
        for u in np.unique(split.index[mr, 1]):
            m = mr & (split.index[:, 1] == u)
            ts = split.index[m, 2]
            a = np.zeros(T, dtype=bool)
            a[ts] = alarm[m]
            covered = np.zeros(T, dtype=bool)
            covered[ts] = True
            lab = d["drop"][:, u]
            st, _ = _runs_of_ones(lab)
            for t0 in st:
                lo, hi = (t0 - h, t0 - 1) if mode == "window" else (t0 - h - tol, t0 - h)
                if lo < ts[0] or hi > ts[-1]:
                    continue                       # warning window not fully observable
                n_ev += 1
                n_warn += bool(a[lo:hi + 1].any())
            if mode == "window":                      # an onset in (t - tol, t + h + tol]
                on = np.zeros(T + 1, np.int64)
                on[st + 1] = 1
                cs = np.cumsum(on)                    # cs[j] = onsets at steps < j
                tt = np.arange(T)
                ok = (cs[np.clip(tt + h + tol + 1, 0, T)] - cs[np.clip(tt - tol + 1, 0, T)]) > 0
                ok |= lab.astype(bool)
            else:
                near = np.convolve(lab.astype(np.int32), np.ones(2 * tol + 1, np.int32), "same") > 0
                ok = np.zeros(T, dtype=bool)              # drop within +-tol of t+h
                ok[:T - h] = near[h:]
            n_ep += len(_runs_of_ones(a)[0])
            fs, fe = _runs_of_ones(a & ~ok)
            per_s = int(round(1000.0 / dt_ms))
            n_false += int(np.sum(np.ceil((fe - fs) / per_s)))
            minutes += covered.sum() * dt_ms / 60000.0
    return dict(events=n_ev, warned=n_warn,
                event_recall=n_warn / n_ev if n_ev else float("nan"),
                alarm_episodes=n_ep, false_alarms=n_false,
                false_alarms_per_min=n_false / minutes if minutes else float("nan"),
                ue_minutes=minutes)


# --------------------------------------------------------------------------- #
# Beam and SNR
# --------------------------------------------------------------------------- #
def beam_metrics(true_beam, ranked, beam_snr_future):
    """ranked: [N, >=1] beams, best first. beam_snr_future: [N, 64] true SNR at t+h."""
    top1 = ranked[:, 0]
    k3 = ranked[:, :3]
    best = beam_snr_future.max(1)
    got = np.take_along_axis(beam_snr_future, top1[:, None].astype(np.int64), 1)[:, 0]
    loss = best - got
    return dict(top1=float((top1 == true_beam).mean()),
                top3=float((k3 == true_beam[:, None]).any(1).mean()) if ranked.shape[1] >= 3
                else float("nan"),
                snr_loss_db=float(loss.mean()), snr_loss_p95_db=float(np.percentile(loss, 95)))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def evaluate(split, h_ms, targets, drop_now, drop_score, thresholds, is_prob,
             ranked=None, serving_pred=None, best_pred=None):
    """All metrics of one model on one split and horizon."""
    h = int(round(h_ms / 10.0))
    y = targets["drop"].astype(int)
    out = {"blockage": blockage_sample_metrics(y, drop_score, drop_now, thresholds, is_prob)}
    if split.stride == 1:
        out["events"] = event_metrics(split, h, drop_score >= thresholds["onset"]["f1"])
    if ranked is not None:
        out["beam"] = beam_metrics(targets["beam"], ranked, targets["beam_snr"])
    if serving_pred is not None:
        out["serving_snr_mae_db"] = mae(targets["serving_snr"], serving_pred)
    if best_pred is not None:
        out["best_snr_mae_db"] = mae(targets["best_snr"], best_pred)
    return out
