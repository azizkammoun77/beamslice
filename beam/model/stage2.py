#!/usr/bin/env python3
"""Phase 1.4 stage 2: sequence models on scene-independent inputs, multi-task heads.

Models (beam/model/seq.py inputs, 1 s window, 10 ms steps):
  gru       per-step MLP encoder -> GRU
  tcn       per-step MLP encoder -> causal dilated TCN (receptive field 127 steps)
  cnngru    CNN on the [3, 8, 8] beam map (relative sweep, detection mask, serving-beam
            one-hot) + scalars at 20 ms (SSB cadence) -> GRU   (main candidate)
  transformer  small causal Transformer (only if the others beat LightGBM on val)
Heads: drop logits @100/200/300 ms; beam logits over the 64 beams masked to the top-12
of the held sweep (re-ranking) per horizon; SNR change (serving at t+h, best at t+h)
per horizon. Optional self-supervised pretraining: predict the next reported sweep map.

Every choice uses the selection splits only (val + val_shift, + val_gen once it exists):
early stopping and model selection on the selection score (docs/phase1-model.md §5),
thresholds on val. test_etoile is reported as seen during development;
test_etoile_final is never loaded here (data.load_split refuses it).

Device: GPU if available (BEAMSLICE_DEVICE overrides). Per-seed results in OUT/seeds/,
merged into stage2_<tag>.json/.csv; --resume skips finished seeds, --deadline bounds the
training time (Kaggle: beam/model/train_queue.py, beam/kaggle/train_models.ipynb).

  ~/venvs/ns3ml/bin/python beam/model/stage2.py --model cnngru [--quick] [--absolute]
        [--no-aug] [--pretrain 3] [--seeds 0 1 2] [--tag NAME] [--resume] [--deadline T]
"""
import argparse
import json
import os
import sys
import time

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 4))   # CPU threads (local rule: <= 4)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
import seq as Q  # noqa: E402
import tracking as T  # noqa: E402
import runspec  # noqa: E402
from runspec import BATCH, MAX_EPOCHS, PATIENCE, parse  # noqa: E402,F401
from stage1 import OUT, flat_rows, log, mean_std  # noqa: E402

torch.set_num_threads(THREADS)
# GPU if there is one (BEAMSLICE_DEVICE=cpu|cuda|cuda:1 overrides): the banks, the batch
# construction (seq.measure) and the model all live on DEVICE
DEVICE = torch.device(os.environ.get("BEAMSLICE_DEVICE")
                      or ("cuda" if torch.cuda.is_available() else "cpu"))
HID = 64
N_MAP = 3 * D.N_BEAM          # the three 64-blocks of the step features
EVAL_BATCH = 4096             # BATCH, MAX_EPOCHS, PATIENCE, parse(): runspec.py
LR, WD = 2e-3, 1e-4
PLATEAU_FACTOR, PLATEAU_PATIENCE, MIN_LR = 0.5, 3, 1e-5   # LR halved after 3 flat epochs
SELECT_STRIDE = 5             # early stopping: selection splits at stride 5
LOSS_W = dict(drop=1.0, beam=1.0, snr=1.0)
SNR_SCALE = 5.0               # dB, Huber on the scaled SNR change


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class MLPEnc(nn.Module):
    def __init__(self, f_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f_in, 128), nn.GELU(), nn.Linear(128, HID), nn.GELU())

    def forward(self, x):                      # [B, W, F] -> [B, W, HID]
        return self.net(x)


class CNNEnc(nn.Module):
    """[3, 8, 8] map (el x az) -> 2 small conv layers -> flatten, + scalars, at 20 ms.

    The CNN runs on every 2nd step (t, t-2, ...: the SSB cadence; a sweep is held >= 2
    steps, so every reported sweep is seen), with the scalars of the skipped step
    appended (its serving delta recovers its relative map). Output [B, W/2, HID]."""

    def __init__(self, f_in, c1=8, c2=16):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, c1, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(c1, c2, 3, padding=1), nn.GELU())
        n_scal = f_in - N_MAP
        self.fc = nn.Sequential(nn.Linear(c2 * D.N_BEAM + 2 * n_scal, HID), nn.GELU())

    def forward(self, x):
        kept, skipped = x[:, 1::2], x[:, 0::2]         # W = 100: kept steps end at t
        B, W2, _ = kept.shape
        img = kept[..., :N_MAP].reshape(B * W2, 3, D.N_EL, D.N_AZ)
        z = self.conv(img).reshape(B, W2, -1)
        return self.fc(torch.cat([z, kept[..., N_MAP:], skipped[..., N_MAP:]], dim=2))


class CausalTCN(nn.Module):
    def __init__(self, dilations=(1, 2, 4, 8, 16, 32), k=3):
        super().__init__()
        self.k, self.dil = k, dilations
        self.convs = nn.ModuleList(nn.Conv1d(HID, HID, k, dilation=d) for d in dilations)
        self.norms = nn.ModuleList(nn.GroupNorm(1, HID) for _ in dilations)

    def forward(self, h):                      # [B, W, HID] -> [B, HID] (last step)
        z = h.transpose(1, 2)
        for conv, norm, d in zip(self.convs, self.norms, self.dil):
            y = conv(Fn.pad(z, ((self.k - 1) * d, 0)))
            z = z + Fn.gelu(norm(y))
        return z[:, :, -1]


class TinyTransformer(nn.Module):
    def __init__(self, layers=2, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, D.WINDOW, HID))
        layer = nn.TransformerEncoderLayer(HID, heads, 2 * HID, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(D.WINDOW))

    def forward(self, h):
        return self.tf(h + self.pos, mask=self.mask, is_causal=True)[:, -1]


class GRUTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(HID, HID, batch_first=True)

    def forward(self, h):
        return self.gru(h)[1][0]


class CrossUE(nn.Module):
    """Attention across the UEs of one run at one time step (network-side model): each
    UE's embedding attends to all U embeddings of its group. No positions, no UE ids:
    permutation-equivariant over the UEs; every input is a measurement up to t."""

    def __init__(self, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(HID), nn.LayerNorm(HID)
        self.att = nn.MultiheadAttention(HID, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(HID, 2 * HID), nn.GELU(), nn.Linear(2 * HID, HID))

    def forward(self, z):                      # [G, U, HID] -> [G, U, HID]
        h = self.n1(z)
        z = z + self.att(h, h, h, need_weights=False)[0]
        return z + self.ff(self.n2(z))


MULTI_UE = ("tcnx",)          # models whose samples come in groups of the U UEs of a run


class Net(nn.Module):
    def __init__(self, kind, f_in, n_ue=None, hand=None):
        """hand: dict(names, mean, std) of the stage-1 hand-crafted inputs (hybrid; f_in
        includes them); kept as buffers so a checkpoint carries its standardization."""
        super().__init__()
        self.hand_names = list(hand["names"]) if hand else None
        if hand:
            self.register_buffer("hand_mean", torch.as_tensor(np.asarray(hand["mean"], np.float32)))
            self.register_buffer("hand_std", torch.as_tensor(np.asarray(hand["std"], np.float32)))
        self.enc = CNNEnc(f_in) if kind == "cnngru" else MLPEnc(f_in)
        self.temporal = {"gru": GRUTemporal, "cnngru": GRUTemporal, "tcn": CausalTCN,
                         "tcnx": CausalTCN, "transformer": TinyTransformer}[kind]()
        self.n_ue = n_ue if kind in MULTI_UE else None
        if kind in MULTI_UE:
            assert n_ue, "multi-UE models need the number of UEs per run"
            self.cross = CrossUE()
        nh = len(Q.H_STEPS)
        self.drop = nn.Linear(HID, nh)
        self.beam = nn.Linear(HID, nh * D.N_BEAM)
        self.snr = nn.Linear(HID, 2 * nh)
        self.next_sweep = nn.Linear(HID, 2 * D.N_BEAM)       # pretraining head

    def forward(self, x):
        z = self.temporal(self.enc(x))
        if self.n_ue:                          # rows: groups of n_ue UEs, same run and t
            z = self.cross(z.reshape(-1, self.n_ue, HID)).reshape(-1, HID)
        nh = len(Q.H_STEPS)
        return dict(drop=self.drop(z), beam=self.beam(z).reshape(-1, nh, D.N_BEAM),
                    snr=self.snr(z), next_sweep=self.next_sweep(z), z=z)


def net_from_config(cfg):
    """The Net of a run config (models/*.config.json or a per-seed result's config)."""
    f_in = cfg.get("f_in") or (Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if cfg["absolute"] else 0))
    hand = (dict(names=cfg["hand_names"], mean=cfg["hand_mean"], std=cfg["hand_std"])
            if cfg.get("hand_names") else None)
    return Net(cfg["model"], f_in, cfg.get("n_ue"), hand)


def masked_beam_logits(logits, cand):
    """Logits [B, nh, 64] -> -inf outside the candidate beams [B, k]."""
    m = torch.full_like(logits, float("-inf"))
    idx = cand[:, None, :].expand(-1, logits.shape[1], -1)
    return m.scatter(2, idx, logits.gather(2, idx))


def task_loss(out, tg):
    if "drop_w" in tg:            # onset-window target: tolerance band ignored
        w = tg["drop_w"]
        l_drop = (Fn.binary_cross_entropy_with_logits(out["drop"], tg["drop"], weight=w,
                                                      reduction="sum") / w.sum().clamp(min=1))
    else:
        l_drop = Fn.binary_cross_entropy_with_logits(out["drop"], tg["drop"])
    lg = masked_beam_logits(out["beam"], tg["cand"])
    ok = tg["in_cand"]
    l_beam = (Fn.cross_entropy(lg[ok], tg["beam"][ok]) if ok.any()
              else out["beam"].sum() * 0)
    l_snr = Fn.smooth_l1_loss(out["snr"] / SNR_SCALE, tg["snr"] / SNR_SCALE)
    total = LOSS_W["drop"] * l_drop + LOSS_W["beam"] * l_beam + LOSS_W["snr"] * l_snr
    return total, dict(drop=l_drop.item(), beam=l_beam.item(), snr=l_snr.item())


def pretrain_loss(out, m):
    rel, det = Q.next_sweep_target(m)
    pred_rel, pred_det = out["next_sweep"][:, :D.N_BEAM], out["next_sweep"][:, D.N_BEAM:]
    l_det = Fn.binary_cross_entropy_with_logits(pred_det, det)
    l_rel = ((pred_rel - rel) ** 2 * det).sum() / det.sum().clamp(min=1)
    return l_det + l_rel


# --------------------------------------------------------------------------- #
# prediction and evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(net, split, bank, absolute, rows=None):
    """Model outputs on (a subset `rows` of) a split's samples, no augmentation.
    Returns drop prob [N, 3], ranked beams [N, 3, 3], serving / best SNR [N, 3]."""
    net.eval()
    idx = bank.index if rows is None else bank.index[rows]
    U, order, eb = getattr(net, "n_ue", None), None, EVAL_BATCH
    if U:                         # multi-UE: groups of the U UEs of one run and time
        order = np.lexsort((idx[:, 1].numpy(), idx[:, 2].numpy(), idx[:, 0].numpy()))
        idx = idx[torch.from_numpy(order)]
        g = idx.reshape(-1, U, 3)
        assert len(idx) % U == 0 and (g[:, :, [0, 2]] == g[:, :1, [0, 2]]).all(), \
            "multi-UE prediction needs every UE of each (run, t)"
        eb = EVAL_BATCH // U * U
    hb = bool(getattr(net, "hand_names", None))
    if hb and bank.hand is None:      # hybrid: the hand-crafted inputs, train standardization
        bank.add_hand([split], net.hand_names, net.hand_mean.cpu().numpy(),
                      net.hand_std.cpu().numpy())
    P, R, S, Bs = [], [], [], []
    for i in range(0, len(idx), eb):
        x, tg, _ = Q.batch(bank, idx[i:i + eb], absolute=absolute, hand=hb)
        out = net(x)
        P.append(torch.sigmoid(out["drop"]))
        lg = masked_beam_logits(out["beam"], tg["cand"])
        R.append(torch.argsort(lg, dim=2, descending=True, stable=True)[:, :, :3])
        nh = len(Q.H_STEPS)
        S.append(tg["serving_now"][:, None] + out["snr"][:, :nh])
        Bs.append(tg["best_now"][:, None] + out["snr"][:, nh:])
    cat = lambda a: torch.cat(a).cpu().numpy()  # noqa: E731
    out = cat(P), cat(R), cat(S), cat(Bs)
    if order is not None:         # back to the order of the rows asked for
        inv = np.argsort(order)
        out = tuple(a[inv] for a in out)
    return out


def norm_ap(y, p):
    """Prevalence-normalized average precision (AP - prev) / (1 - prev)."""
    prev = y.mean()
    if prev == 0 or prev == 1:
        return float("nan")
    return (M.average_precision_score(y, p) - prev) / (1 - prev)


def selection_score(net, S, absolute, stride=SELECT_STRIDE, rule=runspec.SELECT_RULE):
    """Per selection split, the onset normalized AP (mean over horizons) on every
    `stride`-th sample, combined by `rule` (runspec.combine: geometric = the corrected
    rule, docs/phase1-model.md §7.8; mean = the pre-registered rule, §5)."""
    per = {}
    for n in S["select"]:
        sp, bank = S[n]
        if getattr(net, "n_ue", None):     # whole groups: every stride-th time step
            rows = torch.from_numpy(np.flatnonzero(bank.index[:, 2].numpy() % stride == 0))
        else:
            rows = torch.arange(0, len(bank.index), stride)
        p, _, _, _ = predict(net, sp, bank, absolute, rows)
        dn = sp.drop_now()[rows.numpy()] == 0
        per[n] = float(np.mean([norm_ap(sp.targets(h)["drop"][rows.numpy()][dn], p[dn, j])
                                for j, h in enumerate(D.HORIZONS_MS)]))
    return float(runspec.combine(per, rule)), per


def evaluate_all(net, S, absolute):
    """Every metric on every eval split, thresholds fixed on val."""
    pred = {n: predict(net, *S[n], absolute) for n in S["eval"]}
    sp_val = S["val"][0]
    res, thr = {}, {}
    for j, h in enumerate(D.HORIZONS_MS):
        thr[h] = M.fit_thresholds(sp_val.targets(h)["drop"], pred["val"][0][:, j],
                                  sp_val.drop_now())
    for n in S["eval"]:
        sp = S[n][0]
        p, rk, sv, bs = pred[n]
        dn = sp.drop_now()
        for j, h in enumerate(D.HORIZONS_MS):
            tg = sp.targets(h)
            r = M.evaluate(sp, h, tg, dn, p[:, j], thr[h], True, ranked=rk[:, j],
                           serving_pred=sv[:, j], best_pred=bs[:, j])
            r["blockage"]["onset"]["norm_ap"] = norm_ap(tg["drop"][dn == 0], p[dn == 0, j])
            # onset-window metric (a drop onset in (t, t+h], not in drop at t), every model
            r["blockage"]["window"] = dict(norm_ap=norm_ap(sp.onset_within(h)[dn == 0],
                                                           p[dn == 0, j]))
            res.setdefault(n, {})[h] = r
    return res, pred


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_one(kind, S, seed, absolute, aug, pretrain_epochs, max_epochs, aug_off=(),
              on_epoch=None, deadline=None, select_rule=runspec.SELECT_RULE):
    hand = S.get("hand")              # hybrid: dict(names, mean, std) or None
    """Early stopping on the selection score (patience PATIENCE, at most max_epochs), the
    best checkpoint restored. LR: linear warm-up over the first epoch (per step), then
    ReduceLROnPlateau on the selection score (task phase) or cosine decay (pretraining,
    which has no selection score and a fixed epoch count). `deadline` (unix time): no new
    epoch is started if it would end after it (info["stopped"] = "deadline")."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if absolute else 0) + (
        len(hand["names"]) if hand else 0)
    bank = S["train_bank"]
    U = bank.U if kind in MULTI_UE else None        # multi-UE: batches of whole groups
    net = Net(kind, f_in, U, hand).to(DEVICE)
    bs = BATCH // U * U if U else BATCH
    hist = []
    info = dict(best_epoch=None, epochs_run=0, stopped="max_epochs", device=str(DEVICE))

    def epochs(n_ep, loss_fn, tag, select):
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        per_ep = len(bank.train_times(np.random.default_rng(0))) // BATCH
        steps, warm = n_ep * per_ep, max(1, per_ep)
        def lr_factor(k):
            if k < warm:
                return (k + 1) / warm
            if select:
                return 1.0
            return 0.5 * (1 + np.cos(np.pi * min(1.0, (k - warm) / max(1, steps - warm))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE,
            min_lr=MIN_LR) if select else None
        best, best_state, bad = -np.inf, None, 0
        for ep in range(n_ep):
            net.train()
            if U:
                idx = bank.group_times(rng).reshape(-1, U, 3)
                idx = idx[torch.from_numpy(rng.permutation(len(idx)))].reshape(-1, 3)
            else:
                idx = bank.train_times(rng)
                idx = idx[torch.from_numpy(rng.permutation(len(idx)))]
            t0, tot, nb = time.time(), 0.0, 0
            for i in range(0, len(idx) - bs + 1, bs):
                x, tg, m = Q.batch(bank, idx[i:i + bs], aug=aug, rng=rng, absolute=absolute,
                                   aug_off=aug_off, tie=U or 1, hand=bool(hand))
                out = net(x)
                loss = loss_fn(out, tg, m)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, nb = tot + loss.item(), nb + 1
            rec = dict(phase=tag, epoch=ep, loss=tot / max(nb, 1), sec=time.time() - t0,
                       lr=opt.param_groups[0]["lr"])
            if select:
                sc, per = selection_score(net, S, absolute, rule=select_rule)
                rec.update(score=sc, per_split=per)
                if sc > best:
                    best, bad = sc, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                    info["best_epoch"] = ep
                else:
                    bad += 1
                plateau.step(sc)
                info["epochs_run"] = ep + 1
            hist.append(rec)
            if on_epoch is not None:
                on_epoch(rec)
            log(f"  {kind} seed {seed} {tag} ep {ep}: loss {rec['loss']:.4f}"
                + (f" | select {rec['score']:.4f} {json.dumps({k: round(v, 4) for k, v in rec['per_split'].items()})}"
                   if select else "") + f" ({rec['sec']:.0f} s)")
            if select and bad >= PATIENCE:
                info["stopped"] = "patience"
                break
            if deadline is not None and time.time() + (time.time() - t0) > deadline:
                info["stopped"] = "deadline"
                log(f"  {kind} seed {seed}: deadline, stopping after epoch {ep}")
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        return best

    if pretrain_epochs:
        epochs(pretrain_epochs, lambda out, tg, m: pretrain_loss(out, m), "pretrain", False)
    best = epochs(max_epochs, lambda out, tg, m: task_loss(out, tg)[0], "task", True)
    return net, best, hist, info


def load_all(quick, absolute, train_splits=None, runs=None, hand=None):
    """Splits and banks: training (train [+ train_gen], or `train_splits` for the training
    data ablation), selection and dev-test splits. hand ("abs" / "all"): the hybrid's
    stage-1 features on every bank, standardized with the training bank's statistics."""
    mr = 1 if quick else runs
    train_names = runspec.train_splits(train_splits)
    select = D.available(D.SELECT_SPLITS)
    evals = select + D.available(D.DEV_TEST_SPLITS)
    S = dict(select=select, eval=evals, train=train_names)
    tr = []
    for n in train_names:
        sp = D.load_split(n, max_runs=mr)
        tr.append(sp)
    S["train_bank"] = Q.Bank(tr).to(DEVICE)
    for n in evals:
        sp = D.load_split(n, max_runs=mr)
        S[n] = (sp, Q.Bank([sp]).to(DEVICE))
        log(f"{n}: {len(sp)} samples")
    if hand:
        import features as F
        names = Q.hand_names(hand, list(F.run_features(tr[0].runs[0]).keys()))
        mean, std = S["train_bank"].add_hand(tr, names)
        for n in evals:
            S[n][1].add_hand([S[n][0]], names, mean, std)
        S["hand"] = dict(names=names, mean=mean, std=std)
        log(f"hand-crafted inputs ({hand}): {len(names)} features")
    log(f"train {train_names}: {len(S['train_bank'].index)} samples (stride {D.TRAIN_STRIDE})")
    return S




def main(argv=None):
    global BATCH, PATIENCE
    a, aug_off, tag = parse(argv)
    BATCH, PATIENCE = a.batch, a.patience
    if a.loss_w:
        LOSS_W.update(drop=a.loss_w[0], beam=a.loss_w[1], snr=a.loss_w[2])

    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "seeds"), exist_ok=True)
    if a.aggregate:
        aggregate(a.out, tag, a.seeds)
        return
    todo = [sd for sd in a.seeds if not (a.resume and os.path.exists(seed_file(a.out, tag, sd)))]
    for sd in sorted(set(a.seeds) - set(todo)):
        log(f"seed {sd}: result file exists, skipped (--resume)")
    t0 = time.time()
    if todo:
        log(f"device {DEVICE}" + (f" ({torch.cuda.get_device_name(DEVICE)})"
                                  if DEVICE.type == "cuda" else f", {THREADS} threads"))
        Q.TARGET, Q.WINDOW_TOL = a.target, a.tol      # drop target used in training
        S = load_all(a.quick, a.absolute, a.train_splits, a.runs, a.hand)
        hyper = dict(hid=HID, batch=BATCH, eval_batch=EVAL_BATCH, lr=LR, wd=WD, max_epochs=a.epochs,
                     patience=PATIENCE, plateau_factor=PLATEAU_FACTOR,
                     plateau_patience=PLATEAU_PATIENCE, min_lr=MIN_LR, warmup="1 epoch",
                     select_stride=SELECT_STRIDE, loss_w=LOSS_W, snr_scale=SNR_SCALE,
                     window=D.WINDOW, lead=Q.LEAD, stretch=Q.STRETCH,
                     noise_db=Q.NOISE_DB, offset_db=Q.OFFSET_DB, drop_p=Q.DROP_P, topk=Q.TOPK)
        config = dict(model=a.model, tag=tag, absolute=a.absolute, aug=not a.no_aug,
                      aug_off=list(aug_off), pretrain=a.pretrain, quick=a.quick, runs=a.runs,
                      threads=THREADS,
                      f_in=Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if a.absolute else 0)
                      + (len(S["hand"]["names"]) if a.hand else 0),
                      hand=a.hand, hand_names=S["hand"]["names"] if a.hand else None,
                      hand_mean=S["hand"]["mean"].tolist() if a.hand else None,
                      hand_std=S["hand"]["std"].tolist() if a.hand else None,
                      n_ue=S["train_bank"].U if a.model in MULTI_UE else None,
                      train_splits=S["train"], select_splits=S["select"], eval_splits=S["eval"],
                      select_rule=runspec.SELECT_RULE_TEXT[a.select_rule],
                      select_rule_id=a.select_rule,
                      target=a.target, tol=a.tol,
                      hyper=hyper)
        tags = dict(stage=2, model=a.model, inputs="absolute" if a.absolute else "relative",
                    train_data=T.train_data(S["train"]), pretrained="yes" if a.pretrain else "no",
                    family="neural", run_tag=tag, quick=a.quick, eval="no" if a.no_eval else "yes")
        tags["device"] = DEVICE.type
        config["torch"] = torch.__version__
        config["device"] = (torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda"
                            else "cpu")
    for seed in todo:
        if a.deadline is not None and time.time() > a.deadline:
            log(f"seed {seed}: deadline passed, not started")
            continue
        ts = time.time()
        with T.run(f"{tag} seed {seed}", tags, dict(config, seed=seed)) as mf:
            def on_epoch(rec, mf=mf):
                m = {f"{rec['phase']}/train_loss": rec["loss"], f"{rec['phase']}/lr": rec["lr"]}
                if "score" in rec:
                    m["select_score"] = rec["score"]
                    m.update({f"select/{k}": v for k, v in rec["per_split"].items()})
                T.log_metrics(mf, m, step=rec["epoch"])
            net, best, hist, info = train_one(a.model, S, seed, a.absolute, not a.no_aug,
                                              a.pretrain, a.epochs, aug_off, on_epoch,
                                              a.deadline, a.select_rule)
            n_par = sum(p.numel() for p in net.parameters())
            log(f"seed {seed}: best selection score {best:.4f} at epoch {info['best_epoch']} "
                f"of {info['epochs_run']}, stopped by {info['stopped']} "
                f"({time.time() - ts:.0f} s)")
            ckpt = os.path.join(a.out, "models", f"stage2_{tag}_seed{seed}.pt")
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, ckpt)
            cfg_path = os.path.join(a.out, "models", f"stage2_{tag}_seed{seed}.config.json")
            with open(cfg_path, "w") as f:
                json.dump(dict(config, seed=seed, params=n_par, **info, best_select=best), f,
                          indent=1, default=float)
            T.log_metrics(mf, dict(best_select_score=best, best_epoch=info["best_epoch"],
                                   epochs_run=info["epochs_run"], n_params=n_par,
                                   train_seconds=time.time() - ts))
            if mf is not None:
                mf.set_tag("stopped", info["stopped"])
                mf.log_artifact(ckpt, "checkpoint")
                mf.log_artifact(cfg_path, "checkpoint")
            if a.no_eval:
                continue
            res, _ = evaluate_all(net, S, a.absolute)
            T.log_metrics(mf, T.result_metrics(res))
            with open(seed_file(a.out, tag, seed), "w") as f:
                json.dump(dict(config=config, seed=dict(seed=seed, best_select=best,
                                                        history=hist, params=n_par,
                                                        seconds=time.time() - ts, **info),
                               results=res), f, indent=1, default=float)
    if not a.no_eval:
        aggregate(a.out, tag, a.seeds)
    log(f"done ({time.time() - t0:.0f} s)")


def seed_file(out, tag, seed):
    return os.path.join(out, "seeds", f"stage2_{tag}_seed{seed}.json")


def aggregate(out, tag, seeds):
    """Merge the per-seed result files of `tag` into stage2_<tag>.json/.csv (mean +- std
    over the seeds found; missing seeds are listed in meta)."""
    got = [sd for sd in seeds if os.path.exists(seed_file(out, tag, sd))]
    if not got:
        log(f"{tag}: no seed result file, nothing to aggregate")
        return
    per = [json.load(open(seed_file(out, tag, sd))) for sd in got]
    res = [p["results"] for p in per]
    R = {tag: {n: {h: mean_std([r[n][h] for r in res]) for h in res[0][n]} for n in res[0]}}
    meta = dict(per[0]["config"], seeds=got, missing_seeds=sorted(set(seeds) - set(got)),
                per_seed=[p["seed"] for p in per])
    with open(os.path.join(out, f"stage2_{tag}.json"), "w") as f:
        json.dump(dict(meta=meta, results=R), f, indent=1, default=float)
    rows = flat_rows(R)
    import csv
    with open(os.path.join(out, f"stage2_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote stage2_{tag}.json/.csv (seeds {got}"
        + (f", missing {meta['missing_seeds']}" if meta["missing_seeds"] else "") + ")")


if __name__ == "__main__":
    main()
