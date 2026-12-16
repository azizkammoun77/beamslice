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

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 6))   # CPU threads (local rule: <= 6)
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
from stage1 import OUT, flat_rows, log, mean_std  # noqa: E402

torch.set_num_threads(THREADS)
# GPU if there is one (BEAMSLICE_DEVICE=cpu|cuda|cuda:1 overrides): the banks, the batch
# construction (seq.measure) and the model all live on DEVICE
DEVICE = torch.device(os.environ.get("BEAMSLICE_DEVICE")
                      or ("cuda" if torch.cuda.is_available() else "cpu"))
HID = 64
N_MAP = 3 * D.N_BEAM          # the three 64-blocks of the step features
BATCH, EVAL_BATCH = 512, 4096
LR, WD = 2e-3, 1e-4
MAX_EPOCHS, PATIENCE = 100, 8          # early stopping on the selection score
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


class Net(nn.Module):
    def __init__(self, kind, f_in):
        super().__init__()
        self.enc = CNNEnc(f_in) if kind == "cnngru" else MLPEnc(f_in)
        self.temporal = {"gru": GRUTemporal, "cnngru": GRUTemporal, "tcn": CausalTCN,
                         "transformer": TinyTransformer}[kind]()
        nh = len(Q.H_STEPS)
        self.drop = nn.Linear(HID, nh)
        self.beam = nn.Linear(HID, nh * D.N_BEAM)
        self.snr = nn.Linear(HID, 2 * nh)
        self.next_sweep = nn.Linear(HID, 2 * D.N_BEAM)       # pretraining head

    def forward(self, x):
        z = self.temporal(self.enc(x))
        nh = len(Q.H_STEPS)
        return dict(drop=self.drop(z), beam=self.beam(z).reshape(-1, nh, D.N_BEAM),
                    snr=self.snr(z), next_sweep=self.next_sweep(z), z=z)


def masked_beam_logits(logits, cand):
    """Logits [B, nh, 64] -> -inf outside the candidate beams [B, k]."""
    m = torch.full_like(logits, float("-inf"))
    idx = cand[:, None, :].expand(-1, logits.shape[1], -1)
    return m.scatter(2, idx, logits.gather(2, idx))


def task_loss(out, tg):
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
    P, R, S, Bs = [], [], [], []
    for i in range(0, len(idx), EVAL_BATCH):
        x, tg, _ = Q.batch(bank, idx[i:i + EVAL_BATCH], absolute=absolute)
        out = net(x)
        P.append(torch.sigmoid(out["drop"]))
        lg = masked_beam_logits(out["beam"], tg["cand"])
        R.append(torch.argsort(lg, dim=2, descending=True, stable=True)[:, :, :3])
        nh = len(Q.H_STEPS)
        S.append(tg["serving_now"][:, None] + out["snr"][:, :nh])
        Bs.append(tg["best_now"][:, None] + out["snr"][:, nh:])
    cat = lambda a: torch.cat(a).cpu().numpy()  # noqa: E731
    return cat(P), cat(R), cat(S), cat(Bs)


def norm_ap(y, p):
    """Prevalence-normalized average precision (AP - prev) / (1 - prev)."""
    prev = y.mean()
    if prev == 0 or prev == 1:
        return float("nan")
    return (M.average_precision_score(y, p) - prev) / (1 - prev)


def selection_score(net, S, absolute, stride=SELECT_STRIDE):
    """Mean over selection splits and horizons of the onset normalized AP (fixed rule,
    docs/phase1-model.md §5), on every `stride`-th sample."""
    per = {}
    for n in S["select"]:
        sp, bank = S[n]
        rows = torch.arange(0, len(bank.index), stride)
        p, _, _, _ = predict(net, sp, bank, absolute, rows)
        dn = sp.drop_now()[rows.numpy()] == 0
        per[n] = float(np.mean([norm_ap(sp.targets(h)["drop"][rows.numpy()][dn], p[dn, j])
                                for j, h in enumerate(D.HORIZONS_MS)]))
    return float(np.mean(list(per.values()))), per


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
            res.setdefault(n, {})[h] = r
    return res, pred


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train_one(kind, S, seed, absolute, aug, pretrain_epochs, max_epochs, aug_off=(),
              on_epoch=None, deadline=None):
    """Early stopping on the selection score (patience PATIENCE, at most max_epochs), the
    best checkpoint restored. LR: linear warm-up over the first epoch (per step), then
    ReduceLROnPlateau on the selection score (task phase) or cosine decay (pretraining,
    which has no selection score and a fixed epoch count). `deadline` (unix time): no new
    epoch is started if it would end after it (info["stopped"] = "deadline")."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if absolute else 0)
    net = Net(kind, f_in).to(DEVICE)
    bank = S["train_bank"]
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
            idx = bank.train_times(rng)
            idx = idx[torch.from_numpy(rng.permutation(len(idx)))]
            t0, tot, nb = time.time(), 0.0, 0
            for i in range(0, len(idx) - BATCH + 1, BATCH):
                x, tg, m = Q.batch(bank, idx[i:i + BATCH], aug=aug, rng=rng, absolute=absolute,
                                   aug_off=aug_off)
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
                sc, per = selection_score(net, S, absolute)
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


def load_all(quick, absolute):
    """Splits and banks: training (train [+ train_gen]), selection and dev-test splits."""
    mr = 1 if quick else None
    train_names = D.available(D.TRAIN_SPLITS)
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
    log(f"train {train_names}: {len(S['train_bank'].index)} samples (stride {D.TRAIN_STRIDE})")
    return S


def parse(argv=None):
    """Arguments, augmentation parts switched off, and the run tag (also used by
    train_queue.py to find a job's result files)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gru", "tcn", "cnngru", "transformer"])
    ap.add_argument("--absolute", action="store_true", help="ablation: add absolute SNR inputs")
    ap.add_argument("--no-aug", action="store_true", help="ablation: no augmentation")
    ap.add_argument("--pretrain", type=int, default=0, help="next-sweep pretraining epochs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--aug-off", default="", help="comma list of augmentation parts to switch "
                    f"off: {','.join(Q.AUG_PARTS)}")
    ap.add_argument("--loss-w", type=float, nargs=3, default=None, metavar=("DROP", "BEAM", "SNR"))
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--no-eval", action="store_true",
                    help="diagnostic: selection scores per epoch only, no stride-1 evaluation")
    ap.add_argument("--quick", action="store_true", help="1 run per split, 1 seed, 2 epochs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--resume", action="store_true",
                    help="skip seeds whose result file (OUT/seeds/) already exists")
    ap.add_argument("--deadline", type=float, default=None,
                    help="unix time: no new epoch that would end after it (Kaggle budget)")
    ap.add_argument("--aggregate", action="store_true",
                    help="only merge the per-seed result files into stage2_<tag>.json/.csv")
    a = ap.parse_args(argv)
    if a.quick:
        a.epochs = min(a.epochs, 2)
        if not a.aggregate:
            a.seeds = a.seeds[:1]
    aug_off = tuple(x for x in a.aug_off.split(",") if x)
    assert all(x in Q.AUG_PARTS for x in aug_off), aug_off
    tag = a.tag or (f"{a.model}{'_abs' if a.absolute else ''}{'_noaug' if a.no_aug else ''}"
                    f"{'_off-' + '-'.join(aug_off) if aug_off else ''}"
                    f"{'_w' + '-'.join(f'{w:g}' for w in a.loss_w) if a.loss_w else ''}"
                    f"{f'_pre{a.pretrain}' if a.pretrain else ''}"
                    f"{f'_b{a.batch}' if a.batch != 512 else ''}{'_quick' if a.quick else ''}"
                    f"{'_gen' if 'train_gen' in D.available(D.TRAIN_SPLITS) else ''}")
    return a, aug_off, tag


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
        S = load_all(a.quick, a.absolute)
        hyper = dict(hid=HID, batch=BATCH, eval_batch=EVAL_BATCH, lr=LR, wd=WD, max_epochs=a.epochs,
                     patience=PATIENCE, plateau_factor=PLATEAU_FACTOR,
                     plateau_patience=PLATEAU_PATIENCE, min_lr=MIN_LR, warmup="1 epoch",
                     select_stride=SELECT_STRIDE, loss_w=LOSS_W, snr_scale=SNR_SCALE,
                     window=D.WINDOW, lead=Q.LEAD, stretch=Q.STRETCH,
                     noise_db=Q.NOISE_DB, offset_db=Q.OFFSET_DB, drop_p=Q.DROP_P, topk=Q.TOPK)
        config = dict(model=a.model, tag=tag, absolute=a.absolute, aug=not a.no_aug,
                      aug_off=list(aug_off), pretrain=a.pretrain, quick=a.quick, threads=THREADS,
                      f_in=Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if a.absolute else 0),
                      train_splits=S["train"], select_splits=S["select"], eval_splits=S["eval"],
                      select_rule="mean onset normalized AP over selection splits and horizons",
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
                                              a.deadline)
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
