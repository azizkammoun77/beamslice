#!/usr/bin/env python3
"""Few-shot site adaptation of the stage-2 winner.

Fine-tune on ONE run of a target scene, evaluate on the other runs of the same scene,
and report the gain vs the unadapted model:
  * munich: adapt on val_shift run_500, evaluate on runs 501-505;
  * val_gen: per scene (2 runs each), adapt on the first run, evaluate on the second
    (once val_gen exists).
The fine-tuning budget is fixed in advance (no data of the target scene is left for early
stopping): ADAPT_EPOCHS passes over the adaptation run's stride-5 samples with the
training augmentations, lr ADAPT_LR, all weights. Thresholds stay the val (canyon) ones
fitted on the unadapted model, so the threshold-free onset PR-AUC / normalized AP is the
primary number; event recall and false alarms/min are reported at the val thresholds.
Note: munich is also a selection split; this experiment is a separate diagnostic.

  ~/venvs/ns3ml/bin/python beam/model/adapt.py --tag cnngru [--seeds 0 1 2]
"""
import argparse
import copy
import json
import os
import sys

THREADS = 6
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
import seq as Q  # noqa: E402
import stage2 as S2  # noqa: E402
from stage1 import OUT, log, mean_std  # noqa: E402

ADAPT_EPOCHS = 5
ADAPT_LR = 5e-4


def subsplit(sp, runs, stride):
    """A Split made of some runs (indices into sp.runs) of a loaded split."""
    return D.Split(sp.name, [sp.runs[i] for i in runs], stride)


def fine_tune(net, sp_adapt, seed, absolute):
    net = copy.deepcopy(net)
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(1000 + seed)
    bank = Q.Bank([subsplit(sp_adapt, range(len(sp_adapt.runs)), D.TRAIN_STRIDE)]).to(S2.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=ADAPT_LR, weight_decay=S2.WD)
    for _ in range(ADAPT_EPOCHS):
        net.train()
        idx = bank.train_times(rng)
        idx = idx[torch.from_numpy(rng.permutation(len(idx)))]
        for i in range(0, len(idx) - S2.BATCH + 1, S2.BATCH):
            x, tg, _ = Q.batch(bank, idx[i:i + S2.BATCH], aug=True, rng=rng, absolute=absolute)
            loss = S2.task_loss(net(x), tg)[0]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net


def score(net, sp, absolute, thr):
    bank = Q.Bank([sp]).to(S2.DEVICE)
    p, rk, sv, bs = S2.predict(net, sp, bank, absolute)
    dn, out = sp.drop_now(), {}
    for j, h in enumerate(D.HORIZONS_MS):
        tg = sp.targets(h)
        r = M.evaluate(sp, h, tg, dn, p[:, j], thr[h], True, ranked=rk[:, j],
                       serving_pred=sv[:, j], best_pred=bs[:, j])
        r["blockage"]["onset"]["norm_ap"] = S2.norm_ap(tg["drop"][dn == 0], p[dn == 0, j])
        out[h] = r
    return out


def val_thresholds(net, absolute):
    sp = D.load_split("val")
    p = S2.predict(net, sp, Q.Bank([sp]).to(S2.DEVICE), absolute)[0]
    return {h: M.fit_thresholds(sp.targets(h)["drop"], p[:, j], sp.drop_now())
            for j, h in enumerate(D.HORIZONS_MS)}


def cases():
    """(name, split, adaptation run indices, evaluation run indices) per target scene."""
    out = []
    if D.available(["val_shift"]):
        out.append(("munich", "val_shift", [0], [1, 2, 3, 4, 5]))
    if D.available(["val_gen"]):
        for k in range(5):                    # 5 scenes x 2 runs, runs sorted by seed
            out.append((f"val_gen_scene{k}", "val_gen", [2 * k], [2 * k + 1]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    meta = json.load(open(os.path.join(a.out, f"stage2_{a.tag}.json")))["meta"]
    absolute = meta["absolute"]
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if absolute else 0)
    loaded = {}
    res = {}
    for seed in a.seeds:
        net = S2.Net(meta["model"], f_in, meta.get("n_ue"))
        net.load_state_dict(torch.load(os.path.join(a.out, "models",
                                                    f"stage2_{a.tag}_seed{seed}.pt"),
                                       map_location="cpu"))
        net.to(S2.DEVICE)
        thr = val_thresholds(net, absolute)
        for name, split, ad, ev in cases():
            if split not in loaded:
                loaded[split] = D.load_split(split)
            sp = loaded[split]
            sp_ad, sp_ev = subsplit(sp, ad, 1), subsplit(sp, ev, 1)
            before = score(net, sp_ev, absolute, thr)
            after = score(fine_tune(net, sp_ad, seed, absolute), sp_ev, absolute, thr)
            res.setdefault(name, {"before": [], "after": []})
            res[name]["before"].append(before)
            res[name]["after"].append(after)
            log(f"seed {seed} {name}: onset norm AP " + "  ".join(
                f"{h} ms {before[h]['blockage']['onset']['norm_ap']:.3f}->"
                f"{after[h]['blockage']['onset']['norm_ap']:.3f}" for h in D.HORIZONS_MS))
    R = {name: {k: {h: mean_std([r[h] for r in v[k]]) for h in D.HORIZONS_MS}
                for k in ("before", "after")} for name, v in res.items()}
    json.dump(dict(tag=a.tag, seeds=a.seeds, epochs=ADAPT_EPOCHS, lr=ADAPT_LR, cases=cases(),
                   results=R), open(os.path.join(a.out, f"stage2_adapt_{a.tag}.json"), "w"),
              indent=1, default=float)
    print("\n| scene | h | onset PR-AUC before | after | norm AP before | after | event recall "
          "before | after | FA/min before | after | beam top-1 before | after |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, v in R.items():
        for h in D.HORIZONS_MS:
            b, f = v["before"][h], v["after"][h]
            g = lambda r, *k: r[k[0]] if len(k) == 1 else g(r[k[0]], *k[1:])  # noqa: E731
            cells = []
            for keys in (("blockage", "onset", "pr_auc"), ("blockage", "onset", "norm_ap"),
                         ("events", "event_recall"), ("events", "false_alarms_per_min"),
                         ("beam", "top1")):
                cells += [f"{g(b, *keys)['mean']:.3f}", f"{g(f, *keys)['mean']:.3f}"]
            print(f"| {name} | {h} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
