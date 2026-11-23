"""E4 (revised): few-shot spotting of held-out rare classes with event-centred support.

The base models (runs/e4_<head>_s0) were trained with every clip containing
Penalty / Red card / Yellow->red card removed.  Here, for each held-out class we
draw k annotated events from the train split, embed 15 s windows *centred on the
event* (the same layout used at test time), and score every test frame with:

  proto    : cos(z, mu_c)                       (weight imprinting)
  proto-bg : cos(z, mu_c) - cos(z, mu_bg)       (prototype contrasted with background)
  probe-C* : logistic regression on z (k events x 5 jittered windows vs background), C in PROBE_C

All three are linear in z, so test scores are one matmul per window batch.
Predictions for the held-out classes go through the official NMS + Average-mAP.

usage: python e4_fewshot.py e4_linear_s0 e4_cos_s0 e4_cossc_s0 [--ks 1 5 10 20] [--episodes 5]
"""
import argparse
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from SoccerNet.Downloader import getListGames
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2, INVERSE_EVENT_DICTIONARY_V2

from common import DATA, RUNS, WINDOW, FRAMERATE, RARE_CLASS_NAMES
from evaluation import NMS_WINDOW_SEC
from model import SpotModel

FEAT = "ResNET_TF2_PCA512.npy"
JITTER = (-2, -1, 0, 1, 2)
N_BG = 3000
PROBE_C = [0.01]   # overridden by --probe_c

OUT = os.path.join(RUNS, "_summary")


def load_half(g, h):
    f = np.load(os.path.join(DATA, g, f"{h}_{FEAT}"))
    return f.reshape(-1, f.shape[-1]).astype(np.float32)


def windows(feat_t, centres):
    off = WINDOW // 2
    rel = torch.arange(-off, WINDOW - off, device=feat_t.device)
    idx = (centres[:, None] + rel[None, :]).clamp(0, feat_t.shape[0] - 1)
    return feat_t[idx]


def events_of(g):
    ann = json.load(open(os.path.join(DATA, g, "Labels-v2.json")))["annotations"]
    out = []
    for a in ann:
        if a["label"] not in EVENT_DICTIONARY_V2:
            continue
        h = int(a["gameTime"][0])
        out.append((h, int(int(a["position"]) / 1000 * FRAMERATE), a["label"]))
    return out


def collect_support():
    """Rare-class events and background frames from the train split."""
    rng = np.random.RandomState(0)
    games = getListGames(["train"])
    rare = {c: [] for c in RARE_CLASS_NAMES}
    for g in games:
        for h, fr, lab in events_of(g):
            if lab in rare:
                rare[lab].append((g, h, fr))
    # background: random frames from 60 random train halves, >= 10 s away from any rare event
    bg = []
    for gi in rng.choice(len(games), 60, replace=False):
        g = games[gi]
        h = int(rng.randint(1, 3))
        n = load_half(g, h).shape[0]
        ev = np.array([fr for hh, fr, lab in events_of(g) if hh == h and lab in rare] or [-10 ** 6])
        cand = rng.randint(0, n, 200)
        cand = [c for c in cand if np.abs(ev - c).min() > 10 * FRAMERATE]
        bg += [(g, h, int(c)) for c in cand[: N_BG // 60]]
    return rare, bg


@torch.no_grad()
def embed_points(model, points, jitter=(0,)):
    """points: list of (game, half, frame) -> (len(points)*len(jitter), D) normalised embeddings."""
    by_half = {}
    for i, (g, h, fr) in enumerate(points):
        by_half.setdefault((g, h), []).append((i, fr))
    Z = [None] * len(points)
    for (g, h), items in by_half.items():
        ft = torch.from_numpy(load_half(g, h)).cuda()
        for i, fr in items:
            c = torch.tensor([fr + j for j in jitter], device="cuda")
            Z[i] = model.embed(windows(ft, c)).float().cpu()
    return torch.cat(Z)


def build_weights(model, rare, bg, ks, episodes, probe_c):
    """Returns W (D, M) and the list of column keys (variant, k, episode, class)."""
    Zbg = embed_points(model, bg)
    mu_bg = F.normalize(Zbg.mean(0), dim=0)
    cols, keys = [], []
    for k in ks:
        for e in range(episodes):
            rng = np.random.RandomState(1000 * k + e)  # same support events for every head
            for c in RARE_CLASS_NAMES:
                pts = [rare[c][i] for i in rng.choice(len(rare[c]), min(k, len(rare[c])), replace=False)]
                Zc = embed_points(model, pts)
                mu = F.normalize(Zc.mean(0), dim=0)
                cols.append(mu); keys.append(("proto", k, e, c))
                cols.append(mu - mu_bg); keys.append(("proto-bg", k, e, c))
                Zj = embed_points(model, pts, JITTER).numpy()
                X = np.concatenate([Zj, Zbg.numpy()])
                y = np.r_[np.ones(len(Zj)), np.zeros(len(Zbg))]
                for C in probe_c:
                    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, y)
                    cols.append(torch.from_numpy(lr.coef_[0]).float()); keys.append((f"probe-C{C:g}", k, e, c))
    return torch.stack(cols, 1), keys


@torch.no_grad()
def score_test(model, W, games, bs=512):
    """-> {(game, half): (n, M) numpy scores}"""
    Wc = W.cuda()
    S = {}
    for g in games:
        for h in (1, 2):
            ft = torch.from_numpy(load_half(g, h)).cuda()
            starts = torch.arange(0, ft.shape[0] - 1, device="cuda")
            out = [model.embed(windows(ft, starts[b:b + bs])).float() @ Wc for b in range(0, len(starts), bs)]
            S[(g, h)] = torch.cat(out).cpu().numpy()
    return S


def nms_any(scores, window):
    """Official NMS logic for unbounded scores (suppressed frames become -inf)."""
    s = scores.astype(np.float64).copy()
    out = []
    while np.isfinite(s).any():
        i = int(np.argmax(s))
        out.append((i, float(s[i])))
        lo, hi = int(max(-(window / 2) + i, 0)), int(min(i + int(window / 2), len(s)))
        s[lo:hi] = -np.inf
    return out


def write_preds(pred_dir, games, S, col_of_class):
    for g in games:
        preds = []
        for h in (1, 2):
            for c, j in col_of_class.items():
                for i, conf in nms_any(S[(g, h)][:, j], NMS_WINDOW_SEC * FRAMERATE):
                    sec = i // FRAMERATE
                    preds.append({"gameTime": f"{h} - {int(sec // 60)}:{int(sec % 60)}", "label": c,
                                  "position": str(int(i / FRAMERATE * 1000)), "half": str(h),
                                  "confidence": str(conf)})
        d = os.path.join(pred_dir, g)
        os.makedirs(d, exist_ok=True)
        json.dump({"UrlLocal": g, "predictions": preds}, open(os.path.join(d, "results_spotting.json"), "w"))


def _eval_job(a):
    pred_dir, games, tag, split = a
    from SoccerNet.Evaluation.ActionSpotting import evaluate
    import SoccerNet.Evaluation.ActionSpotting as _AS
    _AS.getListGames = lambda *x, **k: list(games)
    r = evaluate(SoccerNet_path=DATA, Predictions_path=pred_dir, prediction_file="results_spotting.json",
                 split=split, version=2, metric="loose")
    shutil.rmtree(pred_dir, ignore_errors=True)
    pc = {INVERSE_EVENT_DICTIONARY_V2[i]: float(v) for i, v in enumerate(r["a_mAP_per_class"])}
    return tag, {c: pc[c] for c in RARE_CLASS_NAMES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--probe_c", type=float, nargs="+", default=[0.01])
    ap.add_argument("--out", default="e4_centred.json")
    a = ap.parse_args()
    games = getListGames([a.split])
    rare, bg = collect_support()
    print({c: len(v) for c, v in rare.items()}, "bg", len(bg), flush=True)
    res_path = os.path.join(OUT, a.out)
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for run in a.runs:
        args = json.load(open(os.path.join(RUNS, run, "results.json")))["args"]
        model = SpotModel(head=args["head"], proj=args.get("proj", "mlp")).cuda().eval()
        model.load_state_dict(torch.load(os.path.join(RUNS, run, "model.pth"))["state_dict"])
        W, keys = build_weights(model, rare, bg, a.ks, a.episodes, a.probe_c)
        S = score_test(model, W, games)
        jobs = []
        configs = sorted({(v, k, e) for v, k, e, _ in keys})
        for v, k, e in configs:
            col = {c: keys.index((v, k, e, c)) for c in RARE_CLASS_NAMES}
            pd = os.path.join(RUNS, run, f"fs_{a.split}_{v}_k{k}_e{e}")
            write_preds(pd, games, S, col)
            jobs.append((pd, games, f"{v}|{k}|{e}", a.split))
        del S
        with Pool(a.procs) as p:
            out = dict(p.map(_eval_job, jobs))
        res[run] = out
        json.dump(res, open(res_path, "w"), indent=1)
        variants = ["proto", "proto-bg"] + [f"probe-C{c:g}" for c in a.probe_c]
        for v in variants:
            for k in a.ks:
                vals = np.array([[out[f"{v}|{k}|{e}"][c] for c in RARE_CLASS_NAMES] for e in range(a.episodes)]) * 100
                print(f"{run:16s} {v:9s} k={k:2d} " + "  ".join(
                    f"{c}: {m:5.1f}±{s:4.1f}" for c, m, s in zip(RARE_CLASS_NAMES, vals.mean(0), vals.std(0))), flush=True)


if __name__ == "__main__":
    main()
