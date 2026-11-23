"""E8: why does supervised contrastive training raise tight Average-mAP?

For each model, compute raw (pre-NMS) test scores with the official sliding-window
protocol and look at the score of the ground-truth class around every annotated
event (+-20 s):
  - localisation error: |argmax of the score within +-10 s of the event - event| (s)
  - peak half-width: contiguous frames around the argmax with score >= 0.5 * peak (s)
  - mean normalised profile (score / peak) for a figure.

usage: python e8_peaks.py e3_linear_f1.00_s0 e6_linsc_lam0.50_s0 e3_cossc_f1.00_s0
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from SoccerNet.Downloader import getListGames
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

from common import DATA, RUNS, FRAMERATE
from evaluation import predict_half
from model import SpotModel

FEAT = "ResNET_TF2_PCA512.npy"
R = 20 * FRAMERATE      # profile radius (frames)
S = 10 * FRAMERATE      # search radius for the peak (frames)
OUT = os.path.join(RUNS, "_summary")
PRETTY = {"e3_linear_f1.00_s0": "linear (NetVLAD++)", "e3_cos_f1.00_s0": "cosine prototypes",
          "e6_linsc_lam0.50_s0": "linear + SupCon (λ=0.5)", "e3_cossc_f1.00_s0": "cosine + SupCon (λ=0.1)",
          "e6_cossc_lam1.00_s0": "cosine + SupCon (λ=1)", "e6_linsc_lam1.00_s0": "linear + SupCon (λ=1)"}


def events(g):
    ann = json.load(open(os.path.join(DATA, g, "Labels-v2.json")))["annotations"]
    return [(int(a["gameTime"][0]), int(int(a["position"]) / 1000 * FRAMERATE), EVENT_DICTIONARY_V2[a["label"]])
            for a in ann if a["label"] in EVENT_DICTIONARY_V2]


def half_width(p, i):
    """Full width at half maximum (threshold 0.5 * peak, relative to zero), in seconds.
    Returns (width, truncated) where truncated means the profile did not fall below the
    threshold before the edge of the +-20 s window."""
    thr = 0.5 * p[i]
    lo = i
    while lo > 0 and p[lo - 1] >= thr:
        lo -= 1
    hi = i
    while hi < len(p) - 1 and p[hi + 1] >= thr:
        hi += 1
    return (hi - lo + 1) / FRAMERATE, (lo == 0 or hi == len(p) - 1)


@torch.no_grad()
def analyse(run, games):
    args = json.load(open(os.path.join(RUNS, run, "results.json")))["args"]
    m = SpotModel(head=args["head"], proj=args.get("proj", "mlp")).cuda().eval()
    m.load_state_dict(torch.load(os.path.join(RUNS, run, "model.pth"))["state_dict"])
    err, hw, prof, cls, peak, trunc = [], [], [], [], [], []
    for g in games:
        ev = events(g)
        for h in (1, 2):
            f = np.load(os.path.join(DATA, g, f"{h}_{FEAT}"))
            f = f.reshape(-1, f.shape[-1]).astype(np.float32)
            sc = predict_half(m, f)
            n = sc.shape[0]
            for hh, fr, c in ev:
                if hh != h or fr - R < 0 or fr + R >= n:
                    continue
                p = sc[fr - R: fr + R + 1, c]
                win = p[R - S: R + S + 1]
                i = int(win.argmax()) + R - S
                if p[i] <= 0:
                    continue
                err.append(abs(i - R) / FRAMERATE)
                w, t = half_width(p, i)
                hw.append(w); trunc.append(t)
                prof.append(p / p[i])
                cls.append(c); peak.append(float(p[i]))
    err, hw, cls, pk = np.array(err), np.array(hw), np.array(cls), np.array(peak)
    def stats(m):
        return {"n": int(m.sum()), "within_1s": float((err[m] <= 1).mean()), "within_2.5s": float((err[m] <= 2.5).mean()),
                "within_5s": float((err[m] <= 5).mean()), "err_mean_s": float(err[m].mean()),
                "fwhm_mean_s": float(hw[m].mean())}
    allm = np.ones(len(err), bool)
    out = stats(allm)
    out["err_median_s"] = float(np.median(err)); out["halfwidth_median_s"] = float(np.median(hw))
    out["halfwidth_mean_s"] = out["fwhm_mean_s"]
    out["truncated_frac"] = float(np.mean(trunc))
    # class-macro average (each of the 17 classes weighted equally)
    per = [stats(cls == c) for c in np.unique(cls)]
    out["macro"] = {k: float(np.mean([p[k] for p in per])) for k in ("within_1s", "within_2.5s", "within_5s", "err_mean_s", "fwhm_mean_s")}
    # confident detections only (peak score >= 0.5)
    out["conf"] = stats(pk >= 0.5)
    return out, np.mean(prof, 0)


def main(runs):
    games = getListGames(["test"])
    res = {}
    plt.figure(figsize=(5, 3.4))
    t = np.arange(-R, R + 1) / FRAMERATE
    for r in runs:
        res[r], p = analyse(r, games)
        print(r, json.dumps(res[r]), flush=True)
        plt.plot(t, p, label=PRETTY.get(r, r))
    plt.xlabel("time relative to annotated event (s)")
    plt.ylabel("mean score / peak score")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "e8_peak_profile.pdf"))
    plt.savefig(os.path.join(OUT, "e8_peak_profile.png"), dpi=150)
    json.dump(res, open(os.path.join(OUT, "e8_peaks.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
