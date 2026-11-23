"""E7: embedding-space analysis on validation event clips.
For each trained model: embed up to N clips per class (single-label event clips),
then report spectral-clustering NMI/ARI/purity and leave-one-out 1-NN accuracy,
and save a t-SNE figure.

usage: python e7_embed.py e3_linear_f1.00_s0 e6_mlp_f1.00_s0 e3_proto_f1.00_s0
"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from SoccerNet.Evaluation.utils import INVERSE_EVENT_DICTIONARY_V2

from common import RUNS
from data import CachedClips
from model import SpotModel

N_PER_CLASS = 150
OUT = os.path.join(RUNS, "_summary")
PRETTY = {"e3_linear_f1.00_s0": "linear (NetVLAD++)", "e3_cos_f1.00_s0": "cosine prototypes",
          "e3_cossc_f1.00_s0": "cosine + SupCon (λ=0.1)", "e6_linsc_lam0.50_s0": "linear + SupCon (λ=0.5)"}


def purity(y, c):
    return sum(np.bincount(y[c == k]).max() for k in np.unique(c)) / len(y)


@torch.no_grad()
def main(names):
    os.makedirs(OUT, exist_ok=True)
    ds = CachedClips("ResNET_TF2_PCA512.npy", "valid")
    ev = ds.labels[:, 1:]
    single = np.nonzero(ev.sum(1) == 1)[0]
    y_all = ev[single].argmax(1)
    rng = np.random.RandomState(0)
    pick = np.concatenate([rng.choice(single[y_all == c], min(N_PER_CLASS, (y_all == c).sum()), replace=False)
                           for c in range(17) if (y_all == c).sum() > 0])
    y = ds.labels[pick, 1:].argmax(1)
    X = torch.stack([ds[int(i)][0] for i in pick])
    res = {}
    ncol = 2 if len(names) == 4 else len(names)
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4.4 * nrow + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, n in zip(axes, names):
        args = json.load(open(os.path.join(RUNS, n, "results.json")))["args"]
        m = SpotModel(head=args["head"], proj=args.get("proj", "mlp")).cuda()
        m.load_state_dict(torch.load(os.path.join(RUNS, n, "model.pth"))["state_dict"])
        m.eval()
        Z = torch.cat([m.embed(X[i:i + 128].cuda()) for i in range(0, len(X), 128)]).cpu().numpy()
        sim = Z @ Z.T
        np.fill_diagonal(sim, -np.inf)
        nn_acc = float((y[sim.argmax(1)] == y).mean())
        aff = np.clip(Z @ Z.T, 0, None)
        c = SpectralClustering(n_clusters=len(np.unique(y)), affinity="precomputed", random_state=0).fit_predict(aff)
        res[n] = {"dim": int(Z.shape[1]), "nmi": float(normalized_mutual_info_score(y, c)),
                  "ari": float(adjusted_rand_score(y, c)), "purity": float(purity(y, c)), "1nn_acc": nn_acc}
        print(n, res[n], flush=True)
        T = TSNE(n_components=2, init="pca", random_state=0, perplexity=30).fit_transform(Z)
        ax.scatter(T[:, 0], T[:, 1], c=plt.cm.tab20(y), s=4)
        ax.set_title(f"{PRETTY.get(n, n)}  (NMI {res[n]['nmi']:.2f}, 1-NN {nn_acc:.2f})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab20(int(k)), label=INVERSE_EVENT_DICTIONARY_V2[k])
               for k in np.unique(y)]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8)
    fig.tight_layout(rect=(0, 0.1 / nrow, 1, 1))
    fig.savefig(os.path.join(OUT, "e7_tsne.pdf")); fig.savefig(os.path.join(OUT, "e7_tsne.png"), dpi=150)
    json.dump(res, open(os.path.join(OUT, "e7_embedding.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
