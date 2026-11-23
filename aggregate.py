"""Collect runs/*/results.json into tables (markdown) and figures for the paper."""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RUNS, LEAGUES, RARE_CLASS_NAMES

OUT = os.path.join(RUNS, "_summary")
os.makedirs(OUT, exist_ok=True)


def load():
    R = {}
    for f in glob.glob(os.path.join(RUNS, "*", "results.json")):
        R[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    return R


def ms(v):
    v = [x * 100 for x in v]
    return (f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.2f}") if v else "–"


def main():
    R = load()
    lines = [f"# S3 results ({len(R)} runs)\n"]

    # E3 label efficiency
    e3 = defaultdict(lambda: defaultdict(list))
    for n, r in R.items():
        m = re.match(r"e3_(\w+)_f([\d.]+)_s(\d+)", n) or re.match(r"e6_(linsc)_lam0.50()_s(\d+)", n)
        if m and m.group(2) == "":
            e3[("linsc", 1.0)]["loose"].append(r["test"]["all"]["loose"]["a_mAP"])
            e3[("linsc", 1.0)]["tight"].append(r["test"]["all"]["tight"]["a_mAP"])
        elif m:
            e3[(m.group(1), float(m.group(2)))]["loose"].append(r["test"]["all"]["loose"]["a_mAP"])
            e3[(m.group(1), float(m.group(2)))]["tight"].append(r["test"]["all"]["tight"]["a_mAP"])
    fracs = sorted({f for _, f in e3})
    heads = [h for h in ["linear", "cos", "cossc", "linsc"] if any(k[0] == h for k in e3)]
    lines.append("## E3 label efficiency (test Average-mAP %, mean ± std over seeds)\n")
    lines.append("| % games | " + " | ".join(f"{h} loose | {h} tight" for h in heads) + " |")
    lines.append("|---" * (1 + 2 * len(heads)) + "|")
    for f in fracs:
        row = [f"{f*100:g}"]
        for h in heads:
            row += [ms(e3[(h, f)]["loose"]), ms(e3[(h, f)]["tight"])]
        lines.append("| " + " | ".join(row) + " |")
    for metric in ("loose", "tight"):
        plt.figure(figsize=(5, 3.6))
        for h, lab in [("linear", "NetVLAD++ (linear head)"), ("cos", "Cosine-prototype head"),
                       ("cossc", "Cosine-prototype + SupCon (λ=0.1)"), ("linsc", "Linear + SupCon (λ=0.5)")]:
            xs = [f for f in fracs if e3[(h, f)][metric]]
            if not xs:
                continue
            mu = np.array([np.mean(e3[(h, f)][metric]) * 100 for f in xs])
            sd = np.array([np.std(e3[(h, f)][metric], ddof=1) * 100 for f in xs])
            plt.plot([x * 100 for x in xs], mu, marker="o", label=lab)
            plt.fill_between([x * 100 for x in xs], mu - sd, mu + sd, alpha=0.2)
        plt.xscale("log")
        plt.xlabel("% of annotated training games")
        plt.ylabel(f"Average-mAP ({metric}) %")
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT, f"e3_label_efficiency_{metric}.pdf"))
        plt.savefig(os.path.join(OUT, f"e3_label_efficiency_{metric}.png"), dpi=150)
        plt.close()

    # Per-class at 10 %
    lines.append("\n## Per-class loose Average-mAP at 1% labels (seed 0)\n")
    a, b = R.get("e3_linear_f0.01_s0"), R.get("e3_cos_f0.01_s0")
    if a and b:
        lines.append("| class | linear | cos | Δ |\n|---|---|---|---|")
        for c, v in a["test"]["all"]["loose"]["per_class"].items():
            w = b["test"]["all"]["loose"]["per_class"][c]
            lines.append(f"| {c} | {v*100:.1f} | {w*100:.1f} | {(w-v)*100:+.1f} |")

    # E4 few-shot rare classes
    lines.append("\n## E4 few-shot rare classes (loose Average-mAP %, mean over episodes)\n")
    lines.append("| head | k | " + " | ".join(RARE_CLASS_NAMES) + " | mean |\n|---" * 1 + "|---" * (len(RARE_CLASS_NAMES) + 2) + "|")
    for h in ["linear", "cos", "cossc"]:
        r = R.get(f"e4_{h}_s0")
        if not r:
            continue
        ks = sorted({int(k.split("_")[0][1:]) for k in r["fewshot"]})
        for k in ks:
            eps = [v for kk, v in r["fewshot"].items() if kk.startswith(f"k{k}_")]
            vals = [np.mean([e["all"]["loose"]["per_class"][c] for e in eps]) * 100 for c in RARE_CLASS_NAMES]
            lines.append(f"| {h} | {k} | " + " | ".join(f"{v:.1f}" for v in vals) + f" | {np.mean(vals):.1f} |")
    for h in ["linear", "cos", "cossc"]:
        r = R.get(f"e3_{h}_f1.00_s0")
        if r:
            vals = [r["test"]["all"]["loose"]["per_class"][c] * 100 for c in RARE_CLASS_NAMES]
            lines.append(f"| {h} (fully supervised, all classes) | – | " + " | ".join(f"{v:.1f}" for v in vals) + f" | {np.mean(vals):.1f} |")

    # E5 leave-one-league-out
    lines.append("\n## E5 leave-one-league-out (loose Average-mAP % on held-out league's test games)\n")
    lines.append("| league | linear in-domain | linear LOO | cos in-domain | cos LOO |\n|---|---|---|---|---|")
    for L in [x for x in LEAGUES if x != "france_ligue-1"]:
        row = [L]
        for h in ["linear", "cos"]:
            ind = R.get(f"e3_{h}_f1.00_s0")
            loo = R.get(f"e5_{h}_loo-{L}")
            row.append(f"{ind['test'][L]['loose']['a_mAP']*100:.1f}" if ind and L in ind["test"] else "–")
            row.append(f"{loo['test'][L]['loose']['a_mAP']*100:.1f}" if loo and L in loo["test"] else "–")
        lines.append("| " + " | ".join(row) + " |")

    # E4 (revised): event-centred support, e4_fewshot.py
    p = os.path.join(OUT, "e4_centred.json")
    if os.path.exists(p):
        E4 = json.load(open(p))
        lines.append("\n## E4 (revised) few-shot held-out classes, event-centred support (loose AP %, mean ± std over 5 episodes)\n")
        lines.append("| model | scoring | k | " + " | ".join(RARE_CLASS_NAMES) + " |\n|---|---|---|" + "---|" * len(RARE_CLASS_NAMES))
        for run, out in E4.items():
            cfg = sorted({(t.split("|")[0], int(t.split("|")[1])) for t in out}, key=lambda x: (x[0], x[1]))
            for v, k in cfg:
                vals = np.array([[out[t][c] for c in RARE_CLASS_NAMES] for t in out if t.startswith(f"{v}|{k}|")]) * 100
                lines.append(f"| {run} | {v} | {k} | " + " | ".join(f"{m:.1f} ± {sd:.1f}" for m, sd in zip(vals.mean(0), vals.std(0))) + " |")

    # E6 lambda sweep at full data
    lines.append("\n## E6 SupCon weight sweep, 100% data (test Avg-mAP %, mean ± std over seeds)\n| head | λ | loose | tight |\n|---|---|---|---|")
    sweep = defaultdict(lambda: defaultdict(list))
    for n, r in R.items():
        m = re.match(r"e6_(cossc|linsc)_lam([\d.]+)_s(\d+)", n)
        key = None
        if m:
            key = (m.group(1), float(m.group(2)))
        m2 = re.match(r"e3_(linear|cos|cossc|linsc)_f1.00_s(\d+)", n)
        if m2:
            key = {"linear": ("linsc", 0.0), "cos": ("cossc", 0.0), "cossc": ("cossc", 0.1), "linsc": ("linsc", 0.5)}[m2.group(1)]
        if key:
            sweep[key]["loose"].append(r["test"]["all"]["loose"]["a_mAP"])
            sweep[key]["tight"].append(r["test"]["all"]["tight"]["a_mAP"])
    for (h, l) in sorted(sweep):
        lines.append(f"| {'linear' if h == 'linsc' else 'cos'} | {l:g} | {ms(sweep[(h, l)]['loose'])} | {ms(sweep[(h, l)]['tight'])} |")

    # E7 / E8
    for fn, title in [("e7_embedding.json", "E7 embedding analysis (validation event clips)"),
                      ("e8_peaks.json", "E8 score-peak analysis around test events")]:
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            d = json.load(open(p))
            keys = list(next(iter(d.values())).keys())
            lines.append(f"\n## {title}\n| run | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
            for run, v in d.items():
                lines.append(f"| {run} | " + " | ".join(f"{v[k]:.3f}" if isinstance(v[k], float) else str(v[k]) for k in keys) + " |")

    # E6 ablation
    lines.append("\n## E6 ablation: head design and SupCon weight (diagnostic runs, seed 0)\n| run | loose | tight |\n|---|---|---|")
    for n in sorted(R):
        if n.startswith("d_"):
            t = R[n]["test"]["all"]
            lines.append(f"| {n} | {t['loose']['a_mAP']*100:.2f} | {t['tight']['a_mAP']*100:.2f} |")

    open(os.path.join(OUT, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
