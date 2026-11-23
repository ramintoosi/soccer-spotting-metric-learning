"""Revision statistics: sample std (ddof=1) and paired t-tests over matched seeds.

Seeds are matched across heads: for a given seed every head sees the same games
(and, at 100%, the same data order seed), so comparisons use paired t-tests.
Writes runs/_summary/r2_stats.json and prints markdown tables.
"""
import json
import os

import numpy as np
from scipy.stats import ttest_rel, ttest_ind

from common import RUNS

OUT = os.path.join(RUNS, "_summary")
FR = ["0.01", "0.05", "0.10", "0.25", "0.50", "1.00"]


def get(name, metric):
    p = os.path.join(RUNS, name, "results.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["test"]["all"][metric]["a_mAP"] * 100


def seeds(pattern, metric):
    v = [get(pattern.format(s=s), metric) for s in range(3)]
    return v if all(x is not None for x in v) else None


def name_of(head, f, s="{s}"):
    if head == "linsc" and f == "1.00":
        return f"e6_linsc_lam0.50_s{s}"
    if head == "linscE":
        return f"r2_linscE_f{f}_s{s}"
    return f"e3_{head}_f{f}_s{s}"


def fmt(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" if v else "–"


def main():
    res = {"e3": {}, "tests": {}, "lambda": {}}
    heads = ["linear", "cos", "cossc", "linsc", "linscE"]
    print("## E3 (mean ± sample std, n=3)\n| % | " + " | ".join(f"{h} loose | {h} tight" for h in heads) + " |")
    for f in FR:
        row = [str(float(f) * 100)]
        for h in heads:
            for m in ("loose", "tight"):
                v = seeds(name_of(h, f), m)
                res["e3"][f"{h}|{f}|{m}"] = v
                row.append(fmt(v))
        print("| " + " | ".join(row) + " |")

    def test(a, b, tag):
        if a and b:
            d = np.array(a) - np.array(b)
            res["tests"][tag] = {"delta": float(d.mean()), "paired_p": float(ttest_rel(a, b).pvalue),
                                 "welch_p": float(ttest_ind(a, b, equal_var=False).pvalue)}

    for f in FR:
        for m in ("loose", "tight"):
            base = res["e3"].get(f"linear|{f}|{m}")
            for h in ("cos", "linsc", "linscE"):
                test(res["e3"].get(f"{h}|{f}|{m}"), base, f"{h}-linear|{f}|{m}")
            test(res["e3"].get(f"cossc|{f}|{m}"), res["e3"].get(f"cos|{f}|{m}"), f"cossc-cos|{f}|{m}")
            test(res["e3"].get(f"linscE|{f}|{m}"), res["e3"].get(f"linsc|{f}|{m}"), f"linscE-linsc|{f}|{m}")
    for lam in ("0.25", "0.50", "1.00"):
        for m in ("loose", "tight"):
            a = seeds(f"e6_linsc_lam{lam}_s{{s}}", m)
            res["lambda"][f"linear|{lam}|{m}"] = a
            test(a, res["e3"].get(f"linear|1.00|{m}"), f"linsc{lam}-linear|1.00|{m}")
    for m in ("loose", "tight"):
        a = seeds("e6_cossc_lam1.00_s{s}", m)
        res["lambda"][f"cos|1.00|{m}"] = a
        test(a, res["e3"].get(f"cos|1.00|{m}"), f"cossc1.00-cos|1.00|{m}")
    print("\n## Tests (delta, paired p, Welch p)")
    for k, v in res["tests"].items():
        print(f"{k}: {v['delta']:+.2f}  paired p={v['paired_p']:.4f}  welch p={v['welch_p']:.4f}")
    json.dump(res, open(os.path.join(OUT, "r2_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
