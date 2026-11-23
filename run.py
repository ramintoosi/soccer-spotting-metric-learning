"""Train one spotting model and evaluate it on the SoccerNet-v2 test split.

Heads used in the paper
  linear     : --head linear                                   (official NetVLAD++ head)
  cos        : --head proto --proj none --lam 0.0              (cosine prototypes)
  cos+SC     : --head proto --proj none --lam 0.1              (+ SupCon-all)
  lin+SC     : --head linear --lam 0.5                         (+ SupCon-all)
  lin+SC-evt : --head linear --lam 0.5 --supcon evt            (event-only SupCon)

Examples
  python run.py --name e3_linear_f0.10_s1 --head linear --frac 0.10 --seed 1
  python run.py --name e4_cos_s0 --head proto --proj none --drop_rare
  python run.py --name e5_linear_loo-england_epl --head linear --exclude_league england_epl
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import RUNS, OFFICIAL, DATA, LEAGUES, RARE_CLASS_NAMES, select_games
from data import CachedClips
from model import SpotModel, bce, supcon, supcon_evt, focal_bce, weighted_bce
from evaluation import predict_and_evaluate

sys.path.insert(0, OFFICIAL)
from SoccerNet.Downloader import getListGames  # noqa: E402
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2  # noqa: E402


def run_epoch(loader, model, opt, args, train):
    """Returns (mean BCE, mean total loss). Model selection and LR scheduling use BCE
    only (the spotting objective), identical to the baseline criterion."""
    model.train(train)
    tot, tot_bce, n = 0.0, 0.0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            out, z = model.forward_all(x)
            # classification objective; also used for model selection (SupCon is never used for selection)
            if args.loss == "focal":
                l_bce = focal_bce(y, out)
            elif args.loss == "wbce":
                l_bce = weighted_bce(y, out, args.pos_weight_t)
            else:
                l_bce = bce(y, out)
            loss = l_bce
            if args.lam > 0 and train and args.head in ("proto", "linear"):
                # linear head: SupCon on the L2-normalised NetVLAD++ descriptor
                zc = z if args.head == "proto" else torch.nn.functional.normalize(z, dim=1)
                if args.supcon == "evt":
                    loss = loss + args.lam * supcon_evt(zc, y, args.temp)
                else:
                    loss = loss + args.lam * supcon(zc, y.argmax(dim=1), args.temp)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            tot += loss.item() * x.size(0)
            tot_bce += l_bce.item() * x.size(0)
            n += x.size(0)
    return tot_bce / max(n, 1), tot / max(n, 1)


def train(model, tr, va, args, ckpt):
    """Official NetVLAD++ schedule: Adam 1e-3, ReduceLROnPlateau(patience), stop when LR is exhausted."""
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=len(tr) > args.batch_size)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=args.patience)
    best = float("inf")
    for ep in range(args.max_epochs):
        t0 = time.time()
        btr, ltr = run_epoch(tl, model, opt, args, True)
        lva, _ = run_epoch(vl, model, opt, args, False)
        if lva < best:
            best = lva
            torch.save({"epoch": ep + 1, "state_dict": model.state_dict()}, ckpt)
        lr = opt.param_groups[0]["lr"]
        sched.step(lva)
        logging.info(f"ep {ep+1} train {ltr:.4f} (bce {btr:.4f}) val_bce {lva:.4f} best {best:.4f} lr {lr:.1e} ({time.time()-t0:.0f}s)")
        if lr < 2 * sched.eps and sched.num_bad_epochs >= sched.patience:
            logging.info("LR exhausted -> stop")
            break
    model.load_state_dict(torch.load(ckpt)["state_dict"])
    return best


@torch.no_grad()
def embed_clips(model, ds, positions, bs=64):
    model.eval()
    zs = []
    for i in range(0, len(positions), bs):
        x = torch.stack([ds[int(p)][0] for p in positions[i:i + bs]]).cuda()
        zs.append(model.embed(x))
    return torch.cat(zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--features", default="ResNET_TF2_PCA512.npy")
    ap.add_argument("--head", choices=["linear", "mlp", "proto"], default="linear")
    ap.add_argument("--proj", choices=["mlp", "linear", "none"], default="mlp", help="projection of the proto head")
    ap.add_argument("--lam", type=float, default=0.0, help="SupCon weight (proto head)")
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--supcon", choices=["all", "evt"], default="all",
                    help="all: label = argmax (background is a class); evt: single-label event clips only as anchors/positives")
    ap.add_argument("--loss", choices=["bce", "focal", "wbce"], default="bce")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of train/valid games used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_league", default=None)
    ap.add_argument("--drop_rare", action="store_true", help="hold out the rare classes from training")
    ap.add_argument("--fewshot", type=int, nargs="*", default=[])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max_epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--LR", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out = os.path.join(RUNS, args.name)
    os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(out, "log.txt")), logging.StreamHandler()])
    logging.info("args: " + json.dumps(vars(args)))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rare = [EVENT_DICTIONARY_V2[c] for c in RARE_CLASS_NAMES] if args.drop_rare else []
    tr_games = select_games(getListGames(["train"]), args.frac, args.seed, exclude_league=args.exclude_league)
    va_games = select_games(getListGames(["valid"]), args.frac, args.seed, exclude_league=args.exclude_league, min_games=2)
    tr = CachedClips(args.features, "train", tr_games, drop_classes=rare)
    va = CachedClips(args.features, "valid", va_games, drop_classes=rare)
    logging.info(f"train games {len(tr_games)} clips {len(tr)} | valid games {len(va_games)} clips {len(va)}")

    if args.loss == "wbce":
        npos = tr.labels.sum(0)
        w = np.sqrt((len(tr.labels) - npos) / np.maximum(npos, 1))
        args.pos_weight_t = torch.tensor(w, dtype=torch.float32).cuda()
        logging.info("pos_weight " + json.dumps([round(float(x), 2) for x in w]))
    model = SpotModel(input_size=tr.feature_dim, head=args.head, proj=args.proj).cuda()
    t0 = time.time()
    best_val = train(model, tr, va, args, os.path.join(out, "model.pth"))
    train_time = time.time() - t0

    args.pos_weight_t = None
    results = {"args": {k: v for k, v in vars(args).items() if k != "pos_weight_t"}, "train_games": len(tr_games), "train_clips": len(tr),
               "best_val_loss": best_val, "train_time_s": train_time}

    # Standard evaluation on the test split (all games + per league)
    results["test"] = predict_and_evaluate(model, args.features, os.path.join(out, "pred_test"))

    # Few-shot novel classes: prototypes from k labelled clips of the full train split
    if args.fewshot:
        assert args.drop_rare, "--fewshot requires --drop_rare"
        full_tr = CachedClips(args.features, "train")
        rng = np.random.RandomState(1000 + args.seed)
        fs = {}
        for k in args.fewshot:
            for e in range(args.episodes):
                protos = []
                for c in rare:
                    pos = full_tr.clips_with_class(c)
                    pick = rng.choice(pos, size=min(k, len(pos)), replace=False)
                    protos.append(torch.nn.functional.normalize(embed_clips(model, full_tr, pick).mean(0), dim=0))
                model.novel_classes = rare
                model.novel_protos = torch.stack(protos)
                r = predict_and_evaluate(model, args.features, os.path.join(out, f"pred_k{k}_e{e}"),
                                         leagues=False, keep_predictions=False)
                fs[f"k{k}_e{e}"] = r
                logging.info(f"fewshot k={k} ep={e}: " + json.dumps({c: r["all"]["loose"]["per_class"][c] for c in RARE_CLASS_NAMES}))
                model.novel_classes = model.novel_protos = None
        results["fewshot"] = fs

    json.dump(results, open(os.path.join(out, "results.json"), "w"), indent=1)
    logging.info("DONE " + json.dumps({"loose": results["test"]["all"]["loose"]["a_mAP"],
                                       "tight": results["test"]["all"]["tight"]["a_mAP"]}))


if __name__ == "__main__":
    main()
