"""Test-split prediction (same protocol as the official NetVLAD++ testSpotting:
sliding 15 s window with stride 1 frame centred on each frame, NMS window 30 s,
threshold 0) and evaluation with the official SoccerNet Average-mAP, both
'loose' and 'tight', on all test games and per league."""
import json
import os
import shutil

import numpy as np
import torch
from SoccerNet.Downloader import getListGames
import SoccerNet.Evaluation.ActionSpotting as _AS
from SoccerNet.Evaluation.ActionSpotting import evaluate
from SoccerNet.Evaluation.utils import INVERSE_EVENT_DICTIONARY_V2

from common import DATA, WINDOW, FRAMERATE, LEAGUES, NUM_CLASSES, league_of

NMS_WINDOW_SEC = 30
NMS_THRESHOLD = 0.0


def nms(scores, window, thresh=0.0):
    s = scores.copy()
    out = []
    while s.max() >= thresh:
        i = int(s.argmax())
        out.append((i, float(s[i])))
        lo, hi = int(max(-(window / 2) + i, 0)), int(min(i + int(window / 2), len(s)))
        s[lo:hi] = -1
    return out


@torch.no_grad()
def predict_half(model, feat, bs=512):
    """feat: (n, D) numpy -> (n, 17) scores, official clip layout (off = window/2)."""
    f = torch.from_numpy(feat).cuda()
    n = f.shape[0]
    off = WINDOW // 2
    rel = torch.arange(-off, WINDOW - off, device=f.device)
    starts = torch.arange(0, n - 1, device=f.device)   # official: arange(0, n-1, 1)
    outs = []
    for b in range(0, len(starts), bs):
        idx = (starts[b:b + bs, None] + rel[None, :]).clamp(0, n - 1)
        outs.append(model(f[idx])[:, 1:].float().cpu())
    return torch.cat(outs).numpy()


def predict(model, features, out_dir, games):
    model.eval()
    for g in games:
        preds = []
        for h in (1, 2):
            feat = np.load(os.path.join(DATA, g, f"{h}_{features}"))
            feat = feat.reshape(-1, feat.shape[-1]).astype(np.float32)
            sc = predict_half(model, feat)
            for c in range(NUM_CLASSES):
                for i, conf in nms(sc[:, c], NMS_WINDOW_SEC * FRAMERATE, NMS_THRESHOLD):
                    sec = i // FRAMERATE
                    preds.append({"gameTime": f"{h} - {int(sec // 60)}:{int(sec % 60)}",
                                  "label": INVERSE_EVENT_DICTIONARY_V2[c],
                                  "position": str(int(i / FRAMERATE * 1000)),
                                  "half": str(h), "confidence": str(conf)})
        d = os.path.join(out_dir, g)
        os.makedirs(d, exist_ok=True)
        json.dump({"UrlLocal": g, "predictions": preds}, open(os.path.join(d, "results_spotting.json"), "w"))


def _summ(r):
    return {"a_mAP": float(r["a_mAP"]),
            "per_class": {INVERSE_EVENT_DICTIONARY_V2[i]: float(v) for i, v in enumerate(r["a_mAP_per_class"])},
            "a_mAP_visible": float(r["a_mAP_visible"]), "a_mAP_unshown": float(r["a_mAP_unshown"])}


def eval_games(pred_dir, games):
    """Official evaluate() restricted to `games` (it reads the game list from its
    module-level getListGames, which we temporarily replace)."""
    res = {}
    orig = _AS.getListGames
    _AS.getListGames = lambda *a, **k: list(games)
    try:
        for metric in ("loose", "tight"):
            r = evaluate(SoccerNet_path=DATA, Predictions_path=pred_dir,
                         prediction_file="results_spotting.json", split="test", version=2, metric=metric)
            res[metric] = _summ(r)
    finally:
        _AS.getListGames = orig
    return res


def predict_and_evaluate(model, features, pred_dir, leagues=True, keep_predictions=True):
    games = getListGames(["test"])
    predict(model, features, pred_dir, games)
    out = {"all": eval_games(pred_dir, games)}
    if leagues:
        for L in LEAGUES:
            gl = [g for g in games if league_of(g) == L]
            if gl:
                out[L] = eval_games(pred_dir, gl)
                out[L]["n_games"] = len(gl)
    if not keep_predictions:
        shutil.rmtree(pred_dir, ignore_errors=True)
    return out
