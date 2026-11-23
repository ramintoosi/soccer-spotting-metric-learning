"""Build fp16 memory-mapped clip caches for train/valid, replicating the official
NetVLAD++ training clips (non-overlapping 15 s windows, replicate-last padding,
label at frame // window). All parallel runs then share one OS page cache.

usage: python build_cache.py --features ResNET_TF2_PCA512.npy
"""
import argparse
import json
import os

import numpy as np
from tqdm import tqdm
from SoccerNet.Downloader import getListGames
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

from common import DATA, CACHE, WINDOW, FRAMERATE, NUM_CLASSES


def n_clips(n_frames, stride=WINDOW):
    # official feats2clip: idx = arange(0, n-1, stride)
    return len(range(0, n_frames - 1, stride))


def clips_of(feat, stride=WINDOW, clip_length=WINDOW):
    starts = np.arange(0, feat.shape[0] - 1, stride)
    idx = starts[:, None] + np.arange(clip_length)[None, :]
    idx = np.clip(idx, 0, feat.shape[0] - 1)
    return feat[idx]


def labels_of(game_dir, nclips_half):
    lab = [np.zeros((nclips_half[0], NUM_CLASSES + 1), np.uint8),
           np.zeros((nclips_half[1], NUM_CLASSES + 1), np.uint8)]
    for L in lab:
        L[:, 0] = 1
    ann = json.load(open(os.path.join(game_dir, "Labels-v2.json")))
    for a in ann["annotations"]:
        if a["label"] not in EVENT_DICTIONARY_V2:
            continue
        t = a["gameTime"]
        half = int(t[0])
        frame = FRAMERATE * (int(t[-2:]) + 60 * int(t[-5:-3]))
        c = frame // WINDOW
        if half not in (1, 2) or c >= lab[half - 1].shape[0]:
            continue
        lab[half - 1][c, 0] = 0
        lab[half - 1][c, EVENT_DICTIONARY_V2[a["label"]] + 1] = 1
    return lab


def build(split, features):
    out = os.path.join(CACHE, features.replace(".npy", ""), split)
    if os.path.exists(os.path.join(out, "DONE")):
        print("cache exists:", out)
        return
    os.makedirs(out, exist_ok=True)
    games = getListGames([split])
    shapes = []
    for g in games:
        s = [np.load(os.path.join(DATA, g, f"{h}_{features}"), mmap_mode="r").shape for h in (1, 2)]
        shapes.append(s)
    dim = shapes[0][0][-1]
    counts = [(n_clips(s[0][0]), n_clips(s[1][0])) for s in shapes]
    N = sum(a + b for a, b in counts)
    print(f"{split}: {len(games)} games, {N} clips, dim {dim}")
    feats = np.lib.format.open_memmap(os.path.join(out, "feats.npy"), mode="w+",
                                      dtype=np.float16, shape=(N, WINDOW, dim))
    labels = np.zeros((N, NUM_CLASSES + 1), np.uint8)
    game_idx = np.zeros(N, np.int32)
    half_idx = np.zeros(N, np.int8)
    clip_idx = np.zeros(N, np.int32)
    p = 0
    for gi, g in enumerate(tqdm(games)):
        lab = labels_of(os.path.join(DATA, g), counts[gi])
        for h in (1, 2):
            f = np.load(os.path.join(DATA, g, f"{h}_{features}")).reshape(-1, dim)
            c = clips_of(f)
            n = c.shape[0]
            assert n == counts[gi][h - 1]
            feats[p:p + n] = c.astype(np.float16)
            labels[p:p + n] = lab[h - 1]
            game_idx[p:p + n] = gi
            half_idx[p:p + n] = h
            clip_idx[p:p + n] = np.arange(n)
            p += n
    feats.flush()
    np.save(os.path.join(out, "labels.npy"), labels)
    np.save(os.path.join(out, "game_idx.npy"), game_idx)
    np.save(os.path.join(out, "half_idx.npy"), half_idx)
    np.save(os.path.join(out, "clip_idx.npy"), clip_idx)
    json.dump(games, open(os.path.join(out, "games.json"), "w"))
    open(os.path.join(out, "DONE"), "w").write("ok")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="ResNET_TF2_PCA512.npy")
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    a = ap.parse_args()
    for s in a.splits:
        build(s, a.features)
