import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from common import CACHE, NUM_CLASSES


class CachedClips(Dataset):
    """Training/validation clips from the fp16 memmap cache.

    games: optional list of game names to keep (label-fraction / league splits).
    drop_classes: class indices (0..16); clips containing them are removed
                  (used to hold out novel classes for few-shot experiments).
    """

    def __init__(self, features, split, games=None, drop_classes=()):
        d = os.path.join(CACHE, features.replace(".npy", ""), split)
        self.feats = np.load(os.path.join(d, "feats.npy"), mmap_mode="r")
        labels = np.load(os.path.join(d, "labels.npy"))
        gi = np.load(os.path.join(d, "game_idx.npy"))
        self.all_games = json.load(open(os.path.join(d, "games.json")))
        mask = np.ones(len(labels), bool)
        if games is not None:
            keep = {i for i, g in enumerate(self.all_games) if g in set(games)}
            mask &= np.isin(gi, list(keep))
        for c in drop_classes:
            mask &= labels[:, c + 1] == 0
        self.idx = np.nonzero(mask)[0]
        self.labels = labels[self.idx].astype(np.float32)
        self.game_idx = gi[self.idx]
        self.num_classes = NUM_CLASSES
        self.feature_dim = self.feats.shape[-1]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = np.asarray(self.feats[self.idx[i]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(self.labels[i])

    def clips_with_class(self, c):
        """Positions (into this dataset) of clips labelled with class c."""
        return np.nonzero(self.labels[:, c + 1] > 0)[0]
