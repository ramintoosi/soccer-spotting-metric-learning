"""Shared paths and helpers."""
import os
import random

# Root folder for data, caches and runs (override with the S3_ROOT environment variable).
S3 = os.environ.get("S3_ROOT", os.path.join(os.path.expanduser("~"), "s3"))
DATA = os.environ.get("SOCCERNET_PATH", os.path.join(S3, "data"))   # SoccerNet-v2 features + labels
CACHE = os.path.join(S3, "cache")        # fp16 memmap clip caches (build_cache.py)
RUNS = os.path.join(S3, "runs")          # one folder per training run
OFFICIAL = os.path.join(S3, "sn-spotting", "Benchmarks", "TemporallyAwarePooling", "src")

FRAMERATE = 2
WINDOW_SEC = 15
WINDOW = WINDOW_SEC * FRAMERATE          # 30 frames per clip
NUM_CLASSES = 17

LEAGUES = ["england_epl", "europe_uefa-champions-league", "france_ligue-1",
           "germany_bundesliga", "italy_serie-a", "spain_laliga"]

# SoccerNet-v2 class indices (EVENT_DICTIONARY_V2) of the naturally rare events
RARE_CLASS_NAMES = ["Penalty", "Red card", "Yellow->red card"]


def league_of(game):
    return game.split("/")[0]


def select_games(games, frac=1.0, seed=0, exclude_league=None, only_league=None, min_games=1):
    """Deterministic subset of games. The same (frac, seed) gives the same games for every head."""
    g = [x for x in games
         if (exclude_league is None or league_of(x) != exclude_league)
         and (only_league is None or league_of(x) == only_league)]
    if frac >= 1.0:
        return g
    rng = random.Random(seed)
    g = sorted(g)
    rng.shuffle(g)
    n = max(min_games, int(round(frac * len(g))))
    return sorted(g[:n])
