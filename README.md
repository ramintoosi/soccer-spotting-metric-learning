# Metric Learning for Soccer Action Spotting

This repository holds the code for the paper:

> **Metric learning for soccer action spotting: Label efficiency, temporal precision and few-shot rare events**
> Banafshe Ghardashbegi (Tarbiat Modares University), Ramin Toosi (University of Tehran), Azim Akhtarshenas (Universitat Politècnica de València).

The paper studies metric-learning heads for the NetVLAD++ action-spotting architecture on SoccerNet-v2:

- **Cosine-prototype head.** It has the same size as the linear head and is more stable when only a few games are annotated.
- **Supervised contrastive (SupCon) auxiliary loss.** It raises tight Average-mAP by up to 18% at full data and adds no inference cost. The gain depends on treating background clips as a contrastive class.
- **Training-free few-shot spotting.** Event classes never seen in training are spotted with prototypes imprinted from *event-centred* support windows.
- **Additional studies.** Label-efficiency curves for game-level budgets from 1% to 100% of the games, a leave-one-league-out evaluation, and an analysis of score peaks and the embedding space.

## Setup

```bash
pip install -r requirements.txt

# Official NetVLAD++ code (pooling layers and evaluation are imported from it)
export S3_ROOT=$HOME/s3                     # data, caches and runs go here
git clone https://github.com/SoccerNet/sn-spotting $S3_ROOT/sn-spotting
```

`common.py` expects the NetVLAD++ sources at `$S3_ROOT/sn-spotting/Benchmarks/TemporallyAwarePooling/src`.

Download the SoccerNet-v2 labels and the ResNet-152 PCA-512 features (`ResNET_TF2_PCA512.npy`) to `$S3_ROOT/data`, or set `SOCCERNET_PATH`:

```python
from SoccerNet.Downloader import SoccerNetDownloader
d = SoccerNetDownloader(LocalDirectory="<S3_ROOT>/data")
d.downloadGames(files=["Labels-v2.json", "1_ResNET_TF2_PCA512.npy", "2_ResNET_TF2_PCA512.npy"],
                split=["train", "valid", "test"])
```

Build the training-clip caches once:

```bash
python build_cache.py --features ResNET_TF2_PCA512.npy
```

## Training

A single run:

```bash
python run.py --name e3_linsc_f1.00_s0 --head linear --lam 0.5            # linear + SupCon
python run.py --name e3_cos_f0.10_s0   --head proto --proj none --frac 0.1 # cosine head, 10% of games
```

| Head in the paper | Arguments |
|---|---|
| linear (NetVLAD++) | `--head linear` |
| cos | `--head proto --proj none --lam 0.0` |
| cos+SC | `--head proto --proj none --lam 0.1` |
| lin+SC | `--head linear --lam 0.5` |
| lin+SC-evt | `--head linear --lam 0.5 --supcon evt` |

Other options:

| Option | Effect |
|---|---|
| `--frac`, `--seed` | annotation budget and seed |
| `--drop_rare` | hold out Penalty, Red card and Yellow→red card |
| `--exclude_league` | leave-one-league-out |
| `--loss focal` / `--loss wbce` | imbalance-aware baselines |

Every training run used in the paper is listed in `experiments/paper_runs.txt`. To run them all through the job queue:

```bash
python queue_runner.py experiments/paper_runs.txt --slots 1
```

Each run writes `$S3_ROOT/runs/<name>/results.json` (test loose and tight Average-mAP) and `model.pth`.

## Analyses

| Script | Paper |
|---|---|
| `aggregate.py` | tables and label-efficiency figures from all runs |
| `r2_stats.py` | sample std and paired *t*-tests over matched seeds |
| `e4_fewshot.py` | few-shot spotting of held-out classes (Tables 6, 7 and Supplementary Table S1) |
| `e7_embed.py` | spectral clustering, 1-NN and t-SNE of the embeddings (Table 9, Fig. 4) |
| `e8_peaks.py` | score-peak analysis around test events (Table 5, Fig. 3) |

```bash
# few-shot: select the probe C on validation, then evaluate on test
python e4_fewshot.py e4_linear_s0 e4_cos_s0 e4_cossc_s0 --split valid --ks 10 --probe_c 0.001 0.01 0.1 1 --out e4_valid_probe.json
python e4_fewshot.py e4_linear_s0 e4_cos_s0 --ks 1 5 10 20 --probe_c 0.001 --out e4_test.json
python e4_fewshot.py e4_cossc_s0 --ks 1 5 10 20 --probe_c 0.01 --out e4_test.json

# imprinting with all training events into fully supervised models
python e4_fewshot.py e3_linear_f1.00_s0 e3_cos_f1.00_s0 --ks 1000 --episodes 1 --out e4_allclass.json

python e8_peaks.py e3_linear_f1.00_s0 e6_linsc_lam0.50_s0 e6_linsc_lam1.00_s0 e3_cos_f1.00_s0 e3_cossc_f1.00_s0 e6_cossc_lam1.00_s0
python e7_embed.py e3_linear_f1.00_s0 e3_cos_f1.00_s0 e6_linsc_lam0.50_s0 e3_cossc_f1.00_s0
python r2_stats.py && python aggregate.py
```

Summaries and figures are written to `$S3_ROOT/runs/_summary/`.

## Citation

The citation will be added after publication.

## Acknowledgements

This code builds on the official [SoccerNet](https://www.soccer-net.org/) NetVLAD++ implementation and the SoccerNet-v2 dataset.
