"""NetVLAD++ spotting model with two interchangeable heads.

head="linear": the official NetVLAD++ head (dropout + FC + sigmoid).
head="proto":  metric-learning head. Projection MLP -> L2-normalised embedding z,
               cosine similarity to learnable class prototypes, scaled + biased,
               sigmoid. Trained with the official BCE plus supervised contrastive loss on z.

Both heads keep the official output format (B, num_classes+1 sigmoid scores, column 0
= background), so the official testSpotting / evaluation code is reused unchanged.
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import OFFICIAL

sys.path.insert(0, OFFICIAL)
from netvlad import NetVLAD  # noqa: E402


class SpotModel(nn.Module):
    def __init__(self, input_size=512, num_classes=17, vocab_size=64, head="linear",
                 emb_dim=128, hidden=512, init_scale=10.0, proj="mlp"):
        super().__init__()
        self.head = head
        self.proj_type = proj
        self.num_classes = num_classes
        self.feature_extractor = nn.Linear(input_size, 512) if input_size != 512 else None
        self.pool_before = NetVLAD(cluster_size=vocab_size // 2, feature_size=512, add_batch_norm=True)
        self.pool_after = NetVLAD(cluster_size=vocab_size // 2, feature_size=512, add_batch_norm=True)
        self.drop = nn.Dropout(p=0.4)
        pooled = 512 * vocab_size
        if head == "linear":
            self.fc = nn.Linear(pooled, num_classes + 1)
        elif head == "mlp":
            # capacity control: same projection MLP as "proto", plain linear classifier, BCE only
            self.proj = nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(inplace=True),
                                      nn.Linear(hidden, emb_dim))
            self.fc = nn.Linear(emb_dim, num_classes + 1)
        elif head == "proto":
            # proj="none": cosine prototypes directly on the NetVLAD++ descriptor
            #              (same parameter count as the linear baseline)
            # proj="linear": single linear projection to emb_dim
            # proj="mlp":    two-layer MLP projection
            if proj == "mlp":
                self.proj = nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(inplace=True),
                                          nn.Linear(hidden, emb_dim))
            elif proj == "linear":
                self.proj = nn.Linear(pooled, emb_dim)
            elif proj == "none":
                self.proj = nn.Identity()
                emb_dim = pooled
            else:
                raise ValueError(proj)
            self.prototypes = nn.Parameter(F.normalize(torch.randn(num_classes + 1, emb_dim), dim=1))
            self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))
            self.bias = nn.Parameter(torch.zeros(num_classes + 1))
        else:
            raise ValueError(head)
        # few-shot novel classes: list of class indices (0..16) and (k, d) prototypes
        self.novel_classes = None
        self.novel_protos = None

    def pool(self, x):
        B, T, D = x.shape
        if self.feature_extractor is not None:
            x = self.feature_extractor(x.reshape(B * T, D)).reshape(B, T, -1)
        h = T // 2
        return torch.cat((self.pool_before(x[:, :h]), self.pool_after(x[:, h:])), dim=1)

    def _embed_from_pooled(self, pooled):
        if self.head == "linear":
            return F.normalize(pooled, dim=1)
        return F.normalize(self.proj(self.drop(pooled)), dim=1)

    def embed(self, x):
        return self._embed_from_pooled(self.pool(x))

    def forward_all(self, x):
        pooled = self.pool(x)
        if self.head == "linear":
            return torch.sigmoid(self.fc(self.drop(pooled))), pooled
        if self.head == "mlp":
            h = self.proj(self.drop(pooled))
            return torch.sigmoid(self.fc(h)), F.normalize(h, dim=1)
        z = self._embed_from_pooled(pooled)
        scale = self.log_scale.exp().clamp(max=100.0)
        logits = scale * z @ F.normalize(self.prototypes, dim=1).t() + self.bias
        return torch.sigmoid(logits), z

    def forward(self, x):
        out, z = self.forward_all(x)
        if self.novel_classes is not None:
            if self.head == "linear":
                z = F.normalize(z, dim=1)
            sims = z @ self.novel_protos.t()                     # (B, k_novel)
            out = out.clone()
            for j, c in enumerate(self.novel_classes):
                # AP is rank-based per class, so any monotone map of the cosine works
                out[:, c + 1] = torch.sigmoid(10.0 * sims[:, j])
        return out


def bce(labels, output, eps=1e-7):
    """Official NetVLAD++ loss (mean BCE over classes), with clamping for stability."""
    output = output.clamp(eps, 1 - eps)
    return torch.mean(labels * -torch.log(output) + (1 - labels) * -torch.log(1 - output))


def supcon(z, y, temperature=0.1):
    """Supervised contrastive loss (Khosla et al., 2020) on L2-normalised z, labels y."""
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = z @ z.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp = torch.exp(sim).masked_fill(eye, 0)
    log_prob = sim - torch.log(exp.sum(dim=1, keepdim=True) + 1e-12)
    pos = (y[:, None] == y[None, :]) & ~eye
    npos = pos.sum(dim=1)
    valid = npos > 0
    if not valid.any():
        return z.sum() * 0
    loss = -(log_prob * pos).sum(dim=1)[valid] / npos[valid]
    return loss.mean()


def focal_bce(labels, output, gamma=2.0, alpha=0.25, eps=1e-7):
    """Focal loss (Lin et al., 2017) with the standard defaults, averaged like bce()."""
    p = output.clamp(eps, 1 - eps)
    pos = alpha * labels * (1 - p) ** gamma * -torch.log(p)
    neg = (1 - alpha) * (1 - labels) * p ** gamma * -torch.log(1 - p)
    return torch.mean(pos + neg)


def weighted_bce(labels, output, pos_weight, eps=1e-7):
    """BCE with a per-class positive weight (pos_weight: (C,) tensor)."""
    p = output.clamp(eps, 1 - eps)
    return torch.mean(pos_weight * labels * -torch.log(p) + (1 - labels) * -torch.log(1 - p))


def supcon_evt(z, labels, temperature=0.1):
    """SupCon variant: anchors and positives are single-label *event* clips only.
    Background clips (column 0) and multi-label clips act only as negatives in the denominator."""
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    ev = labels[:, 1:]
    single = (ev.sum(1) == 1)
    y = ev.argmax(1)
    sim = z @ z.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp = torch.exp(sim).masked_fill(eye, 0)
    log_prob = sim - torch.log(exp.sum(dim=1, keepdim=True) + 1e-12)
    pos = (y[:, None] == y[None, :]) & single[:, None] & single[None, :] & ~eye
    npos = pos.sum(dim=1)
    valid = npos > 0
    if not valid.any():
        return z.sum() * 0
    return (-(log_prob * pos).sum(dim=1)[valid] / npos[valid]).mean()
