"""NT-Xent (InfoNCE) and optional multi-positive / hard-negative contrastive loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ntxent_loss(
    z_a: torch.Tensor,
    z_p: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    z_a, z_p: L2-normalized embeddings [B, D].
    Positive pair is (i,i); negatives are z_p[j] for j != i.
    Symmetric NT-Xent: mean of loss(a->p) and loss(p->a).
    """
    assert z_a.shape == z_p.shape
    b = z_a.size(0)
    device = z_a.device
    logits = (z_a @ z_p.T) / temperature
    labels = torch.arange(b, device=device)
    la = F.cross_entropy(logits, labels)
    lp = F.cross_entropy(logits.T, labels)
    return (la + lp) * 0.5


def supcon_hard_negatives_loss(
    z_anchor: torch.Tensor,
    z_positive: torch.Tensor,
    z_negatives: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """
    z_anchor, z_positive: [B, D]
    z_negatives: [B, K, D] — K negative embeddings per anchor (L2-normalized).
    Classifier over [pos, neg_1, ..., neg_K] for each row.
    """
    b, d = z_anchor.shape
    k = z_negatives.size(1)
    logits_list = []
    for i in range(b):
        pos = (z_anchor[i : i + 1] @ z_positive[i : i + 1].T).squeeze() / temperature
        # z_negatives[i]: [K, D] -> logits vs anchor: shape [K]
        negs = (z_anchor[i : i + 1] @ z_negatives[i].T).reshape(-1) / temperature
        # stack: [1 + K]
        row = torch.cat([pos.unsqueeze(0), negs], dim=0)
        logits_list.append(row)
    logits = torch.stack(logits_list, dim=0)
    target = torch.zeros(b, dtype=torch.long, device=z_anchor.device)
    return F.cross_entropy(logits, target)
