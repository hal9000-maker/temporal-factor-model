"""User-diagram TimeEncoder + gated mean GraphSAGE + three prediction heads."""

from __future__ import annotations

import torch
from torch import nn


class GatedMeanSAGE(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.self_map = nn.Linear(input_dim, output_dim)
        self.neighbor_map = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(2 * output_dim, output_dim)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, h: torch.Tensor, neighbor: torch.Tensor, weight: torch.Tensor,
                node_mask: torch.Tensor) -> torch.Tensor:
        batch = torch.arange(h.shape[0], device=h.device)[:, None, None]
        linked = h[batch, neighbor.long()]
        aggregate = (linked * weight[..., None]).sum(dim=2)
        own = self.self_map(h)
        other = self.neighbor_map(aggregate)
        trust_self = torch.sigmoid(self.gate(torch.cat((own, other), dim=-1)))
        updated = self.activation(trust_self * own + (1 - trust_self) * other + self.skip(h))
        return updated * node_mask[..., None]


class TimeEncoderGraphSAGE(nn.Module):
    def __init__(self, factor_count: int = 64, lookback: int = 22, embedding: int = 32,
                 graph_hidden: int = 16, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.factor_count = factor_count
        self.lookback = lookback
        self.embedding = nn.Linear(factor_count * 2, embedding)
        self.norm = nn.LayerNorm(factor_count * 2)
        self.position = nn.Parameter(torch.zeros(lookback, embedding))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=embedding, nhead=heads,
                  dim_feedforward=embedding * 2, dropout=dropout, activation="gelu",
                  batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.pool = nn.Linear(embedding, 1)
        self.sage1 = GatedMeanSAGE(embedding, graph_hidden)
        self.sage2 = GatedMeanSAGE(graph_hidden, graph_hidden)
        self.outputs = nn.ModuleList([nn.Sequential(nn.Linear(graph_hidden, graph_hidden),
                        nn.GELU(), nn.Linear(graph_hidden, 1)) for _ in range(3)])

    def forward(self, sequence: torch.Tensor, neighbor: torch.Tensor, weight: torch.Tensor,
                node_mask: torch.Tensor, graph_enabled: bool = True) -> torch.Tensor:
        batch_size, stocks, steps, channels = sequence.shape
        if steps != self.lookback or channels != self.factor_count * 2:
            raise ValueError(f"expected [B,N,{self.lookback},{self.factor_count * 2}]")
        x = sequence.reshape(batch_size * stocks, steps, channels)
        x = self.embedding(self.norm(x)) + self.position[None]
        x = self.encoder(x)
        attention = torch.softmax(self.pool(x).squeeze(-1), dim=-1)
        h = (attention[..., None] * x).sum(dim=1).reshape(batch_size, stocks, -1)
        if not graph_enabled:
            weight = torch.zeros_like(weight)
        h = self.sage1(h, neighbor, weight, node_mask)
        h = self.sage2(h, neighbor, weight, node_mask)
        return torch.cat([head(h) for head in self.outputs], dim=-1) * node_mask[..., None]


def rank_mse_loss(prediction: torch.Tensor, target: torch.Tensor,
                  node_mask: torch.Tensor, corr_weight: float = 0.85) -> torch.Tensor:
    """Smooth Pearson-on-ranked-label surrogate plus MSE; not exact Spearman gradient."""
    losses = []
    for b in range(prediction.shape[0]):
        for task in range(3):
            valid = node_mask[b] & torch.isfinite(target[b, :, task])
            if int(valid.sum()) < 20:
                continue
            p = prediction[b, valid, task]
            y = target[b, valid, task]
            pc, yc = p - p.mean(), y - y.mean()
            corr = (pc * yc).sum() / (torch.sqrt((pc.square().sum() * yc.square().sum()).clamp_min(1e-12)))
            mse = (p - y).square().mean()
            losses.append(corr_weight * (1 - corr) + (1 - corr_weight) * mse)
    if not losses:
        raise ValueError("batch has no valid multitask labels")
    return torch.stack(losses).mean()
