"""Independent per-stock Transformer with one return-ranking head."""
import torch
from torch import nn


class TemporalEncoder(nn.Module):
    def __init__(self, factor_count=32, lookback=22, embedding=32, layers=2, heads=4, dropout=.1):
        super().__init__()
        self.factor_count, self.lookback = factor_count, lookback
        self.norm = nn.LayerNorm(factor_count*2)
        self.project = nn.Linear(factor_count*2, embedding)
        self.position = nn.Parameter(torch.empty(lookback, embedding))
        nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(embedding, heads, embedding*2, dropout,
                    activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool = nn.Linear(embedding, 1)
        self.output = nn.Sequential(nn.LayerNorm(embedding), nn.Linear(embedding, 16),
                                    nn.GELU(), nn.Linear(16, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.lookback, self.factor_count*2):
            raise ValueError('expected stocks x lookback x (factors + missing indicators)')
        h = self.encoder(self.project(self.norm(x)) + self.position[None])
        attention = self.pool(h).squeeze(-1).softmax(dim=1)
        return self.output((attention[..., None]*h).sum(dim=1)).squeeze(-1)


def ranking_loss(prediction, target):
    if len(target) < 20 or not torch.isfinite(target).all():
        raise ValueError('invalid ranking targets')
    p, y = prediction-prediction.mean(), target-target.mean()
    corr = (p*y).sum() / torch.sqrt((p.square().sum()*y.square().sum()).clamp_min(1e-12))
    return .85*(1-corr) + .15*(prediction-target).square().mean()
