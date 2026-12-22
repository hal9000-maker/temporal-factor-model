"""One same-date universe panel; attention operates across stocks, never across dates."""
import torch
from torch import nn


class CrossSectionalTransformer(nn.Module):
    def __init__(self,factor_count=32,embedding=32,layers=2,heads=4,dropout=.1):
        super().__init__()
        self.factor_count=factor_count
        self.norm=nn.LayerNorm(factor_count*2)
        self.project=nn.Linear(factor_count*2,embedding)
        layer=nn.TransformerEncoderLayer(embedding,heads,embedding*2,dropout,
            activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(embedding),nn.Linear(embedding,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,panel):
        if panel.ndim!=2 or panel.shape[1]!=self.factor_count*2:
            raise ValueError('expected one complete date panel: [stocks, factors + missing indicators]')
        # Batch=one date, tokens=stocks. No ticker-order or time-position encoding.
        h=self.project(self.norm(panel))[None]
        h=self.encoder(h)[0]
        return self.output(h).squeeze(-1)


def ranking_loss(prediction,target,minimum=100):
    good=torch.isfinite(target)
    if int(good.sum())<minimum:raise ValueError('too few observable targets in the date panel')
    if not torch.isfinite(prediction).all():raise ValueError('nonfinite prediction')
    p,y=prediction[good],target[good]
    pc,yc=p-p.mean(),y-y.mean()
    corr=(pc*yc).sum()/torch.sqrt((pc.square().sum()*yc.square().sum()).clamp_min(1e-12))
    return .85*(1-corr)+.15*(p-y).square().mean()
