"""Shared-parameter panel training; future labels only mask loss, never context membership."""
import json
from pathlib import Path
from common import np
import torch


class DailyPanels:
    def __init__(self,run):
        self.run=Path(run)
        self.meta=json.loads((self.run/'data/manifest.json').read_text())
        self.features=np.load(self.run/'data/features.npy',mmap_mode='r')
        self.candidates=np.load(self.run/'data/candidates.npy',mmap_mode='r')
        self.labels=np.load(self.run/'data/labels.npy',mmap_mode='r')

    def get(self,day):
        nodes=np.flatnonzero(self.candidates[day])
        x=np.array(self.features[day,nodes],dtype=np.float32,copy=True)
        missing=~np.isfinite(x);x[missing]=0
        panel=np.concatenate([x,missing.astype(np.float32)],axis=1)
        y=np.array(self.labels[day,nodes],dtype=np.float32,copy=True)
        return dict(panel=torch.from_numpy(panel),target=torch.from_numpy(y),nodes=nodes,day=int(day))
