"""One natural-week stock cross-section, no future-based node filtering."""
import json
from pathlib import Path

from common import np,sequence
import torch


class GraphData:
    def __init__(self,run):
        self.run=Path(run)
        self.meta=json.loads((self.run/'data/manifest.json').read_text())
        self.graph_meta=json.loads((self.run/'graphs/manifest.json').read_text())
        self.features=np.load(self.run/'data/features.npy',mmap_mode='r')
        self.weekly=np.load(self.run/'data/weekly.npy')
        self.offset=np.load(self.run/'graphs/offsets.npy')
        self.arrays={name:np.load(self.run/'graphs'/f'{name}.npy',mmap_mode='r') for name in
            ['nodes','neighbors','weights','labels_raw','labels_rank']}

    def get(self,k):
        part=slice(int(self.offset[k]),int(self.offset[k+1]))
        nodes=np.asarray(self.arrays['nodes'][part],np.int32)
        x=sequence(self.features,int(self.weekly[k]),nodes,22)
        return dict(sequence=torch.from_numpy(x)[None],
            neighbor=torch.from_numpy(np.array(self.arrays['neighbors'][part],dtype=np.int64))[None],
            weight=torch.from_numpy(np.array(self.arrays['weights'][part],dtype=np.float32))[None],
            node_mask=torch.ones((1,len(nodes)),dtype=torch.bool),
            target=torch.from_numpy(np.array(self.arrays['labels_rank'][part],dtype=np.float32))[None],
            nodes=nodes,raw=np.asarray(self.arrays['labels_raw'][part]))
