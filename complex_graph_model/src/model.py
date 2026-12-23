"""Unchanged legacy architecture with chunked independent temporal encoding."""
import torch
from legacy_network import TimeEncoderGraphSAGE,rank_mse_loss


class ChunkedGraphModel(TimeEncoderGraphSAGE):
    def forward(self,sequence,neighbor,weight,node_mask,graph_enabled=True,chunk_size=256):
        batch,stocks,steps,channels=sequence.shape
        if steps!=self.lookback or channels!=self.factor_count*2:raise ValueError('sequence shape mismatch')
        flattened=sequence.reshape(batch*stocks,steps,channels)
        encoded=[]
        for start in range(0,len(flattened),chunk_size):
            x=self.embedding(self.norm(flattened[start:start+chunk_size]))+self.position[None]
            x=self.encoder(x)
            attention=self.pool(x).squeeze(-1).softmax(dim=-1)
            encoded.append((attention[...,None]*x).sum(dim=1))
        h=torch.cat(encoded).reshape(batch,stocks,-1)
        if not graph_enabled:weight=torch.zeros_like(weight)
        h=self.sage1(h,neighbor,weight,node_mask)
        h=self.sage2(h,neighbor,weight,node_mask)
        return torch.cat([head(h) for head in self.outputs],dim=-1)*node_mask[...,None]
