"""Causality, exact architecture parity and three-head optimization checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import np,pd
from model import ChunkedGraphModel,rank_mse_loss
from legacy_network import TimeEncoderGraphSAGE
from legacy_mechanics import past_only_graph,future_labels,cross_sectional_ranks
import torch

torch.set_num_threads(1)


class GraphTests(unittest.TestCase):
    def sample(self,n=35):
        torch.manual_seed(9000)
        return torch.randn(1,n,22,8),torch.randint(n,(1,n,15)),torch.ones(1,n,15)/15,torch.ones(1,n,dtype=torch.bool)

    def test_chunked_forward_matches_legacy(self):
        a=TimeEncoderGraphSAGE(factor_count=4,dropout=0).eval();b=ChunkedGraphModel(factor_count=4,dropout=0).eval();b.load_state_dict(a.state_dict())
        values=self.sample()
        with torch.no_grad():torch.testing.assert_close(a(*values),b(*values,chunk_size=7),atol=1e-6,rtol=1e-6)

    def test_chunked_gradient_matches_legacy(self):
        torch.manual_seed(2);a=TimeEncoderGraphSAGE(factor_count=4,dropout=0);b=ChunkedGraphModel(factor_count=4,dropout=0);b.load_state_dict(a.state_dict())
        values=self.sample();target=torch.randn(1,35,3)
        rank_mse_loss(a(*values),target,values[-1]).backward();rank_mse_loss(b(*values,chunk_size=7),target,values[-1]).backward()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,y.grad,atol=3e-6,rtol=2e-5)

    def test_self_only_stock_isolation(self):
        model=ChunkedGraphModel(factor_count=4,dropout=0).eval();x,neighbor,weight,mask=self.sample()
        with torch.no_grad():
            before=model(x,neighbor,weight,mask,graph_enabled=False)[:,0]
            x[:,1:]*=100
            torch.testing.assert_close(before,model(x,neighbor,weight,mask,graph_enabled=False)[:,0],atol=1e-6,rtol=1e-6)

    def test_graph_reads_past_only(self):
        rng=np.random.default_rng(2);returns=rng.normal(size=(80,40));nodes=np.arange(40)
        a=past_only_graph(returns,55,nodes);returns[56:]=1e8;b=past_only_graph(returns,55,nodes)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

    def test_graph_threshold_and_normalization(self):
        rng=np.random.default_rng(3);market=rng.normal(size=(70,1));r=market+.2*rng.normal(size=(70,40))
        n,w,edges=past_only_graph(r,69,np.arange(40))
        self.assertEqual(edges,40*15);np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-6)
        for i in range(40):self.assertNotIn(i,n[i,w[i]>0])

    def test_no_graph_history_preserves_nodes_without_edges(self):
        n,w,e=past_only_graph(np.ones((20,40)),19,np.arange(40));self.assertEqual(e,0);self.assertEqual(w.shape,(40,15));self.assertFalse(w.any())

    def test_label_endpoints_and_drawdown(self):
        r=np.linspace(10,20,100);prices=np.column_stack([r,r[::-1]])
        raw=future_labels(prices,np.ones(100),10,np.arange(2))
        np.testing.assert_allclose(raw[:,0],prices[33]/prices[11]-1,atol=1e-7)
        relative=prices[11:78]/prices[11]
        expected=(1-relative/np.maximum.accumulate(relative,axis=0)).max(axis=0)
        np.testing.assert_allclose(raw[:,2],expected,atol=1e-7)

    def test_incomplete_66_day_tail_missing(self):
        price=np.exp(np.random.default_rng(3).normal(0,.01,(90,40)).cumsum(axis=0))
        raw=future_labels(price,np.ones(90),40,np.arange(40))
        self.assertTrue(np.isfinite(raw[:,:2]).all());self.assertTrue(np.isnan(raw[:,2]).all())

    def test_shared_benchmark_subtraction_preserves_ranks(self):
        raw=np.random.default_rng(6).normal(size=(110,3));a=cross_sectional_ranks(raw);raw[:,0]-=raw[:,0].mean();b=cross_sectional_ranks(raw)
        np.testing.assert_array_equal(a,b)

    def test_three_output_heads_receive_gradients(self):
        model=ChunkedGraphModel(factor_count=4);values=self.sample();y=torch.randn(1,35,3)
        loss=rank_mse_loss(model(*values),y,values[-1]);loss.backward()
        for head in model.outputs:self.assertGreater(float(head[-1].weight.grad.abs().sum()),0)


if __name__=='__main__':unittest.main(verbosity=2)
