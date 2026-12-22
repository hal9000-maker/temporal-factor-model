from pathlib import Path
import json
import sys
import tempfile
import unittest

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
from common import np,pd,write,split_dates,forward_returns,preprocess
from network import CrossSectionalTransformer,ranking_loss
from data import DailyPanels
from portfolio import simulate
import torch

torch.set_num_threads(1)


class CrossSectionalTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(9000);return CrossSectionalTransformer(factor_count=4,dropout=0).eval()

    def test_stock_permutation_equivariance(self):
        model=self.model();x=torch.randn(110,8);order=torch.randperm(110)
        with torch.no_grad():torch.testing.assert_close(model(x)[order],model(x[order]),atol=2e-6,rtol=2e-6)

    def test_other_stocks_change_current_stock_prediction(self):
        model=self.model();x=torch.randn(110,8)
        with torch.no_grad():
            before=model(x)[0];x[1:]=torch.randn_like(x[1:]);after=model(x)[0]
        self.assertGreater(abs(float(after-before)),1e-6)

    def test_stock_chunks_are_not_equivalent_to_full_panel(self):
        model=self.model();x=torch.randn(110,8)
        with torch.no_grad():a=model(x);b=torch.cat([model(x[:55]),model(x[55:])])
        self.assertGreater(float((a-b).abs().max()),1e-6)

    def test_reject_time_sequence_input(self):
        with self.assertRaises(ValueError):self.model()(torch.randn(110,22,8))

    def test_no_position_or_time_pool_parameters(self):
        names=[name for name,_ in self.model().named_parameters()]
        self.assertFalse(any('position' in name or 'pool' in name for name in names))

    def test_loss_masks_missing_targets_without_masking_context(self):
        model=self.model();x=torch.randn(110,8);y=torch.linspace(-1,1,110);y[:5]=float('nan')
        p=model(x);self.assertEqual(len(p),110)
        loss=ranking_loss(p,y);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(model.encoder.layers[0].self_attn.in_proj_weight.grad)

    def test_identical_stocks_have_identical_scores(self):
        model=self.model();x=torch.randn(110,8);x[1]=x[0]
        with torch.no_grad():torch.testing.assert_close(model(x)[0],model(x)[1])

    def test_daily_split_and_boundary_purge(self):
        dates=pd.bdate_range('2019-01-01','2026-01-12');indices=np.arange(len(dates))
        result=split_dates(dates,indices)
        self.assertGreater(len(result['train']),1000)
        self.assertTrue((dates[result['train']+6]<='2023-12-31').all())
        self.assertTrue((dates[result['validation']+6]<='2024-12-31').all())
        self.assertTrue((dates[result['test']].year==2025).all())

    def test_data_context_does_not_depend_on_target_observability(self):
        parent=PROJECT/'tests/generated';parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root=Path(tmp);(root/'data').mkdir()
            np.save(root/'data/features.npy',np.ones((2,110,4),np.float32));np.save(root/'data/candidates.npy',np.ones((2,110),bool))
            y=np.zeros((2,110),np.float32);y[0,0]=np.nan;np.save(root/'data/labels.npy',y);write(root/'data/manifest.json',{})
            b=DailyPanels(root).get(0)
            self.assertEqual(len(b['nodes']),110);self.assertTrue(torch.isnan(b['target'][0]));self.assertEqual(b['panel'].shape,(110,8))

    def test_masked_target_stock_still_influences_other_stock(self):
        model=self.model();x=torch.randn(110,8,requires_grad=True);y=torch.linspace(-1,1,110);y[0]=float('nan')
        loss=ranking_loss(model(x),y);loss.backward();self.assertGreater(float(x.grad[0].abs().sum()),0.)

    def test_portfolio_cannot_borrow_after_blocked_sale(self):
        price=np.ones((4,2))*10;can=np.ones((4,2),bool);can[1,0]=False
        a=simulate(price,can,np.array([0,1]),np.array([[1.,0.],[0.,1.]]),costs=(5,))
        self.assertGreaterEqual(a[:,:,2].min(),0);self.assertLessEqual(a[:,:,3].max(),1+1e-12)


if __name__=='__main__':unittest.main(verbosity=2)
