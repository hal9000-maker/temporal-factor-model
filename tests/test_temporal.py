"""Causality, independent-stock inference, training and executable portfolio checks."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import np, pd, sequence, node_indices, split_dates, weekly_indices, forward_returns, preprocess, rank_target, summary, evaluation_window, validate_2025_test
from network import TemporalEncoder, ranking_loss
from portfolio import simulate
import torch

torch.set_num_threads(1)


class TemporalTests(unittest.TestCase):
    def test_future_feature_perturbation(self):
        rng=np.random.default_rng(1);a=rng.normal(size=(45,110,4))
        before=sequence(a,25,np.arange(4));a[26:]=1e8
        np.testing.assert_array_equal(before,sequence(a,25,np.arange(4)))

    def test_missing_and_no_input_mutation(self):
        a=np.ones((22,105,4));a[2,1,0]=np.nan;saved=a.copy()
        x=sequence(a,21,np.array([1]))
        self.assertEqual(x[0,2,0],0);self.assertEqual(x[0,2,4],1)
        np.testing.assert_array_equal(a,saved)

    def test_candidate_coverage_is_past_only(self):
        a=np.ones((30,110,4));pool=np.ones((30,110),bool)
        a[:22,0]=np.nan;a[21,1]=np.nan;pool[21,2]=False
        nodes=node_indices(a,pool,21)
        self.assertFalse(np.isin([0,1,2],nodes).any())
        a[22:]=np.nan;np.testing.assert_array_equal(nodes,node_indices(a,pool,21))

    def test_purge_label_end_not_signal_only(self):
        dates=pd.bdate_range('2019-01-01','2026-11-09');weekly=weekly_indices(dates)
        splits=split_dates(dates,weekly,5)
        self.assertTrue((dates[weekly[splits['train']]+6]<=pd.Timestamp('2023-12-31')).all())
        self.assertIn(2023,dates[weekly[splits['train']]].year)
        self.assertTrue((dates[weekly[splits['validation']]].year==2024).all())
        self.assertTrue((dates[weekly[splits['validation']]+6]<=pd.Timestamp('2024-12-31')).all())
        self.assertTrue((dates[weekly[splits['test']]]>=pd.Timestamp('2025-01-01')).all())
        self.assertTrue((dates[weekly[splits['test']]]<=pd.Timestamp('2025-12-31')).all())
        self.assertFalse(np.intersect1d(splits['train'],splits['validation']).size)

    def test_custom_periods_drive_splits(self):
        dates=pd.bdate_range('2019-01-01','2026-11-09');weekly=weekly_indices(dates)
        periods={'train':['2019-01-01','2022-12-31'],
                 'validation':['2023-01-01','2024-12-31'],
                 'test':['2025-01-01','2025-12-31']}
        before=split_dates(dates,weekly,periods=periods)
        after=split_dates(dates,weekly)
        self.assertGreater(len(after['train']),len(before['train']))
        self.assertLess(len(after['validation']),len(before['validation']))
        np.testing.assert_array_equal(before['test'],after['test'])

    def test_overlapping_periods_rejected(self):
        dates=pd.bdate_range('2019-01-01','2026-11-09');weekly=weekly_indices(dates)
        with self.assertRaises(ValueError):
            split_dates(dates,weekly,periods={'train':['2019-01-01','2024-06-01'],
                'validation':['2024-01-01','2024-12-31'],'test':['2025-01-01','2026-11-09']})

    def test_no_partial_last_week(self):
        dates=pd.bdate_range('2026-11-02','2026-11-09')
        np.testing.assert_array_equal(weekly_indices(dates),[4])

    def test_evaluation_window_stops_before_future_year(self):
        dates=pd.bdate_range('2024-12-20','2026-01-12')
        first,last,period=evaluation_window(dates,['2025-01-01','2025-12-31'])
        self.assertEqual(period,'2025')
        self.assertTrue((dates[first:last+1].year==2025).all())
        self.assertEqual(dates[last],pd.Timestamp('2025-12-31'))

    def test_year_end_label_does_not_use_later_prices(self):
        dates=pd.bdate_range('2025-12-01','2026-01-12')
        prices=np.arange(1,len(dates)*2+1,dtype=float).reshape(-1,2)
        _,last,_=evaluation_window(dates,['2025-01-01','2025-12-31'])
        before=forward_returns(prices[:last+1],5)
        prices[last+1:]=1e10
        after=forward_returns(prices[:last+1],5)
        np.testing.assert_array_equal(before,after)
        self.assertTrue(np.isnan(after[-6:]).all())

    def test_test_window_rejects_empty_calendar_slice(self):
        with self.assertRaises(ValueError):
            evaluation_window(pd.bdate_range('2026-01-01','2026-02-01'),['2025-01-01','2025-12-31'])

    def test_old_multi_year_config_cannot_resume_as_current_delivery(self):
        validate_2025_test(['2025-01-01','2025-12-31'])
        with self.assertRaises(ValueError):validate_2025_test(['2025-01-01','2026-11-09'])

    def test_return_uses_next_day_execution(self):
        prices=np.arange(1,41,dtype=float).reshape(20,2)
        labels=forward_returns(prices,5)
        np.testing.assert_allclose(labels[3],prices[9]/prices[4]-1)
        self.assertTrue(np.isnan(labels[-6:]).all())
        prices[:4]=999;np.testing.assert_allclose(labels[3],forward_returns(prices,5)[3])

    def test_no_cross_stock_message_or_batch_normalization(self):
        torch.manual_seed(3);model=TemporalEncoder(factor_count=4,dropout=0).eval()
        x=torch.randn(5,22,8)
        with torch.no_grad():
            reference=model(x)[0];x[1:]*=100
            torch.testing.assert_close(reference,model(x)[0],atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(reference,model(x[:1])[0],atol=1e-6,rtol=1e-6)

    def test_temporal_order_matters(self):
        torch.manual_seed(5);model=TemporalEncoder(factor_count=4,dropout=0).eval()
        x=torch.randn(8,22,8)
        with torch.no_grad():self.assertGreater(float((model(x)-model(x.flip(1))).abs().max()),1e-6)

    def test_real_backward_updates_temporal_weights(self):
        torch.manual_seed(7);model=TemporalEncoder(factor_count=4)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        before=model.encoder.layers[0].self_attn.in_proj_weight.detach().clone()
        x=torch.randn(110,22,8);y=torch.linspace(-1,1,110)
        loss=ranking_loss(model(x),y);self.assertTrue(torch.isfinite(loss))
        loss.backward();optimizer.step()
        self.assertFalse(torch.equal(before,model.encoder.layers[0].self_attn.in_proj_weight))

    def test_preprocess_does_not_fill_or_use_future(self):
        raw=np.tile(np.arange(120,dtype=float)[:,None],(1,3));raw[0,1]=np.nan
        pool=np.ones(120,bool);pool[1]=False
        actual=preprocess(raw,pool)
        self.assertTrue(np.isnan(actual[0,1]));self.assertTrue(np.isnan(actual[1]).all())
        good=pool&np.isfinite(raw[:,0]);low,high=np.quantile(raw[good,0],[.01,.99]);a=np.clip(raw[good,0],low,high)
        np.testing.assert_allclose(actual[good,0],(a-a.mean())/a.std(),atol=1e-6)

    def test_tied_labels_not_stock_code_order(self):
        y=np.r_[np.zeros(60),np.ones(60)];target=rank_target(y)
        self.assertEqual(len(np.unique(target)),2);self.assertEqual(target[0],target[59])

    def test_blocked_sales_and_fees_cannot_finance_new_buys(self):
        prices=np.ones((4,2))*10;can=np.ones((4,2),bool);can[1,0]=False
        result=simulate(prices,can,np.array([0,1]),np.array([[1.,0],[0,1.]]),costs=(5,))
        self.assertGreaterEqual(result[:,:,2].min(),0)
        self.assertLessEqual(result[:,:,3].max(),1+1e-12)
        self.assertEqual(result[1,0,5],1)
        self.assertAlmostEqual(result[1,0,4],1/(1+.0005),places=10)

    def test_initial_cost_in_drawdown_and_actual_daily_fitness(self):
        prices=np.ones((3,2))*10;can=np.ones((3,2),bool)
        result=simulate(prices,can,np.array([0]),np.array([[.5,.5]]),costs=(10,))[:,0]
        frame=pd.DataFrame(result,columns=['ret','turnover','cash','gross','equity','blocked','stale'])
        actual=summary(frame)
        self.assertAlmostEqual(actual['max_drawdown'],1-1/1.001)
        self.assertAlmostEqual(actual['annual_half_turnover'],frame.turnover.mean()*126)
        expected=actual['sharpe']*np.sqrt(abs(actual['annual_return'])/max(frame.turnover.mean(),.125))
        self.assertAlmostEqual(actual['fitness'],expected)

    def test_portfolio_next_mark_return_manual(self):
        prices=np.array([[10.,10.],[11.,9.],[12.,8.]])
        result=simulate(prices,np.ones_like(prices,bool),np.array([0]),np.array([[1.,0]]),costs=(0,))
        self.assertAlmostEqual(result[0,0,0],.1)
        self.assertAlmostEqual(result[1,0,0],12/11-1)


if __name__=='__main__':unittest.main(verbosity=2)
