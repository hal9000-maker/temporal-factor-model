"""Input may contain later rows; all numeric prepared inputs must stop in 2025."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from common import np,pd,sha,write
from prepare import prepare


class PreparationScopeTests(unittest.TestCase):
    def test_later_prices_factors_and_new_stock_cannot_change_2025_inputs(self):
        parent=PROJECT/'runs/test_tmp';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='scope_',dir=parent) as temporary:
            base=Path(temporary)
            dates=pd.bdate_range('2023-09-01','2026-01-12')
            codes=[f'SYNTH_{i:03d}' for i in range(110)]
            index=pd.MultiIndex.from_product([dates,codes],names=['Date','Code'])
            rng=np.random.default_rng(9000);ids=['a','b','c','d']
            factors=pd.DataFrame(rng.normal(size=(len(index),4)),index=index,columns=ids).reset_index()
            price=10*np.exp(rng.normal(0,.01,size=(len(dates),len(codes))).cumsum(axis=0))
            market=pd.DataFrame({'execution_price':price.ravel(),'eligible':True,'tradable':True},index=index).reset_index()
            results=[]
            for case in ('original','perturbed_future'):
                run=base/case;run.mkdir();(run/'source').mkdir()
                for path in (PROJECT/'src').glob('*.py'):shutil.copy2(path,run/'source'/path.name)
                f,m=factors.copy(),market.copy()
                if case=='perturbed_future':
                    f.loc[f.Date.gt('2025-12-31'),ids]=1e20
                    m.loc[m.Date.gt('2025-12-31'),'execution_price']=1e20
                    f=pd.concat([f,pd.DataFrame([dict(Date=pd.Timestamp('2026-01-05'),Code='FUTURE_ONLY',a=1.,b=2.,c=3.,d=4.)])],ignore_index=True)
                    m=pd.concat([m,pd.DataFrame([dict(Date=pd.Timestamp('2026-01-05'),Code='FUTURE_ONLY',execution_price=1.,eligible=True,tradable=True)])],ignore_index=True)
                f.to_parquet(run/'factors.parquet',index=False);m.to_parquet(run/'market.parquet',index=False)
                cfg=dict(factor_file=str(run/'factors.parquet'),market_file=str(run/'market.parquet'),factor_ids=ids,
                    train=['2023-09-01','2023-12-31'],validation=['2024-01-01','2024-12-31'],historical_test=['2025-01-01','2025-12-31'],
                    horizon=5,lookback=22,minimum_coverage=.8,protected_inputs={},
                    source_sha256={p.name:sha(p) for p in (run/'source').glob('*.py')})
                write(run/'config.json',cfg);prepare(run)
                meta=json.loads((run/'data/manifest.json').read_text())
                self.assertLessEqual(pd.Timestamp(meta['dates'][-1]),pd.Timestamp('2025-12-31'))
                self.assertNotIn('FUTURE_ONLY',meta['codes'])
                weekly=np.load(run/'data/weekly.npy');calendar=pd.DatetimeIndex(meta['dates'])
                self.assertTrue((calendar[weekly[meta['splits']['test']]].year==2025).all())
                results.append({p.name:sha(p) for p in (run/'data').glob('*.npy')})
            self.assertEqual(results[0],results[1])


if __name__=='__main__':unittest.main(verbosity=2)
