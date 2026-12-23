"""Real-array independent label and graph checks before production training."""
import argparse
import json
from pathlib import Path

from common import np,pd,write,load_config,verify_sources
from data import GraphData
from scipy.stats import rankdata


def main(run):
    run=Path(run);cfg=load_config(run);verify_sources(run);data=GraphData(run)
    dates=pd.DatetimeIndex(data.meta['dates']);prices=np.load(run/'data/prices.npy',mmap_mode='r')
    quality=pd.read_csv(run/'graph_quality.csv');checks=[]
    references=[data.graph_meta['splits']['train'][-1],data.graph_meta['splits']['validation'][0],data.graph_meta['splits']['test'][0]]
    graph_dates=pd.DatetimeIndex(sorted(set(d for k in references for d in dates[data.weekly[k]-49:data.weekly[k]+1])))
    quotes=pd.read_parquet(cfg['daily_quote'],columns=['Date','Code','close','pre_close'])
    quotes=quotes.loc[quotes.Date.isin(graph_dates)&quotes.Code.isin(data.meta['codes'])].copy()
    quotes['ret']=quotes.close.div(quotes.pre_close).sub(1)
    daily_returns=quotes.pivot(index='Date',columns='Code',values='ret')
    for name,rows in data.graph_meta['splits'].items():
        signals=data.weekly[rows]
        if name!='test':assert (dates[signals+67]<=pd.Timestamp(cfg[name][1])).all()
        else:assert (dates[signals].year==2025).all()
        checks.append({'phase':name,'weeks':len(rows),'bounds_verified':True})
    for k in references:
        b=data.get(k);day=int(data.weekly[k]);nodes=b['nodes'];raw=b['raw'];rank=b['target'][0].numpy()
        # Independently reconstruct complete paths with pandas, including the entry NAV.
        p22=pd.DataFrame(prices[day+1:day+24,nodes]);p66=pd.DataFrame(prices[day+1:day+68,nodes])
        valid22=p22.notna().all()&(p22>0).all()
        expected_return=(p22.iloc[-1]/p22.iloc[0]-1).where(valid22).to_numpy(np.float32).astype(float)
        expected_return-=np.nanmean(expected_return)
        np.testing.assert_allclose(raw[:,0],expected_return,atol=1e-7,rtol=1e-6,equal_nan=True)
        daily=np.log(p22).diff().iloc[1:];sd=daily.std(ddof=1)
        expected_sharpe=(daily.mean()*np.sqrt(252)/sd).where(valid22&(sd>1e-8)).to_numpy()
        np.testing.assert_allclose(raw[:,1],expected_sharpe,atol=1e-6,rtol=1e-6,equal_nan=True)
        if len(p66)==67:
            valid=p66.notna().all()&(p66>0).all();relative=p66/p66.iloc[0]
            expected=(1-relative/relative.cummax()).max().where(valid).to_numpy()
            np.testing.assert_allclose(raw[:,2],expected,atol=1e-7,rtol=1e-6,equal_nan=True)
        for j in range(3):
            good=np.isfinite(raw[:,j]);reference=(2*rankdata(raw[good,j],method='average')/good.sum()-1).astype(np.float32)
            np.testing.assert_allclose(rank[good,j],reference,atol=1e-7)
        code_list=pd.Index(data.meta['codes'])[nodes]
        window=daily_returns.reindex(index=dates[day-49:day+1],columns=code_list)
        complete=window.notna().all()&np.isfinite(window).all()&((window-window.mean()).pow(2).sum().pow(.5)>1e-10)
        for local in sorted(set([0,len(nodes)//2,len(nodes)-1])):
            weights=b['weight'][0,local].numpy();selected=b['neighbor'][0,local].numpy()[weights>0]
            if not complete.iloc[local]:assert not len(selected);continue
            corr=window.corrwith(window.iloc[:,local]);corr.loc[~complete]=np.nan;corr.iloc[local]=np.nan
            candidates=corr.ge(cfg['correlation_min'])
            assert len(selected)==min(cfg['neighbors'],int(candidates.sum()))
            if len(selected):
                chosen=corr.iloc[selected].to_numpy()
                assert (chosen>=cfg['correlation_min']-1e-9).all()
                threshold=np.sort(corr[candidates].to_numpy())[-len(selected)]
                assert chosen.min()>=threshold-1e-9
                np.testing.assert_allclose(weights[weights>0],chosen/chosen.sum(),atol=1e-6,rtol=1e-6)
        checks.append({'signal':str(dates[day].date()),'stocks':len(nodes),'independent_path_and_rank_checks':True})
    if cfg.get('pure_reference_predictions'):
        pure=pd.read_parquet(cfg['pure_reference_predictions'])
        for k in data.graph_meta['splits']['test']:
            b=data.get(k);date=dates[data.weekly[k]]
            expected=np.flatnonzero(np.isfinite(pure.reindex(columns=data.meta['codes']).loc[date].to_numpy()))
            np.testing.assert_array_equal(b['nodes'],expected)
        checks.append({'pure_reference_all_test_pools_equal':True})
    write(run/'real_reference_audit.json',dict(passed=True,checks=checks,graph_weeks=len(quality),min_candidates=int(quality.candidates.min()),max_candidates=int(quality.candidates.max())))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(parser.parse_args().run)
