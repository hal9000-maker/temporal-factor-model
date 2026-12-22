"""Portable adapter for final daily factor values and a supplied trading calendar."""
import argparse
from pathlib import Path
import json

from common import np,pd,sha,write,load_config,verify_sources,preprocess
from common import weekly_indices,node_indices,split_dates,forward_returns,rank_target


def read_table(path):
    frame=pd.read_parquet(path)
    if not {'Date','Code'}.issubset(frame.columns):
        raise ValueError('Parquet must contain Date and Code columns')
    if not frame['Code'].map(lambda x:isinstance(x,str)).all():
        raise ValueError('Code must be strings so leading zeroes are preserved')
    frame['Date']=pd.to_datetime(frame['Date'])
    if frame['Date'].isna().any() or not (frame['Date']==frame['Date'].dt.normalize()).all():
        raise ValueError('Date must be nonmissing daily dates')
    if frame.duplicated(['Date','Code']).any():raise ValueError('duplicate stock/date rows')
    return frame


def prepare(run):
    run=Path(run);cfg=load_config(run);verify_sources(run)
    data=run/'data'
    if (data/'complete.json').exists():verify_data(run);return
    data.mkdir(exist_ok=True)
    factors=read_table(cfg['factor_file']);market=read_table(cfg['market_file'])
    # Drop all later rows before deriving the calendar, stock axes or any numeric input.
    test_end=pd.Timestamp(cfg['historical_test'][1])
    factors=factors.loc[factors.Date.le(test_end)].copy()
    market=market.loc[market.Date.le(test_end)].copy()
    ids=cfg['factor_ids']
    missing=set(ids)-set(factors.columns)
    if missing:raise ValueError(f'missing factor columns: {sorted(missing)}')
    needed={'execution_price','eligible','tradable'}
    if not needed.issubset(market.columns):raise ValueError(f'market columns required: {sorted(needed)}')
    for name in ('eligible','tradable'):
        if market[name].isna().any() or not market[name].isin([True,False]).all():
            raise ValueError(f'{name} must be explicit nonmissing booleans')
    dates=pd.DatetimeIndex(sorted(market.Date.unique()))
    codes=pd.Index(sorted(market.Code.unique()))
    if len(dates)<cfg['lookback']+cfg['horizon']+2:raise ValueError('insufficient history')
    indexed=market.set_index(['Date','Code'])
    def panel(name):return indexed[name].unstack().reindex(index=dates,columns=codes)
    prices=panel('execution_price').to_numpy(float)
    prices[~np.isfinite(prices)|(prices<=0)]=np.nan
    eligible=panel('eligible').eq(True).to_numpy(bool)
    tradable=panel('tradable').eq(True).to_numpy(bool)
    if (tradable&~np.isfinite(prices)).any():raise ValueError('tradable stock has no valid execution price')
    features=np.lib.format.open_memmap(data/'features.npy',mode='w+',dtype=np.float32,
                                      shape=(len(dates),len(codes),len(ids)))
    indexed_factor=factors.set_index(['Date','Code'])
    raw=[]
    for name in ids:
        a=indexed_factor[name].unstack().reindex(index=dates,columns=codes)
        raw.append(a.to_numpy(float))
    for day in range(len(dates)):
        features[day]=preprocess(np.column_stack([column[day] for column in raw]),eligible[day])
    features.flush();del raw
    weekly=weekly_indices(dates);future=forward_returns(prices,cfg['horizon'])
    labels=np.full((len(weekly),len(codes)),np.nan,np.float32)
    candidates=np.zeros_like(labels,dtype=bool);coverage=[]
    for k,day in enumerate(weekly):
        nodes=node_indices(features,eligible,int(day),cfg['lookback'],cfg['minimum_coverage'])
        candidates[k,nodes]=True;labels[k,nodes]=rank_target(future[day,nodes])
        coverage.append(dict(date=str(dates[day].date()),eligible=int(eligible[day].sum()),
                             candidates=len(nodes),labels=int(np.isfinite(labels[k]).sum())))
    periods=dict(train=cfg['train'],validation=cfg['validation'],test=cfg['historical_test'])
    splits=split_dates(dates,weekly,cfg['horizon'],periods=periods)
    splits={name:rows[(candidates[rows].sum(axis=1)>=100) if name=='test'
                     else (np.isfinite(labels[rows]).sum(axis=1)>=100)] for name,rows in splits.items()}
    if min(map(len,splits.values()))==0:raise ValueError('each chronological split needs >=100 usable stocks')
    for name,value in dict(prices=prices,tradable=tradable,weekly=weekly,labels=labels,candidates=candidates).items():
        np.save(data/f'{name}.npy',value)
    pd.DataFrame(coverage).to_csv(run/'coverage_weekly.csv',index=False)
    write(data/'manifest.json',dict(dates=[str(d.date()) for d in dates],codes=codes.tolist(),
        shape=list(features.shape),splits={name:rows.tolist() for name,rows in splits.items()},
        config_sha256=sha(run/'config.json'),dataset_kind=cfg.get('dataset_kind','user_supplied'),
        last_signal=str(dates[weekly[splits['test'][-1]]].date())))
    verify_sources(run)
    signatures={p.name:sha(p) for p in data.glob('*.npy')}
    signatures['manifest.json']=sha(data/'manifest.json')
    write(data/'complete.json',dict(state='complete',sha256=signatures))
    print(json.dumps({name:len(rows) for name,rows in splits.items()}),flush=True)


def verify_data(run):
    run=Path(run);meta=json.loads((run/'data/manifest.json').read_text())
    if meta['config_sha256']!=sha(run/'config.json'):raise ValueError('prepared config mismatch')
    for name,wanted in json.loads((run/'data/complete.json').read_text())['sha256'].items():
        if sha(run/'data'/name)!=wanted:raise ValueError(f'prepared data changed: {name}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);prepare(parser.parse_args().run)
