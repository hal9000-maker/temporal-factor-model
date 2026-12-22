"""Daily universe panels. Context membership never depends on future labels."""
import argparse
import json
from pathlib import Path
from common import np,pd,sha,write,load_config,verify_sources,preprocess,split_dates,forward_returns,rank_target


def read_table(path):
    a=pd.read_parquet(path)
    if not {'Date','Code'}.issubset(a.columns):raise ValueError('Date and Code columns required')
    if not a.Code.map(lambda x:isinstance(x,str)).all():raise ValueError('Code must be strings')
    a['Date']=pd.to_datetime(a.Date)
    if a.Date.isna().any() or not a.Date.eq(a.Date.dt.normalize()).all():raise ValueError('daily dates required')
    if a.duplicated(['Date','Code']).any():raise ValueError('duplicate stock-date rows')
    return a


def finalize(run,cfg,dates,codes,features,prices,eligible,tradable):
    run=Path(run);data=run/'data';data.mkdir(exist_ok=True)
    assert (dates<=pd.Timestamp(cfg['historical_test'][1])).all()
    future=forward_returns(prices,cfg['horizon'])
    candidates=np.zeros((len(dates),len(codes)),bool);labels=np.full_like(prices,np.nan,dtype=np.float32);coverage=[]
    for day,date in enumerate(dates):
        finite=np.isfinite(features[day]);context=eligible[day]&finite.any(axis=1)
        candidates[day]=context;labels[day,context]=rank_target(future[day,context])
        coverage.append(dict(date=str(date.date()),universe_eligible=int(eligible[day].sum()),context_stocks=int(context.sum()),
            excluded_all_factors_missing=int((eligible[day]&~finite.any(axis=1)).sum()),labelled_stocks=int(np.isfinite(labels[day]).sum()),
            mean_factor_coverage=float(finite[context].mean()) if context.any() else 0.))
    periods=dict(train=cfg['train'],validation=cfg['validation'],test=cfg['historical_test'])
    splits=split_dates(dates,np.arange(len(dates),dtype=np.int32),cfg['horizon'],periods)
    splits={name:rows[(candidates[rows].sum(axis=1)>=100) if name=='test' else (np.isfinite(labels[rows]).sum(axis=1)>=100)] for name,rows in splits.items()}
    if not all(len(rows) for rows in splits.values()):raise ValueError('each period needs usable daily panels')
    for name,a in dict(prices=prices,eligible=eligible,tradable=tradable,candidates=candidates,labels=labels).items():np.save(data/f'{name}.npy',a)
    if hasattr(features,'flush'):features.flush()
    pd.DataFrame(coverage).to_csv(run/'coverage_daily.csv',index=False)
    write(data/'manifest.json',dict(dates=[str(d.date()) for d in dates],codes=list(codes),shape=list(features.shape),
        splits={name:rows.tolist() for name,rows in splits.items()},config_sha256=sha(run/'config.json'),dataset_kind=cfg.get('dataset_kind','user_supplied'),
        sampling='daily full current-date panels',input_axes=['date','stock','factor'],attention_tokens='stocks',
        context_membership='current eligible universe with at least one observed processed factor; independent of labels'))
    verify_sources(run)
    files={p.name:sha(p) for p in data.glob('*.npy')};files['manifest.json']=sha(data/'manifest.json')
    write(data/'complete.json',dict(state='complete',sha256=files))
    print(json.dumps({name:len(rows) for name,rows in splits.items()}),flush=True)


def prepare(run):
    run=Path(run);cfg=load_config(run);verify_sources(run)
    if (run/'data/complete.json').exists():verify_data(run);return
    data=run/'data';data.mkdir(exist_ok=True)
    factors,market=read_table(cfg['factor_file']),read_table(cfg['market_file'])
    end=pd.Timestamp(cfg['historical_test'][1]);factors=factors.loc[factors.Date.le(end)];market=market.loc[market.Date.le(end)]
    ids=cfg['factor_ids']
    if not set(ids).issubset(factors.columns):raise ValueError('missing factor columns')
    for field in ('execution_price','eligible','tradable'):
        if field not in market.columns:raise ValueError(f'market requires {field}')
    for field in ('eligible','tradable'):
        if market[field].isna().any() or not market[field].isin([True,False]).all():raise ValueError('explicit boolean eligibility/tradability required')
    dates=pd.DatetimeIndex(sorted(market.Date.unique()));codes=pd.Index(sorted(market.Code.unique()))
    m=market.set_index(['Date','Code'])
    def matrix(field):return m[field].unstack().reindex(index=dates,columns=codes)
    eligible=matrix('eligible').eq(True).to_numpy(bool);tradable=matrix('tradable').eq(True).to_numpy(bool)
    prices=matrix('execution_price').to_numpy(float);prices[~np.isfinite(prices)|(prices<=0)]=np.nan
    if (tradable&~np.isfinite(prices)).any():raise ValueError('tradable stock missing execution price')
    f=factors.set_index(['Date','Code']);raw=[f[name].unstack().reindex(index=dates,columns=codes).to_numpy(float) for name in ids]
    features=np.lib.format.open_memmap(data/'features.npy',mode='w+',dtype=np.float32,shape=(len(dates),len(codes),len(ids)))
    for day in range(len(dates)):features[day]=preprocess(np.column_stack([a[day] for a in raw]),eligible[day])
    finalize(run,cfg,dates,codes,features,prices,eligible,tradable)


def verify_data(run):
    run=Path(run);meta=json.loads((run/'data/manifest.json').read_text())
    if meta['config_sha256']!=sha(run/'config.json'):raise ValueError('frozen data/config mismatch')
    for name,wanted in json.loads((run/'data/complete.json').read_text())['sha256'].items():
        if sha(run/'data'/name)!=wanted:raise ValueError(f'prepared data changed: {name}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);prepare(parser.parse_args().run)
