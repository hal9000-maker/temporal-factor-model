"""Read final factor panels only; build a bounded, disposable sequence cache."""
import argparse
from pathlib import Path
import json

from common import np, pd, sha, write, load_config, verify_sources, preprocess
from common import weekly_indices, node_indices, split_dates, forward_returns, rank_target


def prepare(run):
    run = Path(run)
    cfg = load_config(run)
    verify_sources(run)
    data = run/'data'
    if (data/'complete.json').exists():
        verify_data(run)
        return
    data.mkdir(exist_ok=True)
    library = json.loads(Path(cfg['library']).read_text())
    dates = pd.DatetimeIndex(library['dates'])
    dates = dates[dates <= pd.Timestamp(cfg['historical_test'][1])]
    codes = pd.Index(library['codes'])
    ids = cfg['factor_ids']
    market = Path(cfg['market'])
    quote = pd.read_parquet(market/'stock_quote_data.pqt', columns=['Date','Code','factor','paused','open','high_limit','low_limit'])
    quote['tradable'] = quote.paused.eq(0) & quote.open.ne(quote.high_limit) & quote.open.ne(quote.low_limit)
    tradable = quote.pivot(index='Date', columns='Code', values='tradable').reindex(index=dates, columns=codes).fillna(False).to_numpy(bool)
    eligible = tradable.copy()
    for name, invert in [('st_info.pqt',True), ('universe.pqt',False), ('universe_amount.pqt',False)]:
        a = pd.read_parquet(market/name).reindex(index=dates, columns=codes)
        eligible &= (a.eq(False) if invert else a.eq(True)).to_numpy(bool)
    adjustment = quote.pivot(index='Date', columns='Code', values='factor').reindex(index=dates,columns=codes)
    vwap = pd.read_parquet(market/'intraday_vwap.pqt', columns=['vwap_093000_093500']).iloc[:,0].unstack().reindex(index=dates,columns=codes)
    prices = (vwap*adjustment).to_numpy(float)
    prices[~np.isfinite(prices) | (prices<=0)] = np.nan
    del quote, adjustment, vwap
    # Never materialize 22 overlapping copies per stock-day. ~1.35 GB float32 cache.
    shape = (len(dates),len(codes),len(ids))
    features = np.lib.format.open_memmap(data/'features.npy', mode='w+', dtype=np.float32, shape=shape)
    old = np.load(library['cube'], mmap_mode='r')
    sources, raw_columns = {}, []
    screen = json.loads(Path(cfg['screen_config']).read_text())
    for j, ident in enumerate(ids):
        if ident in library['factor_ids']:
            raw_columns.append(old[library['factor_ids'].index(ident)])
            sources[ident] = {'library_column':library['factor_ids'].index(ident),
                              'source':library['sources'][ident]}
        else:
            source = screen['sources'][ident]
            p = Path(source['path'])
            a = pd.read_parquet(p).reindex(index=dates,columns=codes)
            raw_columns.append(a.to_numpy(np.float64))
            sources[ident] = source
    for day in range(len(dates)):
        # Transform original float64 values first; only the finished input is float32.
        raw_day = np.column_stack([column[day] for column in raw_columns])
        features[day] = preprocess(raw_day, eligible[day])
        if (day+1)%100==0:
            print(f'preprocess {day+1}/{len(dates)}', flush=True)
    features.flush()
    del raw_columns, old
    weekly = weekly_indices(dates)
    future = forward_returns(prices, cfg['horizon'])
    labels = np.full((len(weekly),len(codes)),np.nan,np.float32)
    candidates = np.zeros_like(labels,dtype=bool)
    coverage=[]
    for k, day in enumerate(weekly):
        nodes = node_indices(features,eligible,day,cfg['lookback'],cfg['minimum_coverage'])
        candidates[k,nodes] = True
        labels[k,nodes] = rank_target(future[day,nodes])
        coverage.append(dict(date=str(dates[day].date()),eligible=int(eligible[day].sum()),
                             candidates=len(nodes),labels=int(np.isfinite(labels[k]).sum())))
    periods = {'train':cfg['train'],'validation':cfg['validation'],'test':cfg['historical_test']}
    splits = split_dates(dates,weekly,cfg['horizon'],periods=periods)
    splits = {name: rows[(np.isfinite(labels[rows]).sum(axis=1)>=100)] if name!='test' else
                    rows[(candidates[rows].sum(axis=1)>=100)] for name,rows in splits.items()}
    if min(map(len,splits.values()))==0:
        raise ValueError('empty chronological split')
    arrays=dict(prices=prices,tradable=tradable,weekly=weekly,labels=labels,candidates=candidates)
    for name,a in arrays.items():
        np.save(data/f'{name}.npy',a)
    pd.DataFrame(coverage).to_csv(run/'coverage_weekly.csv',index=False)
    meta=dict(dates=[str(d.date()) for d in dates],codes=codes.tolist(),shape=list(shape),
              splits={k:v.tolist() for k,v in splits.items()},sources=sources,
              config_sha256=sha(run/'config.json'),features_dtype='float32',
              last_signal=str(dates[weekly[splits['test'][-1]]].date()))
    write(data/'manifest.json',meta)
    # Re-read original float64 values independently of the cache assembly.
    audit=[]
    source_cube=np.load(library['cube'],mmap_mode='r')
    for day in sorted(set([min(100,len(dates)-1),min(800,len(dates)//2),max(0,len(dates)-30)])):
        raw=[]
        for ident in ids:
            if ident in library['factor_ids']:
                raw.append(source_cube[library['factor_ids'].index(ident),day])
            else:
                a=pd.read_parquet(screen['sources'][ident]['path']).reindex(index=dates,columns=codes)
                raw.append(a.iloc[day].to_numpy(float))
        reference=preprocess(np.column_stack(raw),eligible[day])
        if not np.array_equal(features[day],reference,equal_nan=True):
            raise AssertionError('prepared transform differs from re-read original float64 reference')
        audit.append({'date':str(dates[day].date()),'columns':len(ids),'passed':True})
    write(run/'real_preparation_audit.json',dict(passed=True,checks=audit))
    files={str(p.name):sha(p) for p in sorted(data.glob('*.npy'))}
    files['manifest.json']=sha(data/'manifest.json')
    split_audit = {}
    for name,rows in splits.items():
        days = weekly[rows]
        limit = pd.Timestamp(periods[name][1])
        valid_exits = days+cfg['horizon']+1
        if name != 'test':
            assert (dates[valid_exits] <= limit).all()
        split_audit[name] = dict(weeks=len(rows),first_signal=str(dates[days[0]].date()),
            last_signal=str(dates[days[-1]].date()),
            last_observable_label_exit=str(dates[valid_exits[valid_exits<len(dates)][-1]].date()),
            eligible_stock_weeks=int(candidates[rows].sum()),labelled_stock_weeks=int(np.isfinite(labels[rows]).sum()))
    if cfg.get('comparison_run'):
        old = Path(cfg['comparison_run'])
        old_complete = json.loads((old/'data/complete.json').read_text())
        for name in ('features.npy','prices.npy','tradable.npy','weekly.npy','labels.npy','candidates.npy'):
            if files[name] != old_complete['sha256'][name]:
                raise ValueError(f'input differs from preceding experiment: {name}')
        old_meta = json.loads((old/'data/manifest.json').read_text())
        if old_meta['splits']['test'] != meta['splits']['test']:
            raise ValueError('test sample changed')
        split_audit['unchanged_input_arrays_verified'] = True
    write(run/'split_audit.json',split_audit)
    verify_sources(run)
    write(data/'complete.json',dict(state='complete',sha256=files))


def verify_data(run):
    run=Path(run)
    complete=json.loads((run/'data/complete.json').read_text())
    if json.loads((run/'data/manifest.json').read_text())['config_sha256']!=sha(run/'config.json'):
        raise ValueError('data/config mismatch')
    for name,expected in complete['sha256'].items():
        if sha(run/'data'/name)!=expected:
            raise ValueError(f'prepared data changed: {name}')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    prepare(parser.parse_args().run)
