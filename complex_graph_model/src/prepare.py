"""Rebuild only daily model inputs, then causal all-stock graphs and bounded labels."""
import argparse
import json
from pathlib import Path
import shutil

from common import np,pd,sha,write,load_config,verify_sources
import base_prepare
from legacy_mechanics import past_only_graph,future_labels,cross_sectional_ranks


def verify_graphs(run):
    run=Path(run)
    manifest=json.loads((run/'graphs/manifest.json').read_text())
    if manifest['config_sha256']!=sha(run/'config.json'):raise ValueError('graph/config mismatch')
    for name,wanted in json.loads((run/'graphs/complete.json').read_text())['sha256'].items():
        if sha(run/'graphs'/name)!=wanted:raise ValueError(f'graph input changed: {name}')


def prepare(run):
    run=Path(run);cfg=load_config(run);verify_sources(run)
    if shutil.disk_usage(run).free<20_000_000_000:raise OSError('less than 20GB free')
    base_prepare.prepare(run)
    out=run/'graphs';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():verify_graphs(run);return
    meta=json.loads((run/'data/manifest.json').read_text())
    dates=pd.DatetimeIndex(meta['dates']);codes=pd.Index(meta['codes'])
    prices=np.load(run/'data/prices.npy',mmap_mode='r')
    candidates=np.load(run/'data/candidates.npy');weekly=np.load(run/'data/weekly.npy')
    quote=pd.read_parquet(cfg['daily_quote'],columns=['Date','Code','close','pre_close'])
    quote=quote.loc[quote.Date.between(dates[0],dates[-1])&quote.Code.isin(codes)]
    quote['ret']=quote.close.div(quote.pre_close).sub(1)
    returns=quote.pivot(index='Date',columns='Code',values='ret').reindex(index=dates,columns=codes).to_numpy(float)
    returns[~np.isfinite(returns)]=np.nan
    del quote
    counts=candidates.sum(axis=1);offset=np.r_[0,np.cumsum(counts)].astype(np.int64)
    total=int(offset[-1]);shape=(total,cfg['neighbors'])
    arrays={name:np.lib.format.open_memmap(out/f'{name}.npy',mode='w+',dtype=dtype,shape=dimensions)
       for name,dtype,dimensions in [('nodes',np.int32,(total,)),('neighbors',np.int16,shape),
         ('weights',np.float32,shape),('labels_raw',np.float64,(total,3)),('labels_rank',np.float32,(total,3))]}
    diagnostics=[];ones=np.ones(len(dates));joint=np.zeros(len(weekly),np.int32)
    for k,day in enumerate(weekly):
        nodes=np.flatnonzero(candidates[k]);part=slice(int(offset[k]),int(offset[k+1]))
        neighbor,weight,edges=past_only_graph(returns,int(day),nodes,cfg['correlation_min'],cfg['neighbors'])
        raw=future_labels(prices,ones,int(day),nodes).astype(np.float64)
        good=np.isfinite(raw[:,0])
        if good.any():raw[good,0]-=raw[good,0].mean()
        ranked=cross_sectional_ranks(raw)
        arrays['nodes'][part]=nodes;arrays['neighbors'][part]=neighbor;arrays['weights'][part]=weight
        arrays['labels_raw'][part]=raw;arrays['labels_rank'][part]=ranked
        joint[k]=np.isfinite(ranked).all(axis=1).sum()
        diagnostics.append(dict(date=str(dates[day].date()),candidates=len(nodes),edges=edges,
            linked_stocks=int((weight.sum(axis=1)>0).sum()),no_neighbor_stocks=int((weight.sum(axis=1)==0).sum()),
            alpha_labels=int(np.isfinite(raw[:,0]).sum()),sharpe_labels=int(np.isfinite(raw[:,1]).sum()),
            mdd_labels=int(np.isfinite(raw[:,2]).sum()),joint_labels=int(joint[k])))
        if (k+1)%20==0:print(f'graphs {k+1}/{len(weekly)}',flush=True)
    for a in arrays.values():a.flush()
    np.save(out/'offsets.npy',offset)
    splits={}
    for name,period in [('train',cfg['train']),('validation',cfg['validation']),('test',cfg['historical_test'])]:
        selected=(dates[weekly]>=period[0])&(dates[weekly]<=period[1])&(counts>=100)
        if name!='test':
            exits=weekly+cfg['risk_horizon']+1
            selected&=(exits<len(dates))&(dates[np.minimum(exits,len(dates)-1)]<=pd.Timestamp(period[1]))&(joint>=100)
        splits[name]=np.flatnonzero(selected).tolist()
    if not all(splits.values()):raise ValueError('empty graph split')
    write(out/'manifest.json',dict(config_sha256=sha(run/'config.json'),splits=splits,total_node_weeks=total,
        benchmark='same candidate pool mean 22d return; subtracting a common scalar preserves return ranks',
        labels=['22d_excess_return','22d_log_return_sharpe','66d_positive_max_drawdown']))
    pd.DataFrame(diagnostics).to_csv(run/'graph_quality.csv',index=False)
    budget=sum(p.stat().st_size for directory in (run/'data',out) for p in directory.glob('*.npy'))
    if budget>cfg['cache_budget_bytes']:raise OSError('model cache budget exceeded')
    verify_sources(run)
    files={p.name:sha(p) for p in out.glob('*.npy')};files['manifest.json']=sha(out/'manifest.json')
    write(out/'complete.json',dict(state='complete',sha256=files,cache_bytes=budget))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);prepare(parser.parse_args().run)
