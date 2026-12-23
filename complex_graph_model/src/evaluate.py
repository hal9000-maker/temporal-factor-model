"""2025-only evaluation of old multitask architecture on the current candidate pool."""
import argparse
import json
from pathlib import Path

from common import np,pd,sha,write,load_config,verify_sources,rankic,forward_returns,summary
from base_prepare import verify_data
from prepare import verify_graphs
from data import GraphData
from train import architecture,forward
from model import ChunkedGraphModel
from portfolio import simulate
from scipy.stats import rankdata
import torch


def clipped_z(values):
    lo,hi=np.quantile(values,[.05,.95]);a=np.clip(values,lo,hi);sd=a.std()
    return (a-a.mean())/sd if sd>1e-8 else np.zeros_like(a)


def ordinal_scores(values):
    out=np.full_like(values,np.nan,dtype=float)
    for k,row in enumerate(values):
        good=np.isfinite(row)
        if good.sum()>=100:out[k,good]=2*rankdata(row[good],method='average')/good.sum()-1
    return out


def targets(scores,group):
    out=np.zeros_like(scores,dtype=float)
    for k,row in enumerate(scores):
        good=np.isfinite(row)
        if good.sum()<100:continue
        bins=np.minimum(np.ceil(rankdata(row[good],method='average')/good.sum()*10).astype(int),10)
        ids=np.flatnonzero(good)[bins==group]
        if len(ids):out[k,ids]=1/len(ids)
    return out


def main(run):
    run=Path(run);cfg=load_config(run);verify_sources(run);verify_data(run);verify_graphs(run)
    out=run/'evaluation';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1)
    data=GraphData(run);dates=pd.DatetimeIndex(data.meta['dates']);codes=pd.Index(data.meta['codes'])
    test=data.graph_meta['splits']['test'];signal_days=data.weekly[test]
    assert (dates[signal_days].year==2025).all()
    shape=(len(test),len(codes));scores={};head_metrics=[];training=[]
    for variant in cfg['variants']:
        variants=[];alphas=[]
        for seed in cfg['seeds']:
            folder=run/'training'/f'{variant}_{seed}'
            done=json.loads((folder/'complete.json').read_text());training.append(done)
            if sha(folder/'best.pt')!=done['checkpoint_sha256']:raise ValueError('weight changed')
            checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
            if checkpoint['config_sha256']!=sha(run/'config.json'):raise ValueError('weight config changed')
            model=ChunkedGraphModel(**architecture(cfg));model.load_state_dict(checkpoint['state_dict']);model.eval()
            values=np.full(shape,np.nan);alpha=np.full(shape,np.nan)
            with torch.inference_mode():
                for row,k in enumerate(test):
                    b=data.get(k);p=forward(model,b,variant=='graph',cfg)[0].numpy()
                    score=.5*clipped_z(p[:,0])+.3*clipped_z(p[:,1])-.2*clipped_z(p[:,2])
                    if not np.isfinite(score).all():raise ValueError('nonfinite prediction')
                    values[row,b['nodes']]=score;alpha[row,b['nodes']]=p[:,0]
                    for task,name in enumerate(('alpha22','sharpe22','mdd66')):
                        value=rankic(p[:,task],b['target'][0,:,task].numpy())
                        if value is not None:head_metrics.append(dict(variant=variant,seed=seed,date=str(dates[signal_days[row]].date()),task=name,RankIC=value,n=int(np.isfinite(b['raw'][:,task]).sum())))
                    value=rankic(score,b['raw'][:,0])
                    if value is not None:head_metrics.append(dict(variant=variant,seed=seed,date=str(dates[signal_days[row]].date()),task='fused_alpha22',RankIC=value,n=int(np.isfinite(b['raw'][:,0]).sum())))
            name=f'{variant}_{seed}';scores[name]=values;variants.append(ordinal_scores(values));alphas.append(ordinal_scores(alpha))
            pd.DataFrame(values,index=dates[signal_days],columns=codes).to_parquet(out/f'predictions_{name}.pqt')
        scores[variant]=np.mean(variants,axis=0)
        scores[f'{variant}_alpha_only']=np.mean(alphas,axis=0)
        pd.DataFrame(scores[variant],index=dates[signal_days],columns=codes).to_parquet(out/f'predictions_{variant}_ensemble.pqt')
    candidates=np.load(run/'data/candidates.npy')[test]
    if cfg.get('pure_reference_predictions'):
        ref=pd.read_parquet(cfg['pure_reference_predictions']).reindex(index=dates[signal_days],columns=codes)
        if not np.array_equal(np.isfinite(ref.to_numpy()),candidates):raise ValueError('pure reference pool differs')
        scores['pure_temporal_reference']=ref.to_numpy()
    equal=np.full(shape,np.nan)
    for row,k in enumerate(test):
        b=data.get(k);a=np.asarray(data.features[data.weekly[k],b['nodes']],float)
        equal[row,b['nodes']]=np.nansum(a*np.asarray(cfg['equal_weight_directions'])[None],axis=1)/np.isfinite(a).sum(axis=1)
    scores['equal_weight_factors']=equal
    pd.DataFrame(training).to_csv(out/'training_summary.csv',index=False)
    heads=pd.DataFrame(head_metrics);heads.to_csv(out/'weekly_head_rankic.csv',index=False)
    heads.groupby(['variant','seed','task']).agg(RankIC=('RankIC','mean'),weeks=('RankIC','size'),mean_stocks=('n','mean')).reset_index().to_csv(out/'head_rankic_summary.csv',index=False)
    prices=np.load(run/'data/prices.npy');tradable=np.load(run/'data/tradable.npy')
    effects=[]
    for horizon in (5,10,20,22):
        label=forward_returns(prices,horizon)
        for row,day in enumerate(signal_days):
            if day+horizon+1>=len(dates):continue
            for name,values in scores.items():
                p,y=values[row],label[day];good=np.isfinite(p)&np.isfinite(y);r=rankic(p,y)
                if r is None:continue
                effects.append(dict(model=name,horizon=horizon,date=str(dates[day].date()),exit_date=str(dates[day+horizon+1].date()),n=int(good.sum()),IC=float(np.corrcoef(p[good],y[good])[0,1]),RankIC=r))
    effect=pd.DataFrame(effects);effect.to_csv(out/'weekly_ic.csv',index=False)
    ic=[]
    for (name,h),a in effect.groupby(['model','horizon']):
        sd=a.RankIC.std();ic.append(dict(model=name,horizon=int(h),period='2025',weeks=len(a),IC=float(a.IC.mean()),RankIC=float(a.RankIC.mean()),RankICIR=float(a.RankIC.mean()/sd) if sd>0 else None))
    pd.DataFrame(ic).to_csv(out/'ic_summary.csv',index=False)
    first=np.flatnonzero(dates.year==2025)[0];execution=signal_days+1;usable=execution<len(dates)-1
    instructions=execution[usable]-first;jobs={}
    for name,values in scores.items():
        for q in (range(1,11) if name in cfg['variants'] else (10,)):
            jobs[f'{name}_q{q}']=targets(values[usable],q)
    pool=candidates[usable].astype(float);jobs['same_pool_equal']=pool/pool.sum(axis=1,keepdims=True)
    write(out/'signal_to_execution.json',[dict(signal=str(dates[day].date()),execution=str(dates[day+1].date()),used=bool(ok),candidates=int(candidates[k].sum())) for k,(day,ok) in enumerate(zip(signal_days,usable))])
    rows=[]
    for name,target in jobs.items():
        values=simulate(prices[first:],tradable[first:],instructions,target,cfg['cost_bps'])
        for ci,cost in enumerate(cfg['cost_bps']):
            frame=pd.DataFrame(values[:,ci],index=dates[first+1:],columns=['ret','turnover','cash','gross','equity','blocked_orders','stale_gross'])
            frame.to_parquet(out/f'{name}_{cost}bps_returns.pqt')
            rows.append(dict(portfolio=name,cost_bps=cost,period='2025',max_stale_gross=float(frame.stale_gross.max()),**summary(frame)))
        print(f'portfolio complete {name}',flush=True)
    portfolios=pd.DataFrame(rows);portfolios.to_csv(out/'portfolio_summary.csv',index=False)
    main_rows=portfolios[(portfolios.cost_bps==5)&portfolios.portfolio.isin(['graph_q10','self_only_q10','graph_alpha_only_q10','pure_temporal_reference_q10','equal_weight_factors_q10','same_pool_equal'])]
    table=['|组合|2025年化收益|夏普|最大回撤|年化半边换手|Fitness|','|---|---:|---:|---:|---:|---:|']
    for r in main_rows.itertuples():table.append(f'|{r.portfolio}|{r.annual_return:.2%}|{r.sharpe:.2f}|{r.max_drawdown:.2%}|{r.annual_half_turnover:.2f}|{r.fitness:.2f}|')
    (out/'README.md').write_text('# 32因子、当前合格A股：旧多任务图模型重训\n\n'
        '训练2019—2023，验证2024，测试仅2025。当前32因子、每日1/99缩尾ZScore、22日输入和80%覆盖门槛沿用纯时序版。所有预测股票只按信号日历史资格确定，不按未来标签是否完整筛选。\n\n'
        '保留旧两层Transformer、两层门控残差GraphSAGE、22日收益/22日Sharpe/66日回撤三头。图使用截至信号日过去50日close/pre_close收益相关，阈值0.6、最多15邻居。graph与self_only仅差邻居消息；self_only仍保留旧投影和门控。训练与验证按最长标签67日剔除阶段尾部，按三头平均验证RankIC选轮；3种子均等集成，不选测试赢家。\n\n'
        '22日收益减当日候选池等权收益后取秩，扣除共同标量不改变训练排序。与旧CSI300输入版不称逐项复现。与当前5日单头纯时序版比较时，标签、损失和选轮目标仍不同；整模型差异不能单独归因于图。\n\n'+
        '\n'.join(table)+'\n\n全部为周频、前10%纯多头、5bps，2025年内从现金开始实际持仓；0/5/10bps及Q1—Q10见portfolio_summary.csv。纯时序参考读原冻结预测，不重训、不改写。Fitness分母为各组合自身实际日均双边换手，0.125为日均下限，年化半边换手另列。\n\n'
        '因子发现用过更广历史，2025结果已查看，不称研究全过程独立未见样本外。未做行业/Barra中性化，来源/PIT仍待独立认证。固定费用不等于完整冲击/撮合模型。\n')
    verify_sources(run)
    write(out/'complete.json',dict(state='complete',period='2025',config_sha256=sha(run/'config.json'),files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(parser.parse_args().run)
