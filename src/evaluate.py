"""Daily cross-sectional scores and 2025-only, weekly actual-holdings evaluation."""
import argparse
import json
from pathlib import Path
from common import np,pd,sha,write,load_config,verify_sources,rankic,forward_returns,weekly_indices,summary
from prepare import verify_data
from data import DailyPanels
from network import CrossSectionalTransformer
from train import architecture
from portfolio import simulate
from scipy.stats import rankdata
import torch


def ranks(scores):
    result=np.full_like(scores,np.nan)
    for day,row in enumerate(scores):
        good=np.isfinite(row)
        if good.sum()>=100:result[day,good]=2*(rankdata(row[good],method='average')-1)/(good.sum()-1)-1
    return result


def targets(scores,group):
    weights=np.zeros_like(scores,float)
    for k,row in enumerate(scores):
        good=np.isfinite(row)
        if good.sum()<100:continue
        q=np.minimum(np.ceil(rankdata(row[good],method='average')/good.sum()*10).astype(int),10)
        selected=np.flatnonzero(good)[q==group]
        if len(selected):weights[k,selected]=1/len(selected)
    return weights


def main(run):
    run=Path(run);cfg=load_config(run);verify_sources(run);verify_data(run)
    out=run/'evaluation';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1)
    data=DailyPanels(run);dates=pd.DatetimeIndex(data.meta['dates']);codes=pd.Index(data.meta['codes']);test=np.asarray(data.meta['splits']['test'])
    assert (dates[test].year==2025).all()
    shape=(len(test),len(codes));scores={};records=[]
    for seed in cfg['seeds']:
        folder=run/'training'/str(seed);done=json.loads((folder/'complete.json').read_text());records.append(done)
        if sha(folder/'best.pt')!=done['checkpoint_sha256']:raise ValueError('weight changed')
        checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        if checkpoint['config_sha256']!=sha(run/'config.json'):raise ValueError('weight config mismatch')
        model=CrossSectionalTransformer(**architecture(cfg));model.load_state_dict(checkpoint['state_dict']);model.eval()
        values=np.full(shape,np.nan,np.float32)
        with torch.inference_mode():
            for row,day in enumerate(test):
                batch=data.get(day);values[row,batch['nodes']]=model(batch['panel']).numpy()
                if (row+1)%20==0:print(f'predict seed={seed} dates={row+1}/{len(test)}',flush=True)
        scores[f'seed_{seed}']=values
        pd.DataFrame(values,index=dates[test],columns=codes).to_parquet(out/f'predictions_{seed}.pqt')
    scores['ensemble']=np.mean([ranks(x) for x in scores.values()],axis=0)
    equal=np.full(shape,np.nan)
    for row,day in enumerate(test):
        nodes=np.flatnonzero(data.candidates[day]);a=np.asarray(data.features[day,nodes],float)
        equal[row,nodes]=np.nansum(a*np.asarray(cfg['equal_weight_directions'])[None],axis=1)/np.isfinite(a).sum(axis=1)
    scores['equal_weight_factors']=equal
    pd.DataFrame(scores['ensemble'],index=dates[test],columns=codes).to_parquet(out/'predictions_ensemble.pqt')
    prices=np.load(run/'data/prices.npy');tradable=np.load(run/'data/tradable.npy')
    weekly=weekly_indices(dates);weekly=weekly[(dates[weekly]>='2025-01-01')&(dates[weekly]<='2025-12-31')]
    weekly=np.intersect1d(weekly,test);weekly_rows=np.searchsorted(test,weekly)
    effect=[]
    for h in (5,10,20):
        label=forward_returns(prices,h)
        for row,day in enumerate(test):
            if day+h+1>=len(dates):continue
            for name,values in scores.items():
                p,y=values[row],label[day];good=np.isfinite(p)&np.isfinite(y);r=rankic(p,y)
                if r is not None:effect.append(dict(model=name,horizon=h,date=str(dates[day].date()),exit_date=str(dates[day+h+1].date()),n=int(good.sum()),
                    IC=float(np.corrcoef(p[good],y[good])[0,1]),RankIC=r,is_weekly_signal=bool(day in weekly)))
    effects=pd.DataFrame(effect);effects.to_csv(out/'daily_ic.csv',index=False);ic=[]
    for (name,h),frame in effects.groupby(['model','horizon']):
        for sampling,part in [('daily',frame),('weekly_aligned',frame.loc[frame.is_weekly_signal])]:
            sd=part.RankIC.std()
            ic.append(dict(model=name,horizon=int(h),sampling=sampling,period='2025',dates=len(part),IC=float(part.IC.mean()),RankIC=float(part.RankIC.mean()),RankICIR=float(part.RankIC.mean()/sd) if sd>0 else None))
    pd.DataFrame(ic).to_csv(out/'ic_summary.csv',index=False);pd.DataFrame(records).to_csv(out/'training_summary.csv',index=False)
    first=np.flatnonzero(dates.year==2025)[0];usable=weekly+1<len(dates)-1
    instructions=weekly[usable]+1-first;selected_rows=weekly_rows[usable];jobs={}
    for name,values in scores.items():
        for q in (range(1,11) if name=='ensemble' else (10,)):
            jobs[f'{name}_q{q}']=targets(values[selected_rows],q)
    pool=np.array(data.candidates[weekly[usable]],float);jobs['same_pool_equal']=pool/pool.sum(axis=1,keepdims=True)
    write(out/'signal_to_execution.json',[dict(signal=str(dates[d].date()),execution=str(dates[d+1].date()),context_stocks=int(data.candidates[d].sum())) for d in weekly[usable]])
    rows=[]
    for name,target in jobs.items():
        result=simulate(prices[first:],tradable[first:],instructions,target,cfg['cost_bps'])
        for ci,cost in enumerate(cfg['cost_bps']):
            frame=pd.DataFrame(result[:,ci],index=dates[first+1:],columns=['ret','turnover','cash','gross','equity','blocked_orders','stale_gross'])
            frame.to_parquet(out/f'{name}_{cost}bps_returns.pqt')
            rows.append(dict(portfolio=name,cost_bps=cost,period='2025',max_stale_gross=float(frame.stale_gross.max()),**summary(frame)))
    portfolios=pd.DataFrame(rows);portfolios.to_csv(out/'portfolio_summary.csv',index=False)
    table=['|组合|年化收益|夏普|最大回撤|年化半边换手|Fitness|','|---|---:|---:|---:|---:|---:|']
    for r in portfolios[(portfolios.cost_bps==5)&portfolios.portfolio.isin(['ensemble_q10','equal_weight_factors_q10','same_pool_equal'])].itertuples():
        table.append(f'|{r.portfolio}|{r.annual_return:.2%}|{r.sharpe:.2f}|{r.max_drawdown:.2%}|{r.annual_half_turnover:.2f}|{r.fitness:.2f}|')
    (out/'README.md').write_text('# 纯截面Transformer：2025历史检验\n\n'
        '每日同一股票池面板联合前向、联合损失、每日期统一参数更新；股票作为token，Attention跨股票，不使用历史窗口、时间位置编码或独立股票模型。训练2019—2023、验证2024、测试仅2025。\n\n'+
        '\n'.join(table)+'\n\n主表为周频调仓、前10%纯多头、扣5bps。日频IC与周频对齐IC分别披露，不与旧时序版周频指标混用。资格池沿冻结universe/交易状态，缺失带标记，仅完全无有效因子的股票从上下文排除；未来标签缺失只遮罩损失，不删除输入股票。覆盖详见coverage_daily.csv。\n\n'
        '本版本改变了结构、训练采样频率和覆盖门槛；旧时序版40.71%等历史成绩不能当成本模型业绩。因子发现曾用更广历史，测试结果已经查看，不称全过程独立未见样本外。固定费用未充分模拟冲击，来源/PIT仍待独立认证。Fitness分母为实际日均双边换手，0.125为日均下限。\n')
    verify_sources(run)
    write(out/'complete.json',dict(state='complete',test_period=cfg['historical_test'],sampling='daily panels; weekly portfolios',config_sha256=sha(run/'config.json'),files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(parser.parse_args().run)
