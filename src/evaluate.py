"""Untuned historical evaluation, seed stability and actual-holdings costs."""
import argparse
import json
from pathlib import Path

from common import np, pd, sha, write, load_config, verify_sources, sequence, rankic, forward_returns, summary, evaluation_window
from train import architecture, predict
from network import TemporalEncoder
from portfolio import simulate
from prepare import verify_data
from scipy.stats import rankdata
import torch


def decile_targets(scores,group):
    result=np.zeros_like(scores,dtype=float)
    for k,row in enumerate(scores):
        good=np.isfinite(row)
        if good.sum()<100:continue
        # Average ranks preserve ties; no arbitrary stock-code tie breaking.
        ranks=rankdata(row[good],method='average')/good.sum()
        bins=np.minimum(np.ceil(ranks*10).astype(int),10)
        columns=np.flatnonzero(good)[bins==group]
        if len(columns):result[k,columns]=1/len(columns)
    return result


def main(run):
    run=Path(run);cfg=load_config(run);verify_sources(run);verify_data(run)
    report=run/'evaluation';report.mkdir(exist_ok=True)
    if (report/'complete.json').exists():return
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1)
    meta=json.loads((run/'data/manifest.json').read_text())
    dates=pd.DatetimeIndex(meta['dates']);codes=pd.Index(meta['codes'])
    first,last,period=evaluation_window(dates,cfg['historical_test'])
    stop=last+1
    dates=dates[:stop]
    weekly=np.load(run/'data/weekly.npy');test=np.asarray(meta['splits']['test'])
    test=test[(weekly[test]>=first)&(weekly[test]+1<stop)]
    if not len(test):raise ValueError('no executable predictions inside test period')
    features=np.load(run/'data/features.npy',mmap_mode='r')[:stop]
    candidates=np.load(run/'data/candidates.npy')
    prices=np.load(run/'data/prices.npy')[:stop];tradable=np.load(run/'data/tradable.npy')[:stop]
    scores={};train_rows=[]
    for seed in cfg['seeds']:
        out=run/'training'/str(seed)
        completed=json.loads((out/'complete.json').read_text());train_rows.append(completed)
        if sha(out/'best.pt')!=completed['checkpoint_sha256']:raise ValueError('checkpoint changed')
        state=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        if state['config_sha256']!=sha(run/'config.json'):raise ValueError('checkpoint config mismatch')
        model=TemporalEncoder(**architecture(cfg));model.load_state_dict(state['state_dict']);model.eval()
        values=np.full((len(test),len(codes)),np.nan,np.float32)
        with torch.inference_mode():
            for row,k in enumerate(test):
                nodes=np.flatnonzero(candidates[k]);x=torch.from_numpy(sequence(features,int(weekly[k]),nodes,cfg['lookback']))
                values[row,nodes]=predict(model,x,cfg['chunk_size']).numpy()
        if not np.isfinite(values[candidates[test]]).all():raise ValueError('nonfinite model predictions')
        scores[f'seed_{seed}']=values
        pd.DataFrame(values,index=dates[weekly[test]],columns=codes).to_parquet(report/f'predictions_{seed}.pqt')
    # Fixed equal averaging of cross-sectional percentile scores; never choose a test-winning seed.
    normalized=[]
    for values in scores.values():
        one=np.full_like(values,np.nan)
        for row in range(len(test)):
            good=np.isfinite(values[row]);one[row,good]=(rankdata(values[row,good])-1)/(good.sum()-1)*2-1
        normalized.append(one)
    scores['ensemble']=np.mean(np.stack(normalized),axis=0)
    baseline=np.full_like(scores['ensemble'],np.nan)
    directions=np.asarray(cfg['equal_weight_directions'],float)
    for row,k in enumerate(test):
        nodes=np.flatnonzero(candidates[k]);a=np.asarray(features[weekly[k],nodes],float)
        baseline[row,nodes]=np.nansum(a*directions[None],axis=1)/np.isfinite(a).sum(axis=1)
    scores['equal_weight_factors']=baseline
    pd.DataFrame(scores['ensemble'],index=dates[weekly[test]],columns=codes).to_parquet(report/'predictions_ensemble.pqt')
    effects=[]
    for h in (5,10,20):
        future=forward_returns(prices,h)
        for row,k in enumerate(test):
            day=int(weekly[k]);exit_day=day+h+1
            if exit_day>=stop:continue
            for name,values in scores.items():
                p,y=values[row],future[day];good=np.isfinite(p)&np.isfinite(y)
                r=rankic(p,y)
                if r is None:continue
                effects.append(dict(model=name,date=str(dates[day].date()),exit_date=str(dates[exit_day].date()),
                    horizon=h,n=int(good.sum()),IC=float(np.corrcoef(p[good],y[good])[0,1]),RankIC=r))
    effect=pd.DataFrame(effects);effect.to_csv(report/'weekly_ic.csv',index=False)
    ic_summary=[]
    for (name,h),a in effect.groupby(['model','horizon']):
        sd=a.RankIC.std()
        ic_summary.append(dict(model=name,horizon=int(h),period=period,weeks=len(a),mean_stocks=float(a.n.mean()),
             IC=float(a.IC.mean()),RankIC=float(a.RankIC.mean()),RankICIR=float(a.RankIC.mean()/sd) if sd>0 else None))
    pd.DataFrame(ic_summary).to_csv(report/'ic_summary.csv',index=False)
    exec_days=weekly[test]+1
    usable=exec_days<stop-1
    instruction=exec_days[usable]-first
    target_jobs={}
    for name,values in scores.items():
        groups=range(1,11) if name=='ensemble' else (1,10)
        for group in groups:target_jobs[f'{name}_q{group}']=decile_targets(values[usable],group)
    pool=candidates[test][usable].astype(float)
    target_jobs['same_pool_equal']=pool/pool.sum(axis=1,keepdims=True)
    mapping=[dict(signal=str(dates[weekly[k]].date()),execution=str(dates[weekly[k]+1].date()),
                  used_for_performance=bool(use),candidates=int(candidates[k].sum())) for k,use in zip(test,usable)]
    write(report/'signal_to_execution.json',mapping)
    rows=[]
    for name,targets in target_jobs.items():
        result=simulate(prices[first:],tradable[first:],instruction,targets,cfg['cost_bps'])
        for ci,cost in enumerate(cfg['cost_bps']):
            frame=pd.DataFrame(result[:,ci],index=dates[first+1:],
                    columns=['ret','turnover','cash','gross','equity','blocked_orders','stale_gross'])
            frame.to_parquet(report/f'{name}_{cost}bps_returns.pqt')
            rows.append(dict(portfolio=name,cost_bps=cost,period=period,
                     max_stale_gross=float(frame.stale_gross.max()),blocked_orders=int(frame.blocked_orders.sum()),**summary(frame)))
        print(f'portfolio complete {name}',flush=True)
    portfolios=pd.DataFrame(rows);portfolios.to_csv(report/'portfolio_summary.csv',index=False)
    pd.DataFrame(train_rows).to_csv(report/'training_summary.csv',index=False)
    main=portfolios[(portfolios.cost_bps==5)&portfolios.portfolio.isin(
        ['ensemble_q10','equal_weight_factors_q10','same_pool_equal'])]
    table=['|组合|区间|年化收益|夏普|最大回撤|年化半边换手|Fitness|',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in main.itertuples():
        table.append(f'|{r.portfolio}|{r.period}|{r.annual_return:.2%}|{r.sharpe:.2f}|{r.max_drawdown:.2%}|{r.annual_half_turnover:.2f}|{r.fitness:.2f}|')
    text='''# 32因子纯时序模型：历史检验结果

只用每只股票过去22个交易日的32因子及缺失标记，两层Transformer、时间注意力池化和单一未来5日收益排序头。没有股票关系图或跨股票消息传递。截面仅用于每日预处理、训练损失与排序选股。

2019—2023训练，2024验证并选训练轮次；交付版仅在2025-01-01至2025-12-31固定权重预测和评估。32个因子、模型结构和3个种子保持既定选择；测试期结果不用于选择轮次或种子。测试结果已经查看过，名单先前用过历史数据筛选，因此不称全研究流程的独立未见样本外。

主表为周末信号、下一交易日9:30—9:35 VWAP执行、5bps、前10%纯多头。测试期从现金开始，估值和收益均截断至2025年内。未来5/10/20日标签必须在测试期内完整结束才计算IC；年末持仓收益只累计到测试期最后可用价格。年化收益是组合绝对收益，非多空或基准超额。0/5/10bps及Q1—Q10详见CSV。

'''+ '\n'.join(table)+'''

同股票池等权基准使用与预测相同的候选股票、相同信号/执行日和成本。等权因子对照使用同32列、2019—2022固定方向；这是简单合成对照，没有额外拟合另一套模型。模型未做行业/Barra中性化，收益可能含市值等风格暴露。

Fitness=年化Sharpe×sqrt(abs(年化复合收益)/max(日均实际双边成交额/净值,0.125))。年化半边换手另列，不作为Fitness分母。逐年换手按该年真实交易记录计算。未模拟冲击、税费差异、融券或日内队列；费用为固定成交额费率。停牌/涨跌停不能成交则保留旧仓，买入受现金约束。价格缺失按最近已知价估值，stale_gross另报；未对来源/PIT进行独立认证。

输入不同于旧64因子沪深300项目：使用筛选后32列与全A资格池。收益目标和预测期也已简化。因此新旧年化的差别不能单独归因于删除图模块。

- [IC/RankIC](ic_summary.csv)；[逐周IC](weekly_ic.csv)
- [成本、Q1—Q10及种子完整指标](portfolio_summary.csv)
- [训练轮次、验证分数与参数量](training_summary.csv)
- [信号与执行日期](signal_to_execution.json)

未在测试结果中选最佳模型。达到最大轮次只表示预算耗尽，不代表已经收敛。种子差异、等权对照差异和后段结果应结合判断，不因模型更复杂便认定有效。
'''
    (report/'README.md').write_text(text)
    write(report/'complete.json',dict(state='complete',config_sha256=sha(run/'config.json'),
        predictions_start=str(dates[weekly[test[0]]].date()),predictions_end=str(dates[weekly[test[-1]]].date()),
        test_period=cfg['historical_test'],performance_end=str(dates[-1].date()),
        model_names=list(scores),portfolio_count=len(target_jobs),actual_unseen_test=False,
        files={p.name:sha(p) for p in sorted(report.iterdir()) if p.is_file()}))
    verify_sources(run)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);main(parser.parse_args().run)
