"""Actual-share long-only VWAP simulation, cash funded including fees."""
import numpy as np


def simulate(prices,tradable,instruction_days,targets,costs=(0,5,10)):
    if len(np.unique(instruction_days))!=len(instruction_days):raise ValueError('duplicate instructions')
    if not np.isfinite(targets).all() or (targets<0).any() or (targets.sum(axis=1)>1+1e-8).any():
        raise ValueError('invalid long-only targets')
    if (np.asarray(costs)<0).any() or (np.asarray(costs)>=10000).any():raise ValueError('invalid cost')
    # Carry the last observed adjusted price for unpriced holdings; never finance buys with blocked sales.
    marks=np.where(np.isfinite(prices),prices,np.nan).copy()
    for day in range(len(marks)):
        missing=~np.isfinite(marks[day])
        marks[day,missing]=marks[day-1,missing] if day else 0
    count=len(costs);fee=np.asarray(costs)/10000
    shares=np.zeros((count,prices.shape[1]));cash=np.ones(count)
    lookup={int(day):k for k,day in enumerate(instruction_days)}
    out=np.zeros((len(prices)-1,count,7))
    for day in range(len(prices)-1):
        mark=marks[day];equity=cash+shares@mark
        if (equity<=0).any():raise ValueError('nonpositive equity')
        turnover=np.zeros(count);blocked=np.zeros(count)
        if day in lookup:
            desired=equity[:,None]*targets[lookup[day]][None]
            current=shares*mark
            can=tradable[day] & np.isfinite(prices[day]) & (prices[day]>0)
            blocked=((abs(desired-current)>1e-12)&~can).sum(axis=1)
            sales=np.where(can,np.maximum(current-desired,0),0)
            shares-=np.divide(sales,mark,out=np.zeros_like(shares),where=mark>0)
            cash+=sales.sum(axis=1)*(1-fee)
            demand=np.where(can,np.maximum(desired-shares*mark,0),0)
            needed=demand.sum(axis=1)*(1+fee)
            scale=np.minimum(1,np.divide(cash,needed,out=np.zeros(count),where=needed>0))
            buys=demand*scale[:,None]
            shares+=np.divide(buys,mark,out=np.zeros_like(shares),where=mark>0)
            cash-=buys.sum(axis=1)*(1+fee)
            turnover=(sales.sum(axis=1)+buys.sum(axis=1))/equity
        if cash.min()<-1e-10 or shares.min()<-1e-10:raise AssertionError('borrowed or shorted')
        cash=np.maximum(cash,0);shares=np.maximum(shares,0)
        next_equity=cash+shares@marks[day+1]
        gross=(shares@mark)/(cash+shares@mark)
        stale=(shares*np.where(np.isfinite(prices[day+1]),0,marks[day+1])).sum(axis=1)/next_equity
        out[day]=np.column_stack([next_equity/equity-1,turnover,cash,gross,next_equity,blocked,stale])
    return out
