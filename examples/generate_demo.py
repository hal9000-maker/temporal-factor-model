"""Generate explicitly synthetic daily inputs, never sampled from private market data."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(output,factor_ids):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dates=pd.bdate_range('2023-09-01','2025-12-31')
    codes=pd.Index([f'SYNTH_{i:03d}' for i in range(110)])
    rng=np.random.default_rng(9000)
    factor=rng.normal(size=(len(dates),len(codes),len(factor_ids)))
    noise=rng.normal(0,.01,size=(len(dates),len(codes)))
    price=10*np.exp(noise.cumsum(axis=0))
    index=pd.MultiIndex.from_product([dates,codes],names=['Date','Code'])
    factors=pd.DataFrame(factor.reshape(-1,len(factor_ids)),index=index,columns=factor_ids).reset_index()
    market=pd.DataFrame({'execution_price':price.ravel(),'eligible':True,'tradable':True},index=index).reset_index()
    f,m=output/'factors.parquet',output/'market.parquet'
    factors.to_parquet(f,index=False);market.to_parquet(m,index=False)
    return f.resolve(),m.resolve()
