"""Virtual stocks and prices; demonstrates the original native-panel data interface."""
from pathlib import Path
from common import np,pd,write


def generate(folder,factor_ids):
    folder=Path(folder);folder.mkdir(parents=True);market=folder/'market';market.mkdir()
    dates=pd.bdate_range('2023-06-01','2025-12-31');codes=[f'SYNTH_{i:03d}' for i in range(110)];rng=np.random.default_rng(9000)
    raw=rng.normal(size=(len(factor_ids),len(dates),len(codes)));half=len(factor_ids)//2
    cube=folder/'library.npy';np.save(cube,raw[:half]);extra={}
    for j,ident in enumerate(factor_ids[half:],half):
        path=folder/f'{ident}.pqt';pd.DataFrame(raw[j],index=dates,columns=codes).to_parquet(path);extra[ident]={'path':str(path)}
    library=folder/'library.json';write(library,dict(cube=str(cube),dates=[str(d.date()) for d in dates],codes=codes,
        factor_ids=factor_ids[:half],sources={ident:{'synthetic':True} for ident in factor_ids[:half]}))
    screen=folder/'extra_factor_sources.json';write(screen,dict(sources=extra))
    shock=.008*rng.normal(size=(len(dates),1))+.003*rng.normal(size=(len(dates),len(codes)))
    price=10*np.exp(shock.cumsum(axis=0));previous=np.vstack([np.ones((1,len(codes)))*10,price[:-1]])
    index=pd.MultiIndex.from_product([dates,codes],names=['Date','Code'])
    quotes=pd.DataFrame(dict(factor=1.,paused=0,open=10.,high_limit=11.,low_limit=9.,close=price.ravel(),pre_close=previous.ravel()),index=index).reset_index()
    quote=market/'stock_quote_data.pqt';quotes.to_parquet(quote,index=False)
    pd.DataFrame({'vwap_093000_093500':price.ravel()},index=index).to_parquet(market/'intraday_vwap.pqt')
    for name,value in [('st_info.pqt',False),('universe.pqt',True),('universe_amount.pqt',True)]:pd.DataFrame(value,index=dates,columns=codes).to_parquet(market/name)
    return dict(library=str(library),screen_config=str(screen),market=str(market),daily_quote=str(quote))
