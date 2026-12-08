import sys,numpy as np,pandas as pd,yfinance as yf,warnings;warnings.filterwarnings('ignore')
from search import *
f=lambda e:'{:.1%}/{:.0%} 夏普{:.2f}'.format(*[stat(e)[i] for i in(0,1,3)])
print('## 引擎核对: 成分股随机买、永不卖(N=100) 应接近等权标普')
rng=np.random.default_rng(0); anyent=mem.to_numpy(); nox=np.zeros_like(anyent)
for a,b in(('2011-01-03','2019-01-01'),('2019-01-01','2026-12-08')): print(f(sim(anyent,nox,0,a,b,N=100,rank=rng.random(rs.shape))[0]))
r=yf.download('RSP',start='2011-01-03',auto_adjust=True,progress=False)['Close'].squeeze(); print('RSP',f(r[:'2018-12-31']),f(r['2019':]))
print('## 卖法: 换持股数/换优先级 (选段 | 验段)')
for N in(5,10,20):
    for xn,xx in EX.items():
        for rn,rk in(('6月强',rs),('随机',None)):
            out=[]
            for a,b in(('2011-01-03','2019-01-01'),('2019-01-01','2026-12-08')):
                es=[sim(ENT['回踩20EMA'].to_numpy(),xx.to_numpy(),0,a,b,N=N,rank=rk if rk is not None else np.random.default_rng(s).random(rs.shape)) for s in range(1 if rk is not None else 4)]
                out.append('/'.join(f'{np.mean([stat(e[0])[i] for e in es]):.1%}' for i in(0,1))+f' 胜{np.mean([e[2] for e in es]):.0%} {np.mean([e[1] for e in es]):.0f}笔')
            print(N,xn,rn,' | '.join(out))
print('## QQQ 均线择时 1999起')
q=yf.download('QQQ',start='1999-03-10',auto_adjust=True,progress=False)['Close'].squeeze(); irx=yf.download('^IRX',start='1999-03-10',progress=False)['Close'].squeeze().reindex(q.index).ffill()/100/252
for a,b in(('2000-01-03','2010-12-31'),('2011-01-03','2018-12-31'),('2019-01-02','2026-12-08'),('2000-01-03','2026-12-08')):
    print(a[:4],b[:4],'持有',f(q[a:b]),end=' ')
    for n in(100,150,200,250):
        for c in(0,.02):
            s=q.rolling(n).mean(); st_=pd.Series(np.where(q>s*(1+c),1.,np.where(q<s*(1-c),0.,np.nan)),index=q.index).ffill().fillna(0).shift(1); rr=st_*q.pct_change()+(1-st_)*irx.shift(1).fillna(0)-st_.diff().abs().fillna(0)*.0005; e=(1+rr[a:b].fillna(0)).cumprod()
            print(f"| {n}{'±2%' if c else ''} {stat(e)[0]:.1%}/{stat(e)[1]:.0%} 换{int(st_[a:b].diff().abs().sum())}",end=' ')
    print()
print('QQQ现价',q.iloc[-1],'200均',q.rolling(200).mean().iloc[-1],q.index[-1].date())
