import yfinance as yf,pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
E="XLK XLV XLF XLE XLI XLY XLP XLU XLB SMH XBI IGV KRE XRT ITB XME IYT IHI ITA XOP HACK".split()
P=yf.download(E+['SPY','QQQ'],start='2005-06-01',auto_adjust=True,progress=False)
C,O=P['Close'],P['Open']
def sim(L,N,step,filt,start,end=None):
    X=C[E]; mom=X/X.shift(L)-1; sma=X.rolling(200).mean(); d=C['SPY'].dropna().index; d=d[(d>=start)&((d<=end) if end else True)]
    r=X.pct_change(fill_method=None).fillna(0); out=[]
    for off in range(0,step,max(1,step//4)):
        w=pd.Series(0.,index=E); eq=[]; v=1.
        for k,day in enumerate(d):
            v*=1+(w*r.loc[day]).sum(); 
            if (k-off)%step==0:
                m=mom.loc[day].dropna()
                top=m.nlargest(N).index
                if filt: top=[t for t in top if X.loc[day,t]>sma.loc[day,t] and m[t]>0]
                nw=pd.Series(0.,index=E)
                for t in top: nw[t]=1/N
                v*=1-(nw-w).abs().sum()*.0005; w=nw
            eq.append(v)
        out.append(pd.Series(eq,index=d))
    e=sum(out)/len(out); y=len(d)/252
    return e.iloc[-1]**(1/y)-1,(e/e.cummax()-1).min(),e.iloc[-1]-1
def bh(t,s,e=None):
    x=C[t].loc[s:e].dropna(); return f"{t} 年化{(x.iloc[-1]/x.iloc[0])**(252/len(x))-1:.1%} 回撤{(x/x.cummax()-1).min():.0%} 累计{x.iloc[-1]/x.iloc[0]-1:+.0%}"
print(C.index[-1])
for s,e in (('2007-01-01',None),('2007-01-01','2016-12-31'),('2017-01-01',None),('2026-03-10',None),('2026-06-01',None)):
    print('##',s,e,bh('SPY',s,e),'|',bh('QQQ',s,e))
    for L in(21,63,126,252):
        print(f'看过去{L}天',' '.join(f"前{N}{'+趋势' if f else ''} {a:.1%}/{b:.0%}({c:+.0%})" for N,f in((3,0),(3,1),(5,0),(5,1)) for a,b,c in[sim(L,N,21,f,s,e)]))
m=C[E]/C[E].shift(63)-1; rk=m.rank(axis=1,ascending=False)
for day in "2026-04-15 2026-05-01 2026-06-01 2026-07-01 2026-07-15 2026-08-03 2026-09-01 2026-10-01 2026-10-15 2026-11-02 2026-12-01 2026-12-07".split():
    x=rk.loc[:day].iloc[-1]; print(day,'SMH',x.SMH,'XLV',x.XLV,'XBI',x.XBI,'HACK',x.HACK,'前5',list(x.nsmallest(5).index))
