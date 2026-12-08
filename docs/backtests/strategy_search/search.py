"""策略搜索: 规则预先写死; 2011-2018 选, 2019-2026 验。信号收盘算, 次日开盘成交, 单边0.1%, 最多10只等权, 不融资"""
import sys,pickle,itertools,numpy as np,pandas as pd
P=pickle.load(open(sys.argv[1]+'/sp.pkl','rb')); px,iv,gics=P['px'],P['iv'],P['gics']
idx=px['SPY'].index; stocks=[t for t in px if t in iv]
def M(k): return pd.DataFrame({t:px[t][k] for t in stocks}).reindex(idx)
O,H,L,C=[M(k) for k in('Open','High','Low','Close')]
last=C.apply(lambda s:s.last_valid_index()); Cf=C.ffill()
ew=lambda n:C.ewm(span=n,adjust=False,ignore_na=True).mean()
e10,e20=ew(10),ew(20); s50,s200=C.rolling(50).mean(),C.rolling(200).mean()
mem=pd.DataFrame(False,index=idx,columns=stocks)
for t in stocks:
    for a,b in iv[t]: mem.loc[(idx>=a)&(idx<b),t]=True
green=(e10>e20)&(C>s50)&(s50>s200)
r126=C/C.shift(126)-1; mom12=C.shift(21)/C.shift(252)-1
hi252=C.rolling(252).max()
grp=pd.Series({t:(gics[t][1] if t in gics else None) for t in stocks})
g3=(C/C.shift(63)-1).where(mem); gv={g:g3[[t for t in stocks if grp[t]==g]] for g in grp.dropna().unique()}
gm=pd.DataFrame({g:x.mean(axis=1) for g,x in gv.items() if x.shape[1]>=3}); gr=gm.rank(axis=1,pct=True)
gtop=pd.DataFrame({t:(gr[grp[t]]>=.75 if grp[t] in gr else False) for t in stocks},index=idx)
Qp=px['QQQ']['Close'].reindex(idx); q200=Qp.rolling(200).mean(); qok=(Qp>q200).to_numpy(); qbad=((Qp<q200)&(Qp.shift(1)<q200.shift(1))).to_numpy()
pg=green.shift(1,fill_value=False)
ENT={'回踩10EMA':green&pg&(C.shift(1)>e10.shift(1))&(L<=e10*1.005)&(C>=e10),
     '回踩20EMA':green&pg&(C.shift(1)>e20.shift(1))&(L<=e20*1.005)&(C>=e20),
     '创52周新高':green&(C>=hi252)&(C.shift(1)<hi252.shift(1)),
     '刚变三绿':green&~pg}
def cons(x,n):
    r=x.copy()
    for k in range(1,n): r=r&x.shift(k,fill_value=False)
    return r
EX={'破20EMA':cons(C<e20,2),'破50日线':cons(C<s50,3),'破200日线':cons(C<s200,3)}
dead=pd.DataFrame({t:idx>=last[t] for t in stocks},index=idx)
o,cl=O.fillna(C).ffill().to_numpy(float),Cf.to_numpy(float); rs=r126.fillna(-9).to_numpy(); mb=mem.to_numpy(); dd_=dead.to_numpy()
FEE=.001
def sim(ent,ex,mk,a,b,N=10,rank=rs):
    i0,i1=idx.searchsorted(pd.Timestamp(a)),idx.searchsorted(pd.Timestamp(b)); cash=1.;pos={};eq=[];nt=0;wins=[]
    for t in range(i0,i1):
        y=t-1
        allout=mk==2 and qbad[y]
        for k in list(pos):
            if ex[y,k] or allout or dd_[y,k]:
                p=o[t,k] if not dd_[y,k] else cl[y,k]
                cash+=pos[k][0]*p*(1-FEE); wins.append(p/pos[k][1]-1); del pos[k]
        if len(pos)<N and (mk==0 or qok[y]):
            c=[k for k in np.flatnonzero(ent[y]) if k not in pos and mb[y,k] and not dd_[t,k] and o[t,k]>0]
            if c:
                c.sort(key=lambda k:-rank[y,k]); e=cash+sum(s*o[t,k] for k,(s,_) in pos.items())
                for k in c[:N-len(pos)]:
                    m=min(cash,e/N)
                    if m<e/N*.5: break
                    pos[k]=(m*(1-FEE)/o[t,k],o[t,k]); cash-=m; nt+=1
        eq.append(cash+sum(s*cl[t,k] for k,(s,_) in pos.items()))
    return pd.Series(eq,index=idx[i0:i1]),nt,(np.mean(np.array(wins)>0) if wins else 0)
mos=np.array([idx[i].month!=idx[i-1].month for i in range(len(idx))])
def monthly(score,mk,gt,a,b,N=10):
    s=score.where(mem&gtop if gt else mem).to_numpy(); i0,i1=idx.searchsorted(pd.Timestamp(a)),idx.searchsorted(pd.Timestamp(b)); v=1.;w={};cash=1.;eq=[];nt=0
    for t in range(i0,i1):
        if mos[t] or t==i0:
            y=t-1; val=cash+sum(sh*o[t,k] for k,sh in w.items()); old=w; w={}; cash=val
            if mk==0 or qok[y]:
                z=np.where(np.isnan(s[y])|dd_[t],-9e9,s[y]); top=[k for k in np.argsort(-z)[:N] if z[k]>0]
                for k in top: w[k]=val/N/o[t,k]; cash-=val/N
            tv=sum(abs(w.get(k,0)-old.get(k,0))*o[t,k] for k in set(w)|set(old)); cash-=tv*FEE; nt+=len(set(w)-set(old))
        eq.append(cash+sum(sh*cl[t,k] for k,sh in w.items()))
    return pd.Series(eq,index=idx[i0:i1]),nt,None
E={t:px[t]['Close'].reindex(idx).ffill() for t in"SPY QQQ XLK XLV XLF XLE XLI XLY XLP XLU XLB SHY".split()}; ED=pd.DataFrame(E); ER=ED.pct_change(fill_method=None).fillna(0); E2=ED>ED.rolling(200).mean(); E3=ED/ED.shift(63)-1; E12=ED/ED.shift(252)-1
def etf(kind,a,b):
    W=pd.DataFrame(0.,index=idx,columns=ED.columns)
    if kind in('QQQ','SPY'): W[kind]=1.
    elif kind=='QQQ>200否则现金': W['QQQ']=E2.QQQ*1.; W['SHY']=1-W.QQQ
    elif kind=='QQQ>200否则防守板块':
        d=E3[['XLV','XLP','XLU']].where(E2[['XLV','XLP','XLU']]); W['QQQ']=E2.QQQ*1.; bst=d.fillna(-9).idxmax(axis=1); hav=d.notna().any(axis=1)
        for t in('XLV','XLP','XLU'): W[t]=((~E2.QQQ)&hav&(bst==t))*1.
        W['SHY']=((~E2.QQQ)&~hav)*1.
    else:
        x=(E12 if '12' in kind else E3)[[c for c in ED if c.startswith('XL')]]; rk=x.rank(axis=1,ascending=False); W.loc[:,x.columns]=((rk<=3)&(x>0))/3.; W=W.where(pd.Series(mos,index=idx)).ffill().fillna(0)
    Ws=W.shift(1).fillna(0); r=(Ws*ER).sum(axis=1)-(Ws-Ws.shift(1).fillna(0)).abs().sum(axis=1)*.0005
    return (1+r.loc[a:b].iloc[:]).cumprod(),int((Ws.diff().abs().sum(axis=1)>.1).loc[a:b].sum()),None
def stat(e):
    y=len(e)/252; g=e.iloc[-1]/e.iloc[0]; c=g**(1/y)-1; d=(e/e.cummax()-1).min(); r=e.pct_change().dropna(); return c,d,c/abs(d),r.mean()/r.std()*252**.5
SP=(('train','2011-01-03','2019-01-01'),('test','2019-01-01','2026-12-08'))
if __name__=='__main__':
    cfg=[]
    for (en,ee),g,(xn,xx),mk in itertools.product(ENT.items(),(0,1),EX.items(),(0,1,2)):
        ent=(ee&gtop if g else ee).to_numpy(); X=xx.to_numpy()
        cfg.append((f"{en}|{'强行业' if g else '全部'}|{xn}|{['不看大盘','QQQ<200不买','QQQ<200清仓'][mk]}",lambda a,b,ent=ent,X=X,mk=mk:sim(ent,X,mk,a,b)))
    for (sn,sc),mk,g in itertools.product((('6月动量',r126),('12月动量',mom12)),(0,1),(0,1)):
        cfg.append((f"月换前10强|{sn}|{'强行业' if g else '全部'}|{['不看大盘','QQQ<200空仓'][mk]}",lambda a,b,sc=sc,mk=mk,g=g:monthly(sc,mk,g,a,b)))
    for k in('QQQ','SPY','QQQ>200否则现金','QQQ>200否则防守板块','板块前3(12月)','板块前3(3月)'): cfg.append(('ETF|'+k,lambda a,b,k=k:etf(k,a,b)))
    rows=[]
    for n,f in cfg:
        r=dict(n=n)
        for s,a,b in SP:
            e,nt,w=f(a,b); r.update(dict(zip((s+'_c',s+'_d',s+'_m',s+'_s'),stat(e)))); r[s+'_n']=nt; r[s+'_w']=w
        rows.append(r)
    R=pd.DataFrame(rows); R.to_csv('results.csv',index=False,float_format='%.4f')
    pd.set_option('display.width',220); pd.set_option('display.max_colwidth',60); fm=lambda r:f"{r.n:44s} 选:{r.train_c:6.1%}/{r.train_d:4.0%} 夏普{r.train_s:.2f} | 验:{r.test_c:6.1%}/{r.test_d:4.0%} 夏普{r.test_s:.2f} {r.test_n}笔"
    print(len(R),'种'); 
    for t,k in(('选段按收益回撤比前10','train_m'),('选段按年化前8','train_c'),('【只看后视】验段按年化前8','test_c')):
        print('##',t); [print(fm(r)) for r in R.nlargest(10 if k=='train_m' else 8,k).itertuples()]
    print('## ETF/月换'); [print(fm(r)) for r in R[R.n.str.startswith(('ETF','月换'))].itertuples()]
    print('名次相关(选段→验段) 年化',round(R.train_c.corr(R.test_c,method='spearman'),2),'收益回撤比',round(R.train_m.corr(R.test_m,method='spearman'),2))
    A=R[R.n.str.contains(r'\|破')].copy(); A[['en','g','x','m']]=A.n.str.split('|',expand=True)
    for c in('en','g','x','m'): print(A.groupby(c)[['train_c','train_d','test_c','test_d']].mean().map(lambda v:f'{v:.1%}').to_string())
