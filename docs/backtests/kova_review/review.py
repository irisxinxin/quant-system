import pickle,sys,random,statistics as st,numpy as np,pandas as pd
from universe import *
PX=pickle.load(open(sys.argv[1],'rb'))
class S: pass
D={}
for t,df in PX.items():
    s=S(); s.d=[x.strftime('%Y-%m-%d') for x in df.index]; c=df['Close']
    s.o,s.h,s.l,s.c,s.v=[df[k].to_numpy(float) for k in('Open','High','Low','Close','Volume')]
    s.e10=c.ewm(span=10,adjust=False).mean().to_numpy(); s.e20=c.ewm(span=20,adjust=False).mean().to_numpy()
    s.s50=c.rolling(50).mean().to_numpy(); s.s200=c.rolling(200).mean().to_numpy()
    s.hh=df['High'].rolling(252).max().to_numpy(); s.ll=df['Low'].rolling(252).min().to_numpy()
    s.dv=(c*df['Volume']).rolling(20).mean().to_numpy()
    s.ix={d:i for i,d in enumerate(s.d)}; D[t]=s
Q=D['QQQ']; DAYS=Q.d
def at(s,d):
    if d in s.ix: return s.ix[d]
    for i,x in enumerate(s.d):
        if x>=d: return i
    return None
def fmt(r):
    if not r: return '0笔'
    r=sorted(x*100 for x in r); n=len(r); return f"{n}笔 胜{sum(x>0 for x in r)/n:.0%} 均{sum(r)/n:+.1f}% 中{r[n//2]:+.1f}%"
COST=.002
G=lambda d:all(D[e].c[D[e].ix[d]]>D[e].e10[D[e].ix[d]] and D[e].c[D[e].ix[d]]>D[e].e20[D[e].ix[d]] for e in('SPY','QQQ')) if d in Q.ix else False
def st2(s,i): return i>=252 and s.c[i]>s.s50[i]>s.s200[i]>s.s200[i-20] and s.c[i]>=.75*s.hh[i] and s.c[i]>=1.25*s.ll[i]
# --- 检查1: "推荐前赚/推荐后亏" 用错日期的影响
def r1(t,a,b):
    s=D[t]; out=[]; pos=0
    for i in range(252,len(s.c)-1):
        if pos==0:
            if a<=s.d[i]<b and s.c[i]>s.e10[i] and st2(s,i) and G(s.d[i]): pos=1;e=s.o[i+1];g=0
        elif s.c[i]<s.e20[i]: out.append(g+pos*(s.o[i+1]/e-1)-COST); pos=0
        elif pos==1 and s.c[i]<s.e10[i]: g+=.5*(s.o[i+1]/e-1); pos=.5
    if pos: out.append(g+pos*(s.c[-1]/e-1)-COST)
    return out
def sixm(d): return (pd.Timestamp(d)-pd.DateOffset(months=6)).strftime('%Y-%m-%d')
print('== 检查1 站上10EMA买: 日期错误的影响')
for nm,F in(('旧日期(漏4-5月)',F0),('正确日期',F1)):
    ks=[t for t in F0 if t in D]
    print(nm,'| 推荐前6月',fmt([x for t in ks for x in r1(t,sixm(F[t]),F[t])]),'| 推荐后',fmt([x for t in ks for x in r1(t,F[t],'9')]))
mv=[t for t in F0 if F0[t]!=F1[t]]; print('首次推荐日被我记晚的票',len(mv),' 平均记晚天数',round(st.mean((pd.Timestamp(F0[t])-pd.Timestamp(F1[t])).days for t in mv)))
print('这些票在“真实推荐日→我记的推荐日”之间的涨幅:',fmt([D[t].c[at(D[t],F0[t])]/D[t].c[at(D[t],F1[t])]-1 for t in mv if t in D]))
# --- 检查2: 名单污染 + 只买一次
def once(t,d,nd=2):
    s=D[t]; i=at(s,d); b=0
    for k in range(i+1,len(s.c)):
        b=b+1 if s.c[k]<s.e20[k] else 0
        if b>=nd: return s.c[k]/s.c[i]-1-COST
    return s.c[-1]/s.c[i]-1-COST
print('== 检查2 推荐日买一次/破20EMA两天卖')
for nm,ks in(('全部(含只点名的)',[t for t in F1 if t in D]),('只留真推荐',[t for t in F1 if t in D and t not in SOFT])):
    f=lambda a,b:fmt([once(t,F1[t]) for t in ks if a<=F1[t]<b and at(D[t],F1[t]) is not None and at(D[t],F1[t])<len(D[t].c)-1])
    print(nm,'| 全部',f('0','9'),'| ≤5/15',f('0','2026-05-16'),'| 之后',f('2026-05-16','9'))
# --- 检查3: 追动量 止损参数
def chase(t,d,stop,nd):
    s=D[t]; out=[]; i=max(60,at(s,d) or 10**9)
    while i<len(s.c)-1:
        if not(s.c[i]>s.c[i-20:i].max() and s.v[i]>=1.2*s.v[i-20:i].mean() and s.c[i]>s.e10[i]): i+=1; continue
        e=s.c[i]; b=0; x=None
        for k in range(i+1,len(s.c)):
            if stop and s.l[k]<=e*(1-stop): x=min(s.o[k],e*(1-stop)); break
            b=b+1 if s.c[k]<s.e20[k] else 0
            if b>=nd: x=s.c[k]; break
        if x is None: x=s.c[-1]; k=len(s.c)-1
        out.append((s.d[i],x/e-1-COST)); i=k+1
    return out
print('== 检查3 追20日新高: 只改止损')
for nm,sp,nd in(('4%止损+破20EMA(原来)',.04,1),('8%止损',.08,2),('15%止损',.15,2),('不设硬止损,破20EMA两天',None,2)):
    a=[x for t in F1 if t in D and t not in SOFT for x in chase(t,F1[t],sp,nd)]
    print(nm,fmt([x[1] for x in a]),'| 4-5月',fmt([x[1] for x in a if x[0]<'2026-06-01']),'| 6月后',fmt([x[1] for x in a if x[0]>='2026-06-01']))
# --- 三绿回踩
def green(s,i): return i>=200 and s.e10[i]>s.e20[i] and s.c[i]>s.s50[i]>s.s200[i]
def pb(ts,ma,nd,frm,start=None,flt=None,dv=1e7):
    T=[]
    for t in ts:
        if t not in D: continue
        s=D[t]; i=201; n=len(s.c); E=s.e10 if ma==10 else s.e20
        while i<n-1:
            d=s.d[i]
            ok=d>=frm and (start is None or d>=start[t]) and green(s,i) and green(s,i-1) and s.dv[i]>=dv and s.c[i]>=5 and s.c[i-1]>E[i-1] and s.l[i]<=E[i]*1.005 and s.c[i]>=E[i] and (flt is None or flt(t,d))
            if not ok: i+=1; continue
            b=0;x=None
            for k in range(i+1,n):
                b=b+1 if s.c[k]<s.e20[k] else 0
                if b>=nd: x=k;break
            e=s.o[i+1]
            if x is None or x+1>=n: T.append(dict(t=t,d=s.d[i+1],x=None,r=s.c[-1]/e-1-COST)); break
            T.append(dict(t=t,d=s.d[i+1],x=s.d[x+1],r=s.o[x+1]/e-1-COST)); i=x+1
    return T
def px(s,d,f):
    i=s.ix.get(d)
    if i is None: return s.c[max(0,np.searchsorted(s.d,d)-1)]
    return (s.o if f=='o' else s.c)[i]
def port(T,N,frm,reps=100,seed=1):
    rnd=random.Random(seed); days=[d for d in DAYS if d>=frm]; by={}
    for x in T: by.setdefault(x['d'],[]).append(x)
    res=[]
    for _ in range(reps):
        cash,pos,pk,dd=1.,[],1.,0.
        for d in days:
            keep=[]
            for x,sh in pos:
                if x['x']==d: cash+=sh*px(D[x['t']],d,'o')*.999
                else: keep.append((x,sh))
            pos=keep; eq=cash+sum(sh*px(D[x['t']],d,'o') for x,sh in pos); c=by.get(d,[])[:]; rnd.shuffle(c)
            for x in c:
                if len(pos)>=N: break
                a=min(cash,eq/N)
                if a<eq/N*.5: break
                pos.append((x,a*.999/px(D[x['t']],d,'o'))); cash-=a
            eq=cash+sum(sh*px(D[x['t']],d,'c') for x,sh in pos); pk=max(pk,eq); dd=min(dd,eq/pk-1)
        res.append((eq-1,dd))
    r=sorted(a for a,_ in res); return f"{r[len(r)//2]:+.0%} [{r[len(r)//10]:+.0%}~{r[9*len(r)//10]:+.0%}] 回撤{st.mean(b for _,b in res):.0%}"
bh=lambda e,f:f"{e}{D[e].c[-1]/D[e].o[at(D[e],f)]-1:+.0%}"
if __name__=='__main__':
    print('== 检查4 网安/医疗三绿回踩 独立复算(6/1起)')
    for nm,ts,N in(('网安',C,5),('网安',C,10),('网安+医疗',C+M,10),('网安+医疗',C+M,5),('研发生科',R,10)):
        for ma,nd in((10,1),(10,2),(20,1),(20,2)):
            T=pb(ts,ma,nd,'2026-06-01'); print(nm,f'{N}仓 回踩{ma} 破{nd}天',port(T,N,'2026-06-01',60),'|',fmt([x['r'] for x in T]))
    print(' '.join(bh(e,'2026-06-01') for e in ETF))
    print('== 检查5 板块实时判断(不靠事后)')
    EM=lambda t:['HACK'] if t in C else ['XLV','XBI']
    def lead(t,d):
        for e in EM(t):
            s=D[e]; i=s.ix.get(d); j=Q.ix.get(d)
            if i and i>=63 and s.c[i]>s.s50[i] and s.c[i]/s.c[i-63]>Q.c[j]/Q.c[j-63]: return True
        return False
    def up(t,d): return any(D[e].c[D[e].ix[d]]>D[e].s50[D[e].ix[d]] for e in EM(t))
    for nm,f in(('不判断',None),('ETF在50日线上',up),('ETF在50日线上且3月跑赢QQQ',lead)):
        for un,ts,N in(('网安',C,5),('网安+医疗',C+M,10)):
            for fr in('2024-11-01','2026-06-01','2026-09-01'):
                T=pb(ts,20 if ts is C else 10,1 if ts is C else 2,fr,flt=f); print(nm,un,fr,port(T,N,fr,60),len(T))
    print('24/11起',' '.join(bh(e,'2024-11-01') for e in ETF)); print('9/1起',' '.join(bh(e,'2026-09-01') for e in ETF))
    print('== 检查6 同一方法用在Kova推荐池(推荐后,可反复) 4/13起')
    K=[t for t in F1 if t in D and t not in SOFT]
    for ma,nd in((10,1),(10,2),(20,1),(20,2)):
        T=pb(K,ma,nd,'2026-04-13',start=F1); print(f'回踩{ma} 破{nd}天',port(T,10,'2026-04-13',60),'|',fmt([x['r'] for x in T]),'| 4-5月进场',fmt([x['r'] for x in T if x['d']<'2026-06-01']),'| 6月后',fmt([x['r'] for x in T if x['d']>='2026-06-01']))
    print(' '.join(bh(e,'2026-04-13') for e in ETF))
