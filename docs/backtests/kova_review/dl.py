import yfinance as yf,pickle,sys,warnings;warnings.filterwarnings('ignore')
from universe import *
tk=sorted(set(C)|set(R)|set(M)|set(F1)|set(ETF)); out={}
for i in range(0,len(tk),80):
    D=yf.download(tk[i:i+80],start='2023-06-01',auto_adjust=True,progress=False,group_by='ticker')
    for t in tk[i:i+80]:
        try:
            df=D[t].dropna()
            if len(df)>30: out[t]=df[['Open','High','Low','Close','Volume']]
        except Exception: pass
pickle.dump(out,open(sys.argv[1],'wb')); print(len(tk),len(out),[t for t in tk if t not in out],out['QQQ'].index[-1])
