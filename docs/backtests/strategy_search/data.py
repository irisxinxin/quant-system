"""标普500 时点成分股 + 行情。输出 pickle 到 argv[1] 目录"""
import sys,re,json,pickle,urllib.request,warnings,pandas as pd,yfinance as yf
warnings.filterwarnings('ignore')
from bs4 import BeautifulSoup
out=sys.argv[1]
req=urllib.request.Request('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',headers={'User-Agent':'Mozilla/5.0'})
soup=BeautifulSoup(urllib.request.urlopen(req,timeout=40).read(),'html.parser')
tabs=soup.find_all('table',{'class':'wikitable'})
cur={}
for tr in tabs[0].find_all('tr')[1:]:
    td=[x.get_text(strip=True) for x in tr.find_all(['td','th'])]
    if len(td)>=4: cur[td[0].replace('.','-')]=(td[2],td[3])
chg=[]
req=urllib.request.Request('https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500',headers={'User-Agent':'Mozilla/5.0'})
ct=BeautifulSoup(urllib.request.urlopen(req,timeout=40).read(),'html.parser').find('table',{'id':'changes'})
for tr in ct.find_all('tr')[1:]:
    td=[x.get_text(strip=True) for x in tr.find_all(['td','th'])]
    if len(td)>=4:
        try: d=pd.Timestamp(td[0])
        except Exception: continue
        chg.append((d,td[1].replace('.','-'),td[3].replace('.','-') if len(td)>3 else ''))
chg.sort(key=lambda x:x[0],reverse=True)
# 倒推成员区间
iv={t:[[None,pd.Timestamp('2100-01-01')]] for t in cur}; mem=set(cur)
for d,a,r in chg:
    if a and a in mem:
        
        if iv[a][-1][0] is None: iv[a][-1][0]=d
        mem.discard(a)
    if r and r not in mem:
        iv.setdefault(r,[]).append([None,d]); mem.add(r)
for t in iv:
    for x in iv[t]:
        if x[0] is None: x[0]=pd.Timestamp('1990-01-01')
cut=pd.Timestamp('2010-01-01'); tk=[t for t in iv if any(b>cut for a,b in iv[t])]
print('当前',len(cur),'变更',len(chg),chg[0][0].date(),chg[-1][0].date(),'2010后曾为成员',len(tk))
etf="SPY QQQ XLK XLV XLF XLE XLI XLY XLP XLU XLB SHY".split()
px={}; al=tk+etf
for i in range(0,len(al),100):
    D=yf.download(al[i:i+100],start='2008-06-01',auto_adjust=True,progress=False,group_by='ticker')
    for t in al[i:i+100]:
        try:
            df=D[t].dropna()
            if len(df)>260: px[t]=df[['Open','High','Low','Close','Volume']].astype('float32')
        except Exception: pass
miss=[t for t in tk if t not in px]
pickle.dump(dict(px=px,iv=iv,gics=cur),open(out+'/sp.pkl','wb'))
print('有行情',len(px),'缺',len(miss),miss[:25])
