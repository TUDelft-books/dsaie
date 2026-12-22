"""Read the BWDF spreadsheets (data/InflowData.xlsx, data/WeatherData.xlsx) and write data/hourly.pkl: hourly table with one row per clock hour; short gaps filled by interpolation, long gaps left as NaN."""
import os
import pandas as pd, numpy as np, holidays
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
d=pd.read_excel(f'{DATA}/InflowData.xlsx'); w=pd.read_excel(f'{DATA}/WeatherData.xlsx')
def clean(d):
    t=pd.to_datetime(d.iloc[:,0],format='%d/%m/%Y %H:%M'); d=d.iloc[:,1:].set_axis(t)
    return d.groupby(level=0).mean().asfreq('h')     # autumn clock change: average the double hour; spring: NaN, then filled
q=clean(d); q.columns=[f'D{i}' for i in range(1,11)]; w=clean(w); w.columns=['rain','temp','hum','wind']
def fill(s,n=6):
    na=s.isna(); g=(na!=na.shift()).cumsum(); L=na.groupby(g).transform('sum')
    return s.interpolate(limit_area='inside').where(~na|(L<=n))
raw=q.isna().mean(); q=q.apply(fill); w=w.apply(fill)
it=holidays.Italy(years=[2021,2022,2023]); q['holiday']=[x.date() in it for x in q.index]
q=q.join(w); q.to_pickle(f'{DATA}/hourly.pkl')
n=len(q); days=n//24; a,b=round(.7*days)*24,round(.85*days)*24
print(q.index[[0,a,b,n-1]])
for c in q.columns[:10]:
    v=q[c].values; ok=~np.isnan(v); cs=np.r_[0,np.cumsum(~ok)]
    good=lambda lo,hi: sum(cs[t+24]-cs[t-168]==0 for t in range(lo+168,hi-23))
    print(c,'missing before/after fill %.1f%% %.1f%%'%(raw[c]*100,(~ok).mean()*100),'windows train/val/test',good(0,a),good(a,b),good(b,n))
