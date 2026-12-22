import pandas as pd,numpy as np,glob
R='/root/dsaie/scripts/bwdf/results/'; r=pd.concat([pd.read_csv(f) for f in glob.glob(R+'final_*.csv')]); b=pd.read_csv(R+'base.csv'); b=b[(b.dma=='D4')&b.split.isin(['A','B'])&(((b.center==1)&(b.hol==1))|b.model.str.startswith('naive'))]

q=pd.read_pickle('/root/dsaie/scripts/bwdf/data/hourly.pkl'); L={k:dict(np.load(R+f'err_final_{k}.npz',allow_pickle=True)) for k in ('encdec24','lstm24','lstm1','mlp24')}
for sp in 'AB':
    g=lambda k,f='dow':(lambda z:z['e'][(z['split']==sp)&(z['feats']==f)].mean(0))(L[k]); z=L['mlp24']; k=np.where(z['split']==sp)[0][0]; ok=z['ok'][k]; t=z['t'][k][ok]
    E,M=g('encdec24')[ok].mean(1),g('mlp24')[ok].mean(1); wk=pd.factorize(q.index[t].to_period('W'))[0]; rng=np.random.default_rng(0); W=wk.max()+1
    se=np.array([[E[wk==w].sum(),M[wk==w].sum()] for w in range(W)]); s=[np.sqrt(se[i,0].sum()/se[i,1].sum())-1 for i in rng.integers(0,W,(5000,W))]
    print(sp,'encdec vs MLP RMSE: %.1f%%, 95%% interval over resampled weeks %.1f to %.1f%%'%((np.sqrt(E.mean()/M.mean())-1)*100,*np.percentile(s,[2.5,97.5])*100),'weeks won',int((se[:,0]<se[:,1]).sum()),'of',W)
    m=pd.DataFrame({'encdec':E,'mlp':M},index=q.index[t]); print(np.sqrt(m.groupby(m.index.to_period('M')).mean()).round(2).T.to_string())
    tt=t[:,None]+np.arange(24); hol=q.holiday.values[tt]; we=(q.index.day_of_week.values[tt]>=5)&~hol
    for n,x in (('working day',~hol&~we),('weekend',we),('holiday',hol)): print('  ',n,*[f"{a} {np.sqrt(g(a)[ok][x].mean()):.2f}" for a in ('encdec24','mlp24','lstm24')])
