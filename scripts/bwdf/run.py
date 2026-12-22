"""Train one kind of model for a grid of DMAs, feature sets, learning rates, dropout rates and seeds, all at once.
usage: run.py --kind encdec --dmas D4 --feats dow,dow+hour --lag 0,1 --lr 0.001,0.003 --drop 0,0.2 --seeds 2 --tag grid1"""
import argparse, itertools; from bwdf import *
p = argparse.ArgumentParser(); A = p.add_argument; F = lambda s: [float(x) for x in s.split(',')]
A('--kind'); A('--out', type=int, default=24); A('--h', type=int, default=64); A('--steps', type=int, default=2000); A('--bs', type=int, default=128); A('--lr', type=F, default=[3e-3])
A('--center', type=F, default=[1.]); A('--lag', type=F, default=[0.]); A('--drop', type=F, default=[0.]); A('--feats', default='dow'); A('--dmas', default=','.join(DMAS)); A('--seeds', type=int, default=1)
A('--seed0', type=int, default=0); A('--hol', type=int, default=1); A('--tag', default=''); A('--splits', default='A'); A('--pool', type=int, default=0); A('--save', type=int, default=0); a = p.parse_args(); t0 = time.time(); dmas = a.dmas.split(','); D = Data(dmas, bool(a.hol), a.splits)
r = pd.DataFrame(itertools.product(range(len(a.splits) if a.pool else len(D.items)), a.feats.split(','), a.center, a.lag, a.lr, a.drop, range(a.seed0, a.seed0 + a.seeds)), columns=['i', 'feats', 'center', 'lag', 'lr', 'drop', 'seed'])
V = lambda c: torch.tensor(r[c].values, dtype=torch.float32, device=dev)[:, None, None]; d = torch.tensor(r.i.values, device=dev); torch.manual_seed(1 + a.seed0)
net = Net(a.kind, len(r), mask(r.feats), a.out, a.h, V('center'), V('lag')[..., None], V('drop')).to(dev)
group = d[:, None] + torch.arange(len(dmas), device=dev) * len(a.splits) if a.pool else None      # items are ordered by DMA, then split
hist = fit(net, D, d, a.steps, V('lr')[:, 0, 0], a.bs, every=200 if a.pool else 100, seed=a.seed0, group=group); R = []
for x in (group.T if a.pool else [d]):
    q = r.copy(); q['val'], q['test'] = evaluate(net, D, x, 'val'), evaluate(net, D, x, 'test'); q['dma'], q['split'] = zip(*[D.items[i] for i in x.tolist()]); q['best'] = (hist.argmin(0) + 1) * (200 if a.pool else 100); R.append(q)
if a.save:                         # squared error of every test window and forecast hour, in (L/s)^2
    _, y, t, ok = evaluate(net, D, d, 'test', keep=True); e = ((y - D.batch(d, t)[1])**2).cpu().numpy() * D.std[r.i.values][:, None, None]**2
    np.savez(f'{HERE}/results/err_{a.tag}_{a.kind}{a.out}.npz', e=e.astype('float32'), t=t.cpu().numpy(), ok=ok.cpu().numpy(), feats=r.feats.values.astype('U8'), split=np.array([D.items[i][1] for i in r.i]))
r = pd.concat(R); r['model'] = a.kind + ('-rec' if a.out == 1 else '') + (' pooled' if a.pool else ''); r['h'], r['steps'], r['bs'], r['hol'] = a.h, a.steps, a.bs, a.hol
r.drop(columns='i').to_csv(f'{HERE}/results/{a.tag}_{a.kind}{a.out}_h{a.h}_{a.seed0}.csv', index=False); print(a.kind, a.out, a.h, len(r), 'models', round(time.time() - t0), 's')
