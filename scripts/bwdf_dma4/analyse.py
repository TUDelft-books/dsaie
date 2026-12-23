"""Closer look at the final test forecasts: seeds, failed runs, months, holidays and differences between the encoder-decoders."""
from common import *
r = pd.read_csv(f'{HERE}/results/final_runs.csv'); data = load(('test',)); y = data['test'][2].cpu().numpy() * data['std'] + data['mean']; t = data['test_start']
P = {v: np.stack([np.load(f'{HERE}/studies/{v}_{s}.npz')['test'] for s in range(10)]) for v in VARIANTS}
print(r.pivot(index='variant', columns='seed', values='test').loc[VARIANTS].round(3).to_string()); bad = r[r.val > 2.6]; print('failed runs:\n', bad.to_string())
g = r[r.val <= 2.6].groupby('variant'); print(pd.DataFrame({'n': g.size(), 'val': g.val.mean(), 'test': g.test.mean(), 'test_sd': g.test.std()}).loc[VARIANTS].round(3).to_string())
ok = {v: [s for s in range(10) if s not in bad[bad.variant == v].seed.values] for v in VARIANTS}
E = {v: ((P[v][ok[v]] - y) ** 2).mean(0) for v in VARIANTS}; week = (t - t[0]) // 168; W = week.max() + 1; D = np.random.default_rng(0).integers(0, W, (10000, W))
def compare(a, b):
    A, B = (np.bincount(week, E[v].mean(1)) for v in (a, b)); q = 100 * (np.sqrt(A[D].sum(1) / B[D].sum(1)) - 1)
    print(f'{a} vs {b}: {100 * (np.sqrt(A.sum() / B.sum()) - 1):+.1f}% [{np.percentile(q, 2.5):+.1f}, {np.percentile(q, 97.5):+.1f}], better in {(A < B).sum()} of {W} weeks')
for a, b in [('rnn-encdec', 'mlp-direct'), ('gru-encdec', 'mlp-direct'), ('lstm-encdec', 'mlp-direct'), ('lstm-encdec', 'rnn-encdec'), ('gru-encdec', 'rnn-encdec'), ('gru-encdec', 'lstm-encdec'), ('lstm-direct', 'lstm-encdec'), ('gru-encdec', 'gru-direct'), ('rnn-encdec', 'rnn-direct'), ('rnn-encdec', 'lstm-direct')]: compare(a, b)
hours = data['time'].values[t[:, None] + np.arange(H)]; h = pd.DatetimeIndex(hours.ravel())
hol = h.strftime('%Y-%m-%d').isin(['2022-12-08', '2022-12-25', '2022-12-26', '2023-01-01', '2023-01-06']); kind = np.where(hol, 'holiday', np.where(h.day_of_week >= 5, 'weekend', 'working day'))
show = ['linear-direct', 'mlp-direct', 'mlp-recursive', 'lstm-direct', 'rnn-encdec', 'lstm-encdec', 'gru-encdec']
for name, key in (('month', h.strftime('%Y-%m')), ('type of day', kind)): print(np.sqrt(pd.DataFrame({v: E[v].ravel() for v in show}).groupby(np.asarray(key)).mean()).round(2).rename_axis(name).to_string())
