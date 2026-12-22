"""Naive and linear baselines for all DMAs, with and without holidays counted as Sundays."""
from bwdf import *
rows = []
for hol in (0, 1):
    D = Data(DMAS, bool(hol), 'ABC')
    for i, (m, sp) in enumerate(D.items):
        if not hol: rows += [[m, sp, f'naive{l}', '-', 0, 0, *naive(D, i, l)] for l in (24, 168)]
        rows += [[m, sp, 'linear' + ('-rec' if o == 1 else ''), f, c, hol, *linear(D, i, f, o, c)] for c in (0, 1) for f in FEATS for o in (24, 1)]
pd.DataFrame(rows, columns=['dma', 'split', 'model', 'feats', 'center', 'hol', 'val', 'test']).to_csv(f'{HERE}/results/base.csv', index=False)
