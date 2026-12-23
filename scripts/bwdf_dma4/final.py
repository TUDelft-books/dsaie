"""Train the best setting of every variant again from scratch, with 10 new seeds, and evaluate it on the validation and test periods.
Plain PyTorch, no sharing of the GPU needed. This is the only script that uses the test period for the networks.
usage: final.py --select             choose the settings from stages 2 and 4 and write results/best.json
       final.py --worker 0 --workers 1   train; several workers can run at the same time
       final.py --report             tables from the saved forecasts"""
import argparse, glob, json, time
from common import *
torch.set_num_threads(1)
p = argparse.ArgumentParser(); A = p.add_argument
A('--select', action='store_true'); A('--report', action='store_true'); A('--timing', action='store_true'); A('--dir', default='studies/full')
A('--worker', type=int, default=0); A('--workers', type=int, default=1); A('--seeds', type=int, default=10); a = p.parse_args()

if a.select:
    r = pd.DataFrame([json.loads(l) for f in glob.glob(f'{HERE}/{a.dir}/stage[24]_*.jsonl') for l in open(f)]); r['stage'] = r.stage.fillna(2).astype(int)
    g = r.groupby(['variant', 'stage', 'trial']).agg(stage1=('stage1', 'first'), val=('val', 'mean'), sd=('val', 'std'), n=('val', 'size'), hp=('hp', 'first')).reset_index()
    assert (g.n == 4).all() and len(g) == 15 * len(VARIANTS), 'stages 2 and 4 are not complete'
    best = g.loc[g.groupby('variant').val.idxmin()].set_index('variant').loc[VARIANTS]
    json.dump({v: dict(hp=b.hp, trial=int(b.trial), stage=int(b.stage), first_val=b.stage1, mean_val=b.val) for v, b in best.iterrows()}, open(f'{HERE}/results/best.json', 'w'), indent=1)
    print(best.drop(columns=['hp', 'n']).join(pd.DataFrame(best.hp.tolist(), index=best.index)).round(5).to_string())

elif a.report:
    data = load(('val', 'test')); y = data['test'][2].cpu().numpy() * data['std'] + data['mean']; past = data['test'][0][:, :, 0].cpu().numpy() * data['std'] + data['mean']
    r = pd.concat(map(pd.read_csv, glob.glob(f'{HERE}/studies/final_*.csv'))); assert (r.groupby('variant').seed.nunique() == a.seeds).all() and r.variant.nunique() == len(VARIANTS)
    r = r.sort_values(['variant', 'seed']); r.to_csv(f'{HERE}/results/final_runs.csv', index=False)
    e = {'same hour last week': (past[:, :24] - y) ** 2}                                  # squared errors (window, hour), averaged over the seeds
    for v in VARIANTS: e[v] = np.mean([(np.load(f'{HERE}/studies/{v}_{s}.npz')['test'] - y) ** 2 for s in range(a.seeds)], 0)
    week = (data['test_start'] - data['test_start'][0]) // 168; W = week.max() + 1; rng = np.random.default_rng(0); draws = rng.integers(0, W, (10000, W))
    n = np.bincount(week); S = {v: np.bincount(week, x.mean(1)) for v, x in e.items()}      # resample whole weeks: windows of the same week overlap
    boot = {v: np.sqrt(s[draws].sum(1) / n[draws].sum(1)) for v, s in S.items()}
    g = r.groupby('variant'); t = pd.DataFrame({'val': g.val.mean(), 'val_sd': g.val.std(), 'test': g.test.mean(), 'test_sd': g.test.std(), 'parameters': g.parameters.first()}).loc[VARIANTS]
    for b in ('linear-direct', 'mlp-direct', 'mlp-recursive'):
        q = {v: np.percentile(100 * (boot[v] / boot[b] - 1), [2.5, 97.5]) for v in VARIANTS}
        t[f'vs {b} [%]'] = [f'{100 * (np.sqrt(e[v].mean() / e[b].mean()) - 1):+.1f} [{q[v][0]:+.1f}, {q[v][1]:+.1f}]' for v in VARIANTS]
    t.to_csv(f'{HERE}/results/final_table.csv'); print(t.round(3).to_string()); print('same hour last week, test:', round(np.sqrt(e['same hour last week'].mean()), 3))
    h = pd.DataFrame({v: np.sqrt(x.mean(0)) for v, x in e.items()}, index=range(1, 25)); h.to_csv(f'{HERE}/results/error_per_hour.csv', index_label='hours ahead'); print(h.iloc[[0, 1, 2, 5, 11, 17, 23]].T.round(2).to_string())

else:
    best = json.load(open(f'{HERE}/results/best.json')); rows = []; data = load(('train', 'val', 'test'))
    for v, seed in [(v, s) for v in VARIANTS for s in range(a.seeds)][a.worker::a.workers]:
        t0 = time.time(); model, step = fit(v, data, 2000 + seed, **best[v]['hp']); seconds = time.time() - t0
        val, test = rmse(model, v, data, 'val'), rmse(model, v, data, 'test')
        rows.append(dict(variant=v, seed=seed, val=val, test=test, best_step=step, seconds=seconds, parameters=sum(q.numel() for q in model.parameters())))
        if a.timing: print(v, round(seconds, 1), 's', flush=True); continue
        P = torch.cat([forecast(model, v, x, f) for x, f in zip(data['test'][0].split(512), data['test'][1].split(512))]).cpu().numpy()
        np.savez(f'{HERE}/studies/{v}_{seed}.npz', test=(P * data['std'] + data['mean']).astype('float32'))
    if a.timing: pd.DataFrame(rows)[['variant', 'seconds']].to_csv(f'{HERE}/results/seconds.csv', index=False)
    else: pd.DataFrame(rows).to_csv(f'{HERE}/studies/final_{a.worker}.csv', index=False)
