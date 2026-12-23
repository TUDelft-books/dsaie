"""Hyperparameter search on the validation period; the test period is never loaded. Every variant gets the same number of trials.
Stage 1: Optuna (TPE) with --trials trials per variant. Stage 2: the best 10 settings again with 4 new seeds.
Stage 3: --trials more trials per variant around its best setting, in ranges that go beyond the edges of stage 1.
Stage 4: the best 5 settings of stage 3 with the same 4 seeds. The lowest mean error of stages 2 and 4 wins (final.py --select).
usage: search.py --stage 1 --worker 0 --workers 16   (start all the workers at once; search.sh does this)"""
import argparse, fcntl, json, os, time, warnings
import optuna
from common import *
warnings.filterwarnings('ignore'); optuna.logging.set_verbosity(optuna.logging.ERROR); torch.set_num_threads(1)
p = argparse.ArgumentParser(); A = p.add_argument
A('--stage', type=int); A('--worker', type=int, default=0); A('--workers', type=int, default=1); A('--trials', type=int, default=200)
A('--variants', default=','.join(VARIANTS)); A('--dir', default='studies'); a = p.parse_args(); variants = a.variants.split(',')


def study(v, refine=False):
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(f'{HERE}/{a.dir}/{v}{"_refine" * refine}.log'))
    sampler = optuna.samplers.TPESampler(n_startup_trials=30 if refine else 50, multivariate=True, constant_liar=True, seed=a.worker)
    return optuna.create_study(study_name=v, storage=storage, sampler=sampler, load_if_exists=True)


def space(t, v):
    hp = dict(lr=t.suggest_float('lr', 1e-4, 1e-2, log=True), wd=t.suggest_float('wd', 1e-4, 1., log=True),
              batch=t.suggest_categorical('batch', [64, 128, 256]), steps=t.suggest_categorical('steps', [1000, 2000, 4000]),
              center=t.suggest_categorical('center', [False, True]))
    if v.startswith('linear'): return hp
    hp['dropout'] = t.suggest_float('dropout', 0., .5)
    if v.startswith('mlp'):
        return hp | dict(hidden=t.suggest_categorical('hidden', [32, 64, 128, 256, 512, 1024]), layers=t.suggest_int('layers', 1, 3),
                         activation=t.suggest_categorical('activation', ['relu', 'tanh']))
    return hp | dict(hidden=t.suggest_categorical('hidden', [16, 32, 64, 128, 256]), layers=t.suggest_int('layers', 1, 2))


def refine(t, v, best):
    """One step to each side of the best value on a longer ladder; the learning rate and the weight decay within a factor of 4 and 10."""
    def near(name, ladder):
        i = ladder.index(best[name]); return t.suggest_categorical(name, ladder[max(i - 1, 0):i + 2])
    hp = dict(lr=t.suggest_float('lr', best['lr'] / 4, best['lr'] * 4, log=True), wd=t.suggest_float('wd', best['wd'] / 10, best['wd'] * 10, log=True),
              batch=near('batch', [32, 64, 128, 256, 512]), steps=near('steps', [500, 1000, 2000, 4000, 8000]), center=True)
    if v.startswith('linear'): return hp
    mlp = v.startswith('mlp')
    if mlp: hp['activation'] = t.suggest_categorical('activation', ['relu', 'tanh'])
    return hp | dict(dropout=t.suggest_float('dropout', max(0., best['dropout'] - .15), best['dropout'] + .15), layers=near('layers', [1, 2, 3, 4] if mlp else [1, 2, 3]),
                     hidden=near('hidden', [16, 32, 64, 128, 256, 512, 1024, 2048] if mlp else [8, 16, 32, 64, 128, 256, 512]))


def score(v, hp, seed):
    for attempt in range(20):                # the GPU is shared: wait and try again if another worker is using the memory
        try: model, _ = fit(v, data, seed, **hp); e = rmse(model, v, data, 'val'); break
        except torch.OutOfMemoryError: print('out of memory, trying again', v, hp, flush=True)
        model = None; torch.cuda.empty_cache(); time.sleep(20)
    model = None; torch.cuda.empty_cache()
    return e if np.isfinite(e) and e < 50 else 50.


def tasks_left(n, name):
    """Numbers 0..n-1, each given to one worker only: a counter in a locked file, shared by all the workers."""
    while True:
        with open(f'{HERE}/{a.dir}/{name}', 'a+') as f:
            fcntl.flock(f, fcntl.LOCK_EX); f.seek(0); i = int(f.read() or 0); f.truncate(0); f.write(str(i + 1))
        if i >= n: return
        yield i


data = load(('train', 'val')); t0 = time.time()
if a.stage in (1, 3):
    studies = {v: study(v, a.stage == 3) for v in variants}
    if a.stage == 3: best = {v: b['hp'] for v, b in json.load(open(f'{HERE}/results/best_stage2.json')).items()}
    for i in tasks_left(len(variants) * a.trials, f'next{a.stage}'):
        v = variants[i % len(variants)]
        if a.stage == 1: objective = lambda t: score(v, space(t, v), t.number)
        else: objective = lambda t: score(v, refine(t, v, best[v]), 500 + t.number)
        studies[v].optimize(objective, n_trials=1)
        if i // len(variants) % 20 == 0: print(f'{time.time()-t0:.0f}s trial {i // len(variants)} {v} best {studies[v].best_value:.3f}', flush=True)
else:
    tasks = []
    for v in variants:
        done = [t for t in study(v, a.stage == 4).trials if t.value is not None]
        tasks += [(v, t.number, t.value, t.params | dict(center=t.params.get('center', True)), s)
                  for t in sorted(done, key=lambda t: t.value)[:10 if a.stage == 2 else 5] for s in range(1000, 1004)]
    with open(f'{HERE}/{a.dir}/stage{a.stage}_{a.worker}.jsonl', 'w') as f:
        for i in tasks_left(len(tasks), f'next{a.stage}'):
            v, n, first, hp, s = tasks[i]
            print(json.dumps(dict(variant=v, stage=a.stage, trial=n, stage1=first, seed=s, val=score(v, hp, s), hp=hp)), file=f, flush=True)
print(f'worker {a.worker} finished in {time.time()-t0:.0f}s', flush=True)
