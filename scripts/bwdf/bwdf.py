"""Water demand forecasting on the BWDF data: many small models trained at once on the GPU.

Every model has its own weights, data (one DMA) and feature set; the losses are summed, so the models do not
influence each other. Task: 168 hours of demand -> next 24 hours, forecasts issued at any hour of the day.
"""
import math, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
torch.set_float32_matmul_precision('high'); torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__)); dev = 'cuda'; T, H = 168, 24
DMAS = [f'D{i}' for i in range(1, 11)]; FEATS = ['none', 'dow', 'dow+hour']; NF = 9
SPLITS = {'A': (.70, .85, 1.), 'B': (.55, .70, .85), 'C': (.40, .55, .70)}     # ends of the training, validation and test periods

class Data:
    def __init__(s, dmas=DMAS, holiday_as_sunday=False, splits='A'):
        q = pd.read_pickle(f'{HERE}/data/hourly.pkl'); s.items = [(m, c) for m in dmas for c in splits]; n = len(q); days = n // 24; Z = []; s.mean, s.std = [], []
        s.win = {'train': [], 'val': [], 'test': []}
        for m, c in s.items:                   # every item is one DMA with one chronological split, scaled with its own training period
            e1, e2, e3 = [round(x * days) * 24 for x in SPLITS[c]]; v = q[m].values.astype('float32'); mu, sd = np.nanmean(v[:e1]), np.nanstd(v[:e1])
            bad = np.r_[0, np.cumsum(np.isnan(v))]; Z.append(np.nan_to_num((v - mu) / sd)); s.mean.append(mu); s.std.append(sd)
            for k, lo, hi in (('train', 0, e1), ('val', e1, e2), ('test', e2, e3)):
                t = np.arange(lo + T, hi - H + 1); s.win[k].append(torch.tensor(t[bad[t+H] == bad[t-T]]).to(dev))
        s.z = torch.tensor(np.array(Z)).to(dev); s.mean, s.std = np.array(s.mean), np.array(s.std)
        dow = np.where(q.holiday & holiday_as_sunday, 6, q.index.day_of_week); hr = q.index.hour
        s.f = torch.tensor(np.c_[np.eye(7)[dow], np.sin(2*np.pi*hr/24), np.cos(2*np.pi*hr/24)], dtype=torch.float32).to(dev)
        s.how = torch.tensor(np.asarray(dow * 24 + hr)).to(dev)
        s.times = q.index
    def batch(s, d, t):
        """d (K,) DMA of each model, t (K,B) first forecast hour -> demand (K,B,T), target (K,B,H), features of the hour after each input
        (K,B,T,NF) and of each forecast hour (K,B,H,NF)"""
        ix = t[..., None] + torch.arange(-T, H, device=dev); z = s.z[d[:, None, None] if d.dim() == 1 else d[..., None], ix]
        return z[..., :T], z[..., T:], s.f[ix[..., 1:T+1]], s.f[ix[..., T:]]

def mask(feats):
    return torch.tensor([[0]*9 if f == 'none' else [1]*7+[0]*2 if f == 'dow' else [1]*9 for f in feats], dtype=torch.float32, device=dev)[:, None, None]

def cell(xw, h, c, Wh):
    i, f, g, o = torch.baddbmm(xw, h, Wh).chunk(4, -1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    return torch.sigmoid(o) * torch.tanh(c), c
fast_cell = torch.compile(cell)
U = lambda k, *s: nn.Parameter(torch.empty(*s).uniform_(-k, k))

class Lin(nn.Module):
    def __init__(s, K, i, o): super().__init__(); s.w = U(1/math.sqrt(i), K, i, o); s.b = U(1/math.sqrt(i), K, 1, o)
    def forward(s, x): return torch.baddbmm(s.b, x, s.w)
class LSTM(nn.Module):       # same equations and initial weights as nn.LSTM
    def __init__(s, K, F, h): super().__init__(); k = 1/math.sqrt(h); s.h = h; s.x = U(k, K, F, 4*h); s.r = U(k, K, h, 4*h); s.b = nn.Parameter(U(k, K, 1, 4*h) + U(k, K, 1, 4*h))
    def forward(s, x, state=None):
        K, B, L, F = x.shape; f = fast_cell if s.training else cell
        xw = torch.baddbmm(s.b, x.reshape(K, B*L, F), s.x).view(K, B, L, -1).unbind(2); out = []
        h, c = state or (x.new_zeros(K, B, s.h),) * 2
        for w in xw: h, c = f(w, h, c, s.r); out.append(h)
        return out, (h, c)

class Net(nn.Module):
    """kind: mlp, lstm (direct, out=24 or one step, out=1) or encdec. center: subtract the mean of the input week, add it back at the end."""
    def __init__(s, kind, K, m, out=H, h=64, center=None, lag=False, drop=0.):
        super().__init__(); s.kind, s.out, s.m, s.lag, s.p = kind, out, m, lag, drop; s.center = center if center is not None else torch.zeros(K, 1, 1, device=dev)
        if kind == 'mlp': s.net = nn.Sequential(Lin(K, T + out*NF, h), nn.Tanh(), Lin(K, h, h), nn.Tanh()); s.fc = Lin(K, h, out)
        else:
            s.enc = LSTM(K, 1 + NF, h); s.fc = Lin(K, h, 1 if kind == 'encdec' else out)
            if kind == 'encdec': s.dec = LSTM(K, h + NF + 1, h)
    def drop(s, x):
        return x * (torch.rand_like(x) >= s.p) / (1 - s.p) if s.training and torch.is_tensor(s.p) else x
    def forward(s, z, fp, ff):
        mu = z.mean(-1, keepdim=True) * s.center; z = z - mu; fp = fp * s.m; ff = ff[:, :, :s.out] * s.m; K, B = z.shape[:2]
        if s.kind == 'mlp': y = s.fc(s.drop(s.net(torch.cat([z, ff.flatten(2)], -1))))
        else:
            _, st = s.enc(torch.cat([z[..., None], fp], -1))
            if s.kind == 'lstm': y = s.fc(s.drop(st[0]))
            else:            # the decoder reads the context and the known features of each forecast hour
                known = [ff, z[..., :H, None] * s.lag]      # lag: also the demand at the same hour one week earlier
                o, _ = s.dec(torch.cat([st[0][:, :, None].expand(-1, -1, H, -1), *known], -1), st)
                y = s.fc(s.drop(torch.stack(o, 2).view(K, B*H, -1))).view(K, B, H)
        return y + mu

@torch.no_grad()
def forecast(net, z, fp, ff):
    if net.out == H: return net(z, fp, ff)
    ys = []                  # recursive: slide the window one hour and add the forecast at the end
    for h in range(H):
        y = net(z, fp, ff[:, :, h:h+1]); ys.append(y); z = torch.cat([z[..., 1:], y], -1)
        if h < H-1: fp = torch.cat([fp[:, :, 1:], ff[:, :, h+1:h+2]], 2)
    return torch.cat(ys, -1)

@torch.no_grad()
def evaluate(net, D, d, split, stride=1, one_step=False, bs=512, keep=False):
    """RMSE in L/s of every model on all the windows of a split."""
    net.eval(); w = [D.win[split][i][::stride] for i in d.tolist()]; n = max(map(len, w)); se = 0; cnt = torch.tensor([len(x) for x in w], device=dev); P = []
    t = torch.stack([torch.cat([x, x[-1:].expand(n - len(x))]) for x in w]); ok = torch.arange(n, device=dev) < cnt[:, None]
    for i in range(0, n, bs):
        z, y, fp, ff = D.batch(d, t[:, i:i+bs]); p = net(z, fp, ff) if one_step else forecast(net, z, fp, ff)
        se = se + ((p - y[..., :p.shape[-1]])**2).mean(-1).mul(ok[:, i:i+bs]).sum(1)
        if keep: P.append(p)
    net.train(); r = (se / cnt).sqrt().cpu().numpy() * D.std[d.cpu().numpy()]
    return (r, torch.cat(P, 1), t, ok) if keep else r

def fit(net, D, d, steps, lr, bs=256, every=100, seed=0, group=None):
    """AdamW with a cosine learning rate and gradient clipping, separately for each model; keeps the weights with the lowest validation error.
    group (K, n): train each model on the windows of n items together, and select it on their average validation error."""
    g = torch.Generator(dev).manual_seed(seed); one = net.out == 1; ps = list(net.parameters()); K = len(d); m, v = [[torch.zeros_like(p) for p in ps] for _ in range(2)]
    lr = torch.as_tensor(lr, device=dev, dtype=torch.float32).expand(K)[:, None, None]; best = np.full(K, np.inf); keep = [p.detach().clone() for p in ps]; hist = []
    n = torch.tensor([len(D.win['train'][i]) for i in range(len(D.items))], device=dev)
    pool = torch.stack([torch.cat([w, w.new_zeros(int(n.max()) - len(w))]) for w in D.win['train']])
    for k in range(steps):
        dd = d[:, None].expand(K, bs) if group is None else group.gather(1, torch.randint(group.shape[1], (K, bs), device=dev, generator=g))
        z, y, fp, ff = D.batch(dd, pool[dd, (torch.rand(K, bs, device=dev, generator=g) * n[dd]).long()])
        loss = ((net(z, fp, ff) - y[..., :net.out])**2).mean((1, 2)); gr = torch.autograd.grad(loss.sum(), ps)
        with torch.no_grad():
            c = (1 / (sum(x.pow(2).sum((1, 2)) for x in gr).sqrt() + 1e-6)).clamp(max=1)[:, None, None]; u = k / steps
            e = lr * (min(1, u / .1) if u < .1 else .5 * (1 + math.cos(math.pi * (u - .1) / .9)) + 1e-3); b1, b2 = 1 - .9**(k+1), 1 - .999**(k+1)
            for p, x, a, b in zip(ps, gr, m, v):
                x = x * c; a.lerp_(x, .1); b.lerp_(x * x, .001); p.mul_(1 - .01 * e).sub_(e * (a / b1) / ((b / b2).sqrt() + 1e-8))
        if (k + 1) % every == 0:
            r = evaluate(net, D, d, 'val', stride=5, one_step=one) if group is None else np.mean([evaluate(net, D, x, 'val', stride=17, one_step=one) / D.std[x.tolist()] for x in group.T], 0); hist.append(r); up = r < best; best[up] = r[up]; u = torch.tensor(up, device=dev)
            for a, p in zip(keep, ps): a[u] = p.detach()[u]
    with torch.no_grad():
        for a, p in zip(keep, ps): p.copy_(a)
    return np.array(hist)

def linear(D, i, feats, out=H, center=False, lam=1.0):
    """Least squares (tiny ridge penalty) on the 168 values, plus indicators for the day, or for the hour of the week, of the forecast start."""
    def E(t):
        if feats == 'none': return D.f[t][:, :0].double()
        if feats == 'dow': return D.f[t[:, None] + torch.arange(out, device=dev), :7].flatten(1).double()
        return torch.eye(168, device=dev, dtype=torch.double)[D.how[t]]
    def X(t):
        z, y, _, _ = D.batch(torch.tensor([i], device=dev), t[None]); z, y = z[0].double(), y[0].double(); mu = z.mean(1, keepdim=True) * center
        return z - mu, E(t), y - mu, mu
    z, e, y, _ = X(D.win['train'][i]); A = torch.cat([z, e, torch.ones_like(z[:, :1])], 1); W = torch.linalg.solve(A.T@A + lam*torch.eye(A.shape[1], device=dev), A.T@y[:, :out]); r = []
    for sp in ('val', 'test'):
        t = D.win[sp][i]; z, e, y, mu = X(t); z = z + mu; ps = []
        for h in range(H // out):
            m = z.mean(1, keepdim=True) * center; e = E(t + h)
            p = torch.cat([z - m, e, torch.ones_like(m)], 1) @ W + m; ps.append(p); z = torch.cat([z[:, out:], p], 1)
        r.append((torch.cat(ps, 1) - y - mu).pow(2).mean().sqrt().item() * D.std[i])
    return r

def naive(D, i, lag=168):
    r = []
    for sp in ('val', 'test'):
        z, y, _, _ = D.batch(torch.tensor([i], device=dev), D.win[sp][i][None]); p = z[..., T-lag:T-lag+H]; r.append((p - y).pow(2).mean().sqrt().item() * D.std[i])
    return r
