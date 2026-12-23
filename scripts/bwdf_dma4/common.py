"""Data, models, training and evaluation for the comparison on DMA 4. Standard PyTorch only.

Task: the past 168 hours -> the next 24 hours, for forecasts issued at any hour of the day.
Input of every model: two sequences of 168 hours, the demand and the day of the week (one-hot), shape (batch, 168, 1 + 7).
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
T, H = 168, 24
device = torch.device('cuda')
CELLS = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}
VARIANTS = [f'{m}-{s}' for m in ('linear', 'mlp', *CELLS) for s in ('direct', 'recursive')] + [f'{c}-encdec' for c in CELLS]


# ---------- Data ----------
def load(periods=('train', 'val')):
    """Windows of each period on the GPU: past (N, 168, 8), day of the week of the forecast hours (N, 24, 7), target (N, 24).
    The periods are the first 70%, the next 15% and the last 15% of the days. A window never crosses the border between two periods."""
    s = pd.read_csv(f'{HERE}/data/dma4.csv', index_col=0, parse_dates=True)['demand']
    days = len(s) // 24
    a, b = round(.70 * days) * 24, round(.85 * days) * 24
    limits = {'train': (0, a), 'val': (a, b), 'test': (b, len(s))}
    mean, std = s.iloc[:a].mean(), s.iloc[:a].std()                   # standardize with the training period only
    z = torch.tensor(((s - mean) / std).values, dtype=torch.float32)
    dow = torch.eye(7)[torch.tensor(s.index.day_of_week.values).long()]
    data = {'std': std, 'mean': mean, 'time': s.index}
    for p in periods:
        lo, hi = limits[p]
        t = torch.arange(lo + T, hi - H + 1)                          # first hour of each forecast
        ix = t[:, None] + torch.arange(-T, H)
        ok = ~z[ix].isnan().any(1)                                    # drop the windows that touch a long gap
        t, ix = t[ok], ix[ok]
        past = torch.cat([z[ix[:, :T], None], dow[ix[:, :T]]], -1)
        data[p] = tuple(v.to(device) for v in (past, dow[ix[:, T:]], z[ix[:, T:]]))
        data[p + '_start'] = t.numpy()
    return data


# ---------- Models ----------
class Linear(nn.Module):
    def __init__(self, out, **_):
        super().__init__()
        self.fc = nn.Linear(T * 8, out)

    def forward(self, past, future):
        return self.fc(past.flatten(1))


class MLP(nn.Module):
    def __init__(self, out, hidden, layers, dropout, activation, **_):
        super().__init__()
        sizes, net = [T * 8] + [hidden] * layers, []
        for i, o in zip(sizes, sizes[1:]):
            net += [nn.Linear(i, o), {'relu': nn.ReLU, 'tanh': nn.Tanh}[activation](), nn.Dropout(dropout)]
        self.net = nn.Sequential(*net, nn.Linear(hidden, out))

    def forward(self, past, future):
        return self.net(past.flatten(1))


class Recurrent(nn.Module):
    """RNN, LSTM or GRU: reads the past week, then the last hidden state gives all the outputs."""
    def __init__(self, cell, out, hidden, layers, dropout, **_):
        super().__init__()
        self.rnn = CELLS[cell](8, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.)
        self.drop, self.fc = nn.Dropout(dropout), nn.Linear(hidden, out)

    def forward(self, past, future):
        output, _ = self.rnn(past)
        return self.fc(self.drop(output[:, -1]))


class EncoderDecoder(nn.Module):
    """The decoder starts from the states of the encoder. At each forecast hour it reads the context and the day of the week of that hour."""
    def __init__(self, cell, hidden, layers, dropout, **_):
        super().__init__()
        kw = dict(num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.)
        self.encoder, self.decoder = CELLS[cell](8, hidden, **kw), CELLS[cell](hidden + 7, hidden, **kw)
        self.drop, self.fc = nn.Dropout(dropout), nn.Linear(hidden, 1)

    def forward(self, past, future):
        output, state = self.encoder(past)
        context = output[:, -1:].expand(-1, H, -1)
        output, _ = self.decoder(torch.cat([context, future], -1), state)
        return self.fc(self.drop(output)).squeeze(-1)


class Centred(nn.Module):
    """Subtract the mean demand of the input week, and add it back to the forecast."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, past, future):
        mean = past[:, :, :1].mean(1)
        return self.model(torch.cat([past[:, :, :1] - mean[:, None], past[:, :, 1:]], -1), future) + mean


def build(variant, center, **hp):
    kind, strategy = variant.split('-')
    out = 1 if strategy == 'recursive' else H
    if strategy == 'encdec': model = EncoderDecoder(kind, **hp)
    elif kind in CELLS: model = Recurrent(kind, out, **hp)
    else: model = {'linear': Linear, 'mlp': MLP}[kind](out, **hp)
    return (Centred(model) if center else model).to(device)


# ---------- Training and evaluation ----------
@torch.no_grad()
def forecast(model, variant, past, future):
    """24-hour forecast. Recursive: run the one-step model 24 times, each time sliding the 168-hour window by one hour."""
    model.eval()
    if not variant.endswith('recursive'):
        y = model(past, future)
    else:
        y = []
        for h in range(H):
            y.append(model(past, None))
            past = torch.cat([past[:, 1:], torch.cat([y[-1], future[:, h]], -1)[:, None]], 1)
        y = torch.cat(y, 1)
    model.train()
    return y


def rmse(model, variant, data, period, stride=1):
    """RMSE in L/s over all the forecast hours."""
    past, future, y = (v[::stride] for v in data[period])
    p = torch.cat([forecast(model, variant, a, b) for a, b in zip(past.split(512), future.split(512))])
    return ((p - y) ** 2).mean().sqrt().item() * data['std']


def fit(variant, data, seed, lr, wd, batch, steps, checks=20, **hp):
    """AdamW, cosine learning rate, gradient clipping. Keeps the weights with the lowest 24-hour validation error, checked 20 times.
    All variants, also the recursive ones, are selected on the error of the full 24-hour forecast."""
    torch.manual_seed(seed)
    model = build(variant, **hp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    past, future, y = data['train']
    y = y[:, :1] if variant.endswith('recursive') else y
    best, weights, best_step = np.inf, None, 0
    order = torch.randperm(len(y), device=device); i = 0
    for step in range(1, steps + 1):
        if i + batch > len(y): order, i = torch.randperm(len(y), device=device), 0       # new epoch
        ix = order[i:i + batch]; i += batch
        loss = nn.functional.mse_loss(model(past[ix], future[ix]), y[ix])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % (steps // checks) == 0:
            e = rmse(model, variant, data, 'val', stride=5)            # every fifth window covers all hours of the day
            if e < best: best, best_step, weights = e, step, {k: v.clone() for k, v in model.state_dict().items()}
    if weights is None: return model, 0                                # diverged
    model.load_state_dict(weights)
    return model, best_step
