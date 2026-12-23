"""Linear regression solved exactly (least squares with a ridge penalty), as a check on the linear model trained by gradient descent.
The penalty and the centring are chosen on the validation period."""
from common import *


def run(strategy, center, alpha, data, periods):
    X, F, Y = (v.double() for v in data['train'])
    Y = Y[:, :1] if strategy == 'recursive' else Y
    mu = X[:, :, 0].mean(1, keepdim=True) * center
    def design(x, m): return torch.cat([x[:, :, 0] - m, x[:, :, 1:].flatten(1)], 1)
    A = design(X, mu); am, ym = A.mean(0), (Y - mu).mean(0)
    W = torch.linalg.solve((A - am).T @ (A - am) + alpha * torch.eye(A.shape[1], device=device, dtype=A.dtype), (A - am).T @ (Y - mu - ym))
    model = lambda x, f: (lambda m: (design(x, m) - am) @ W + ym + m)(x[:, :, 0].mean(1, keepdim=True) * center)
    model.eval = model.train = lambda: None
    return [rmse(model, strategy, {'std': data['std'], p: tuple(v.double() for v in data[p])}, p) for p in periods]


if __name__ == '__main__':
    data, rows = load(('train', 'val', 'test')), []
    for strategy in ('direct', 'recursive'):
        grid = [(run(strategy, c, l, data, ['val'])[0], c, l) for c in (0., 1.) for l in 10. ** np.arange(-2, 6.1, .5)]
        val, c, l = min(grid)
        rows.append(dict(model='linear, exact', strategy=strategy, center=bool(c), alpha=l, val=val, test=run(strategy, c, l, data, ['test'])[0]))
    df = pd.DataFrame(rows); df.to_csv(f'{HERE}/results/ridge.csv', index=False); print(df.round(3).to_string(index=False))
