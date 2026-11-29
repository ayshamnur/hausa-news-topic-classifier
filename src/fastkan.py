"""FastKAN classifier (Li, 2024: "Kolmogorov-Arnold Networks are Radial Basis Function Networks").

Each FastKAN layer replaces the B-spline basis of the original KAN with Gaussian radial basis
functions on a fixed grid, applied after LayerNorm, plus a SiLU "base" branch:
    y = W_spline . RBF(LayerNorm(x)) + W_base . SiLU(x)
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


class RadialBasisFunction(nn.Module):
    def __init__(self, grid_min=-2.0, grid_max=2.0, num_grids=8):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.grid = nn.Parameter(grid, requires_grad=False)
        self.denominator = (grid_max - grid_min) / (num_grids - 1)

    def forward(self, x):
        return torch.exp(-(((x[..., None] - self.grid) / self.denominator) ** 2))


class FastKANLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_grids=8, grid_min=-2.0, grid_max=2.0):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.rbf = RadialBasisFunction(grid_min, grid_max, num_grids)
        self.spline_linear = nn.Linear(in_dim * num_grids, out_dim, bias=False)
        nn.init.trunc_normal_(self.spline_linear.weight, std=0.1)
        self.base_linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        spline_basis = self.rbf(self.norm(x)).flatten(-2)
        return self.spline_linear(spline_basis) + self.base_linear(nn.functional.silu(x))


class FastKAN(nn.Module):
    def __init__(self, layers_hidden, num_grids=8, dropout=0.1):
        super().__init__()
        mods = []
        for i, (a, b) in enumerate(zip(layers_hidden[:-1], layers_hidden[1:])):
            mods.append(FastKANLayer(a, b, num_grids=num_grids))
            if i < len(layers_hidden) - 2:
                mods.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class FastKANClassifier(BaseEstimator, ClassifierMixin):
    """scikit-learn style wrapper with early stopping on a validation set."""

    def __init__(self, hidden=64, num_grids=8, lr=1e-3, weight_decay=1e-4, epochs=150,
                 batch_size=64, patience=15, dropout=0.1, seed=42):
        self.hidden, self.num_grids, self.lr, self.weight_decay = hidden, num_grids, lr, weight_decay
        self.epochs, self.batch_size, self.patience, self.dropout, self.seed = (
            epochs, batch_size, patience, dropout, seed)

    def _t(self, X):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        return torch.tensor(self.scaler_.transform(X), dtype=torch.float32)

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        self.scaler_ = StandardScaler().fit(Xd)
        self.classes_ = np.unique(y)
        Xt, yt = self._t(Xd), torch.tensor(y, dtype=torch.long)
        self.model_ = FastKAN([Xt.shape[1], self.hidden, len(self.classes_)],
                              num_grids=self.num_grids, dropout=self.dropout)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        best, best_state, wait, self.history_ = -1, None, 0, []
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(Xt), generator=g)
            tot = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            rec = {"epoch": ep + 1, "train_loss": tot / len(Xt)}
            if X_val is not None:
                f1 = f1_score(y_val, self.predict(X_val), average="weighted")
                rec["val_weighted_f1"] = f1
                if f1 > best:
                    best, best_state, wait = f1, copy.deepcopy(self.model_.state_dict()), 0
                else:
                    wait += 1
            self.history_.append(rec)
            if X_val is not None and wait >= self.patience:
                break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(self._t(X)), dim=1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
