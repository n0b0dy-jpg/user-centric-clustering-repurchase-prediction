"""
mlp_torch.py — sklearn 风格的小型 PyTorch MLP（二分类）

- 固定 64-32 结构 + dropout，适合小样本（本例训练集约 1900 行）；
- 内部再切 15% 分层验证做 early stopping，回滚最佳权重；
- use_pos_weight=True 时用 BCEWithLogitsLoss(pos_weight=neg/pos) 处理不平衡。
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


class TorchMLP(ClassifierMixin, BaseEstimator):
    _estimator_type = "classifier"

    def __init__(self, hidden=(64, 32), dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 epochs=80, batch_size=128, patience=12, val_fraction=0.15,
                 seed=42, use_pos_weight=False, verbose=False):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.val_fraction = val_fraction
        self.seed = seed
        self.use_pos_weight = use_pos_weight
        self.verbose = verbose

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in
                ["hidden", "dropout", "lr", "weight_decay", "epochs", "batch_size",
                 "patience", "val_fraction", "seed", "use_pos_weight"]}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()

        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=self.val_fraction, stratify=y, random_state=self.seed
        )

        layers, d_in = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(self.dropout)]
            d_in = h
        layers.append(nn.Linear(d_in, 1))
        net = nn.Sequential(*layers)

        pos_weight = None
        if self.use_pos_weight:
            n_pos = max(1.0, float(y_tr.sum()))
            n_neg = max(1.0, float(len(y_tr) - y_tr.sum()))
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr).view(-1, 1)
        Xv, yv = torch.from_numpy(X_va), np.asarray(y_va)

        best_auc, best_state, bad = -1.0, None, 0
        epoch = 0
        for epoch in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xt))
            for start in range(0, len(Xt), self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad()
                loss = criterion(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()

            net.eval()
            with torch.no_grad():
                val_prob = torch.sigmoid(net(Xv)).cpu().numpy().ravel()
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(yv, val_prob)
            except ValueError:
                auc = 0.0

            if auc > best_auc:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = int(X.shape[1])
        self.best_val_auc_ = float(best_auc)
        self.epochs_run_ = epoch + 1
        if self.verbose:
            print(f"    MLP: {epoch + 1} epochs, best inner-val AUC={best_auc:.4f}")
        return self

    def predict_proba(self, X):
        import torch
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            p = torch.sigmoid(self.net_(X)).cpu().numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
