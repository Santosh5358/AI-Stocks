"""
LSTM neural network – supports binary (2-class) and 3-class targets.
Uses PyTorch with a scikit-learn-compatible wrapper API.
"""

import logging
from typing import Optional

import numpy as np

from .base import BaseModel

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    logger.warning("torch not installed – LSTM unavailable")


# ------------------------------------------------------------------ #
#  PyTorch module
# ------------------------------------------------------------------ #
if _HAS_TORCH:
    class _LSTMNet(nn.Module):
        def __init__(self, input_dim: int, num_classes: int = 2,
                     hidden_dim: int = 128, num_layers: int = 2,
                     dropout: float = 0.3):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_dim, hidden_size=hidden_dim,
                num_layers=num_layers, batch_first=True,
                dropout=dropout if num_layers > 1 else 0.,
            )
            self.bn = nn.BatchNorm1d(hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_dim, num_classes)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.bn(out[:, -1, :])
            out = self.drop(out)
            return self.fc(out)


# ------------------------------------------------------------------ #
#  Wrapper
# ------------------------------------------------------------------ #
class LSTMModel(BaseModel):
    name = "LSTM"

    def __init__(
        self,
        seq_len: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        lr: float = 1e-3,
        epochs: int = 50,
        batch_size: int = 64,
        patience: int = 8,
        num_classes: int = 2,
        device: Optional[str] = None,
    ):
        if not _HAS_TORCH:
            raise ImportError("pip install torch")
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.num_classes = num_classes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: Optional[_LSTMNet] = None
        self._fdim: int = 0

    # ---- helpers --------------------------------------------------- #
    @staticmethod
    def _make_sequences(X, y, seq_len):
        seqs, labels = [], []
        for i in range(seq_len, len(X)):
            seqs.append(X[i - seq_len: i])
            if y is not None:
                labels.append(y[i])
        seqs = np.array(seqs, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64) if y is not None else None
        return seqs, labels

    def _loader(self, Xs, ys=None, shuffle=False):
        ts = [torch.tensor(Xs)]
        if ys is not None:
            ts.append(torch.tensor(ys))
        return DataLoader(TensorDataset(*ts), batch_size=self.batch_size,
                          shuffle=shuffle)

    # ---- fit ------------------------------------------------------- #
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._fdim = X_train.shape[1]
        logger.info("Training LSTM (seq=%d, feat=%d, cls=%d, ep=%d) …",
                     self.seq_len, self._fdim, self.num_classes, self.epochs)

        Xtr, ytr = self._make_sequences(X_train, y_train, self.seq_len)
        tr_ld = self._loader(Xtr, ytr, shuffle=True)

        vl_ld, Xvs, yvs = None, None, None
        if X_val is not None:
            Xvs, yvs = self._make_sequences(X_val, y_val, self.seq_len)
            if len(Xvs) > 0:
                vl_ld = self._loader(Xvs, yvs)

        self.net = _LSTMNet(
            self._fdim, self.num_classes, self.hidden_dim,
            self.num_layers, self.dropout,
        ).to(self.device)

        crit = nn.CrossEntropyLoss()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=3
        )

        best_vl, best_st, wait = float("inf"), None, 0
        for ep in range(1, self.epochs + 1):
            self.net.train()
            eloss = 0.
            for b in tr_ld:
                xb, yb = b[0].to(self.device), b[1].to(self.device)
                opt.zero_grad()
                loss = crit(self.net(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
                opt.step()
                eloss += loss.item() * xb.size(0)
            eloss /= len(Xtr)

            vl = eloss
            if vl_ld is not None:
                self.net.eval()
                vv = 0.
                with torch.no_grad():
                    for b in vl_ld:
                        xb, yb = b[0].to(self.device), b[1].to(self.device)
                        vv += crit(self.net(xb), yb).item() * xb.size(0)
                vl = vv / len(Xvs)

            sched.step(vl)
            if ep % 5 == 0 or ep == 1:
                logger.info("  Ep %3d/%d  train=%.4f  val=%.4f", ep, self.epochs, eloss, vl)

            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("  Early stop at epoch %d", ep)
                    break

        if best_st:
            self.net.load_state_dict(best_st)
        self.net.eval()
        return self

    # ---- predict --------------------------------------------------- #
    def _raw(self, X):
        Xs, _ = self._make_sequences(X, None, self.seq_len)
        ld = self._loader(Xs)
        parts = []
        self.net.eval()
        with torch.no_grad():
            for (xb,) in ld:
                parts.append(self.net(xb.to(self.device)).cpu())
        return torch.cat(parts)

    def predict(self, X):
        return self._raw(X).argmax(1).numpy()

    def predict_proba(self, X):
        return torch.softmax(self._raw(X), 1).numpy()
