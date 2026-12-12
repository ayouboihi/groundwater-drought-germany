"""Global LSTM for weekly groundwater levels (one model for all wells)."""
import numpy as np
import torch
from torch import nn

SEQ_LEN = 52   # one year of weekly forcing


class GWLSTM(nn.Module):
    """Sequence of weekly forcings -> standardized groundwater level at the last week.

    Static site attributes (hydrogeology, depth, recharge, ...) are joined to the LSTM state,
    so the same network can serve wells in very different aquifers.
    """

    def __init__(self, n_dyn: int, n_static: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn, hidden, batch_first=True)
        self.static = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 32, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, xd, xs):
        h, _ = self.lstm(xd)
        return self.head(torch.cat([h[:, -1], self.static(xs)], 1)).squeeze(1)


def windows(X: torch.Tensor, wells: np.ndarray, ends: np.ndarray, L: int = SEQ_LEN) -> torch.Tensor:
    """Gather (batch, L, F) windows that end at week `ends` for the given wells."""
    offs = torch.arange(-L + 1, 1)
    t = torch.as_tensor(ends)[:, None] + offs
    return X[torch.as_tensor(wells)[:, None], t]


def nse(obs: np.ndarray, sim: np.ndarray, ref_mean: float) -> float:
    """Nash-Sutcliffe efficiency with a historical reference mean (as in the GEMS-GER benchmark)."""
    return 1 - np.sum((sim - obs) ** 2) / np.sum((obs - ref_mean) ** 2)
