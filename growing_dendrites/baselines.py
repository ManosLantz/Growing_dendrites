"""Linear baselines on the same wavelet features.

Dense      ridge regression on all 15,552 features, 155,530 weights.
Selected   a sparse linear readout with as many parameters as the grown network. The entries (feature, class)
           are picked one at a time by orthogonal least squares, each time the one that lowers the residual most.
"""
import heapq

import numpy as np
import torch
import torch.nn as nn

RIDGES = (1e-2, 1, 10, 100, 1e3, 1e4, 1e5)


class LinearReadout(nn.Module):
    """``support`` (same shape as W) marks the weights that exist, None means all of them."""

    def __init__(self, W, bias, support=None):
        super().__init__()
        self.W, self.bias = nn.Parameter(W.float()), nn.Parameter(bias.float())
        self.register_buffer("support", support)

    def forward(self, X):
        return X @ self.W + self.bias

    @torch.no_grad()
    def project(self):
        """Keep the removed weights at zero."""
        if self.support is not None:
            self.W.mul_(self.support)

    @property
    def n_params(self):
        return (self.W.numel() if self.support is None else int(self.support.sum())) + self.bias.numel()


def gram(X, Y, batch=2000):
    """X'X and X'Y in float64."""
    G = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64, device=X.device)
    XtY = torch.zeros(X.shape[1], Y.shape[1], dtype=torch.float64, device=X.device)
    for x, y in zip(X.split(batch), Y.split(batch)):
        x = x.double()
        G += x.T @ x
        XtY += x.T @ y
    return G, XtY


def dense_ridge(G, XtY, lam):
    """Solved on the CPU, the factorisation needs a second copy of the 2 GB Gram matrix."""
    A = G.cpu().clone()
    A.diagonal().add_(lam)
    return torch.cholesky_solve(XtY.cpu(), torch.linalg.cholesky(A)).to(G.device)


def selection_order(G, xty, n):
    """The first n features orthogonal least squares picks for one class, with the residual drop of each pick."""
    scale = G.diagonal().clone()
    remaining, corr = scale.clone(), xty.clone()
    Q = torch.empty(n, len(xty), dtype=G.dtype, device=G.device)
    free = torch.ones(len(xty), dtype=torch.bool, device=G.device)
    order, drops = [], []
    for k in range(n):
        usable = free & (remaining > 1e-10 * scale)
        drop = torch.where(usable, corr ** 2 / remaining.clamp(min=1e-300), -torch.inf)
        i = int(drop.argmax())
        if not usable[i]:
            break
        pivot = remaining[i].sqrt()
        Q[k] = (G[i] - Q[:k, i] @ Q[:k]) / pivot
        order.append(i)
        drops.append(float(drop[i]))
        free[i] = False
        corr -= Q[k] * (corr[i] / pivot)
        remaining -= Q[k] ** 2
    return order, drops


def merge_orders(orders, drops, n_entries):
    """Spend the budget over the classes, always on the largest next drop. Returns the features of each class
    and the classes whose order was too short to tell."""
    taken = [0] * len(orders)
    heap = [(-d[0], c) for c, d in enumerate(drops) if d]
    heapq.heapify(heap)
    short = set()
    for _ in range(n_entries):
        if not heap:
            break
        _, c = heapq.heappop(heap)
        taken[c] += 1
        if taken[c] < len(drops[c]):
            heapq.heappush(heap, (-drops[c][taken[c]], c))
        else:
            short.add(c)
    return [order[:n] for order, n in zip(orders, taken)], short


def select_entries(G, XtY, n_entries, lam):
    """Greedy sparse ridge readout with ``n_entries`` weights over all classes. Returns W and its support."""
    d, n_classes = XtY.shape
    diagonal = G.diagonal().clone()
    G.diagonal().add_(lam)
    try:
        length = [min(d, max(1, 2 * n_entries // n_classes))] * n_classes
        orders, drops, todo = [None] * n_classes, [None] * n_classes, set(range(n_classes))
        while todo:
            for c in todo:
                orders[c], drops[c] = selection_order(G, XtY[:, c], length[c])
            active, short = merge_orders(orders, drops, n_entries)
            todo = {c for c in short if len(orders[c]) == length[c] < d}
            for c in todo:
                length[c] = min(d, 2 * length[c])
        W, support = torch.zeros_like(XtY), torch.zeros_like(XtY, dtype=torch.float32)
        for c, features in enumerate(active):
            i = torch.tensor(features, device=G.device)
            W[i, c] = torch.linalg.solve(G[i][:, i], XtY[i, c])
            support[i, c] = 1.0
        return W, support
    finally:
        G.diagonal().copy_(diagonal)
