"""Fine-tuning by gradient descent and evaluation on one or ten views."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from growing_dendrites.features import CHUNK, N_VIEWS, view

EPOCHS, LEARNING_RATE, BATCH = 100, 0.01, 128
MOMENTUM, WEIGHT_DECAY, WARMUP_EPOCHS = 0.9, 5e-4, 5


@torch.no_grad()
def logits(model, X):
    return torch.cat([model(x) for x in X.split(CHUNK)])


def accuracy(scores, labels):
    return float((scores.argmax(1).cpu() == labels.cpu()).double().mean())


@torch.no_grad()
def evaluate(model, features, images, labels, average="softmax"):
    """Accuracy on the image itself and on its ten views. Views are combined by averaging the class
    probabilities, or the raw outputs for a model fitted by least squares (``average="output"``)."""
    device = features.mean.device
    single, total = None, 0.0
    for v in range(N_VIEWS):
        out = torch.cat([model(features(view(x.to(device), v))) for x in images.split(CHUNK)]).double()
        single = out if v == 0 else single
        total = total + (out.softmax(1) if average == "softmax" else out)
    return dict(one_view=accuracy(single, labels), ten_views=accuracy(total, labels))


def finetune(model, features, train, holdout, seed, after_step=None, epochs=EPOCHS, lr=LEARNING_RATE, log=print):
    """Cross-entropy training with SGD, one random view per image and epoch.

    The learning rate warms up over 5 epochs and then follows a cosine to zero. The weights of the epoch with the
    best hold-out accuracy are kept, the starting point included. Returns the history of the run.
    """
    images, labels = train
    device = features.mean.device
    y = labels.to(device)
    X_holdout = features.transform(holdout[0])
    optimiser = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, nesterov=True, weight_decay=WEIGHT_DECAY)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps = math.ceil(len(images) / BATCH)
    warmup, total = WARMUP_EPOCHS * steps, epochs * steps

    def rate(k):
        return lr * k / warmup if k <= warmup else lr / 2 * (1 + math.cos(math.pi * (k - warmup) / (total - warmup)))

    def snapshot():
        return {k: v.clone() for k, v in model.state_dict().items()}

    history = [dict(epoch=0, holdout=accuracy(logits(model, X_holdout), holdout[1]))]
    best, best_state = history[0], snapshot()
    start, k = time.time(), 0
    for epoch in range(1, epochs + 1):
        X = features.transform(images, torch.from_numpy(rng.integers(0, N_VIEWS, len(images))))
        loss_sum = torch.zeros((), device=device)
        for i in torch.randperm(len(images), device=device).split(BATCH):
            k += 1
            for group in optimiser.param_groups:
                group["lr"] = rate(k)
            loss = F.cross_entropy(model(X[i]), y[i])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            if after_step is not None:
                after_step()
            loss_sum += loss.detach() * len(i)
        history.append(dict(epoch=epoch, loss=float(loss_sum) / len(images),
                            holdout=accuracy(logits(model, X_holdout), holdout[1])))
        if history[-1]["holdout"] > best["holdout"]:
            best, best_state = history[-1], snapshot()
        if epoch % 10 == 0 or epoch == epochs:
            log(f"  epoch {epoch:3d}  loss {history[-1]['loss']:.3f}  hold-out {history[-1]['holdout']:.4f}  "
                f"best {best['holdout']:.4f} at {best['epoch']}  {(time.time() - start) / 60:.1f} min")
    model.load_state_dict(best_state)
    return dict(best_epoch=best["epoch"], holdout=best["holdout"], history=history)


@torch.no_grad()
def least_squares_readout(model, features, images, targets, lam=1e-2):
    """Ridge readout of a ``TorchDendriticNetwork`` fitted on all ten views of the images, (somata + 1, classes)."""
    device = features.mean.device
    n = model.n_somata + 1
    G = torch.zeros(n, n, dtype=torch.float64, device=device)
    HtY = torch.zeros(n, targets.shape[1], dtype=torch.float64, device=device)
    targets = torch.as_tensor(targets, dtype=torch.float64, device=device)
    for v in range(N_VIEWS):
        for x, y in zip(images.split(CHUNK), targets.split(CHUNK)):
            H = model.soma_outputs(features(view(x.to(device), v))).double()
            H = torch.cat([H, H.new_ones(len(H), 1)], 1)
            G += H.T @ H
            HtY += H.T @ y
    return torch.linalg.solve(G + lam * torch.eye(n, dtype=G.dtype, device=device), HtY).cpu().numpy()
