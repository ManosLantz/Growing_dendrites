"""Grow a network from 10 random somata, then build its random wiring control.

    python scripts/grow.py --seed 1

The control repeats the same sequence of moves but takes a random candidate every time, so it ends with about the
same number of somata, dendrites and synapses. About 25 minutes on a laptop CPU for both.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")      # more threads are slower on these small systems

import numpy as np
import torch

from growing_dendrites.data import load_cifar10, one_hot
from growing_dendrites.features import SHAPE, WaveletFeatures
from growing_dendrites.growth import Grower
from growing_dendrites.network import DendriticNetwork, save_network


# The control takes a normal greedy step when a move has nowhere to go. It draws this many candidates there, the
# setting of the published runs.
CONTROL_CANDIDATES = dict(synapse=20, dendrite=10, soma=10, branch=10)


def grow(X, Y, seed, steps, moves=None):
    """Greedy growth for ``steps`` steps, or the random control that replays ``moves``."""
    net = DendriticNetwork(SHAPE, np.random.default_rng(seed))
    for _ in range(10):
        net.add_soma()
    grower = Grower(net, X, Y, candidates=CONTROL_CANDIDATES if moves else None)
    start = time.time()
    for t in range(steps):
        grower.step(*((moves[t], True) if moves else ()))
        if (t + 1) % 500 == 0 or t + 1 == steps:
            print(f"  step {t + 1}  residual {grower.rss:.1f}  {net.counts()}  {time.time() - start:.0f} s", flush=True)
    return grower


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, default=Path("results/networks"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cifar10(args.data)
    features = WaveletFeatures().to(device).fit(data["train"][0])
    # column-major, because a branch reads a few features of every image
    X = np.asfortranarray(features.transform(data["train"][0]).cpu().numpy())
    X_test = features.transform(data["test"][0]).cpu().numpy()
    Y = one_hot(data["train"][1])
    del features
    torch.cuda.empty_cache()

    moves = None
    for name, seed in (("grown", args.seed), ("random", args.seed + 100)):
        print(f"{name} network, seed {args.seed}")
        g = grow(X, Y, seed, args.steps, moves)
        acc = g.accuracy(X_test, data["test"][1].numpy())
        print(f"  test accuracy {acc:.4f} with {g.net.n_params} parameters")
        save_network(args.out / f"{name}_seed{args.seed}.json", g.net, g.W, seed=args.seed, test_accuracy=acc,
                     counts=g.net.counts(), moves=[m["kind"] for m in g.log])
        moves = [m["kind"] for m in g.log]


if __name__ == "__main__":
    main()
