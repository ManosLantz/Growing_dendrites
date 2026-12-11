"""Recompute the accuracy of every saved network on the CIFAR-10 test images.

    python scripts/evaluate.py

Takes a few minutes on a GPU and writes results/networks.json. The grown and random networks are compared before
fine-tuning, both with a least squares readout fitted on the ten views of the training images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from growing_dendrites.data import load_cifar10, one_hot
from growing_dendrites.features import WaveletFeatures
from growing_dendrites.network import load_network
from growing_dendrites.torch_model import TorchDendriticNetwork
from growing_dendrites.training import evaluate, least_squares_readout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--data", default="data")
    p.add_argument("--networks", type=Path, default=Path("results/networks"))
    p.add_argument("--out", type=Path, default=Path("results/networks.json"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cifar10(args.data)
    features = WaveletFeatures().to(device).fit(data["train"][0])
    results = {}
    for kind in ("finetuned", "grown", "random"):
        runs = []
        for seed in args.seeds:
            net, readout, _ = load_network(args.networks / f"{kind}_seed{seed}.json")
            model = TorchDendriticNetwork(net, readout).to(device)
            average = "softmax"
            if kind != "finetuned":
                readout = least_squares_readout(model, features, data["train"][0], one_hot(data["train"][1]))
                model, average = TorchDendriticNetwork(net, readout).to(device), "output"
            runs.append(dict(seed=seed, **net.counts(), test=evaluate(model, features, *data["test"], average)))
            print(kind, runs[-1], flush=True)
        mean = {k: float(np.mean([r["test"][k] for r in runs])) for k in ("one_view", "ten_views")}
        results[kind] = dict(mean=mean, runs=runs)
        print(f"{kind}: one view {mean['one_view']:.4f}, ten views {mean['ten_views']:.4f}", flush=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
