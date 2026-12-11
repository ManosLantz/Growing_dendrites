"""The two linear baselines: dense ridge regression and a sparse readout with the grown network's budget.

    python scripts/baselines.py

Both choose their ridge strength on the hold-out images. Both are then trained with exactly the recipe of the grown
network (cross-entropy, random views, same schedule) and keep the epoch with the best hold-out accuracy, which
may be the starting point. Needs a GPU with about 5 GB of memory. Writes results/baselines.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from growing_dendrites.baselines import RIDGES, LinearReadout, dense_ridge, gram, select_entries
from growing_dendrites.data import N_CLASSES, load_cifar10, one_hot
from growing_dendrites.features import WaveletFeatures
from growing_dendrites.training import EPOCHS, accuracy, evaluate, finetune, logits

BUDGET = 9935       # mean size of the three grown networks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--models", nargs="+", default=["dense", "selected"], choices=["dense", "selected"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, default=Path("results/baselines.json"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cifar10(args.data)
    features = WaveletFeatures().to(device).fit(data["train"][0])
    Y = torch.tensor(one_hot(data["train"][1]), device=device)
    mean = Y.mean(0)                                    # the intercept, since the features have mean zero
    G, XtY = gram(features.transform(data["train"][0]), Y - mean)
    X_holdout = features.transform(data["holdout"][0])

    start = {}
    for name in args.models:
        best = (-1.0,)
        for lam in RIDGES:
            if name == "dense":
                W, support = dense_ridge(G, XtY, lam), None
            else:
                W, support = select_entries(G, XtY, BUDGET - N_CLASSES, lam)
            acc = accuracy(logits(LinearReadout(W, mean, support), X_holdout), data["holdout"][1])
            print(f"{name}: ridge {lam:g}, hold-out {acc:.4f}", flush=True)
            if acc > best[0]:
                best = (acc, lam, W, support)
        start[name] = best[1:]
    del G, XtY, X_holdout
    torch.cuda.empty_cache()

    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name, (lam, W, support) in start.items():
        model = LinearReadout(W, mean, support).to(device)
        ridge = evaluate(model, features, *data["test"], average="output")
        print(f"{name}: {model.n_params} parameters, ridge {lam:g}, test {ridge}", flush=True)
        runs = []
        for seed in args.seeds:
            model = LinearReadout(W, mean, support).to(device)
            info = finetune(model, features, data["train"], data["holdout"], seed, after_step=model.project,
                            epochs=args.epochs)
            test = evaluate(model, features, *data["test"])
            print(f"{name}: seed {seed}, best epoch {info['best_epoch']}, test {test}", flush=True)
            runs.append(dict(seed=seed, best_epoch=info["best_epoch"], holdout=info["holdout"], test=test))
        results[name] = dict(
            params=model.n_params, ridge=lam, least_squares=ridge, trained=runs,
            mean={k: float(np.mean([r["test"][k] for r in runs])) for k in ("one_view", "ten_views")})
    args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
