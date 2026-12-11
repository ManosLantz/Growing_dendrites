"""Train the weights of a grown network by gradient descent. The structure and every synapse's sign stay fixed.

    python scripts/finetune.py --seed 1

Reads results/networks/grown_seed1.json and writes finetuned_seed1.json next to it.
"""
import argparse
from pathlib import Path

import torch

from growing_dendrites.data import load_cifar10
from growing_dendrites.features import WaveletFeatures
from growing_dendrites.network import load_network, save_network
from growing_dendrites.torch_model import TorchDendriticNetwork
from growing_dendrites.training import EPOCHS, evaluate, finetune


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--data", default="data")
    p.add_argument("--networks", type=Path, default=Path("results/networks"))
    p.add_argument("--out", type=Path, default=None, help="default: the folder of the grown networks")
    args = p.parse_args()
    out = args.out or args.networks
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cifar10(args.data)
    features = WaveletFeatures().to(device).fit(data["train"][0])
    net, readout, _ = load_network(args.networks / f"grown_seed{args.seed}.json")
    model = TorchDendriticNetwork(net, readout).to(device)
    model.centre_readout(features.transform(data["train"][0]))

    print(f"fine-tuning seed {args.seed}, {net.n_params} parameters")
    info = finetune(model, features, data["train"], data["holdout"], args.seed, after_step=model.project_signs,
                    epochs=args.epochs)
    test = evaluate(model, features, *data["test"])
    print(f"  test accuracy {test['one_view']:.4f}, over ten views {test['ten_views']:.4f}")
    readout = model.write_back(net)
    save_network(out / f"finetuned_seed{args.seed}.json", net, readout, seed=args.seed, test=test, **info)


if __name__ == "__main__":
    main()
