"""Draw the two figures of the README from the files in results/.

    python scripts/figures.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from growing_dendrites.network import is_soma_synapse, load_network

BLUE, RED, INK, MUTED, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "savefig.facecolor": "white"})


def colour(sign):
    return BLUE if sign > 0 else RED


def soma_positions(net):
    """x from 0 to 1 inside each layer, ordered so that a soma sits near the somata it reads."""
    layers = {}
    for s in net.somata:
        layers.setdefault(s.layer, []).append(s)
    pos = {}
    for layer in sorted(layers):
        def key(s):
            xs = [pos[u][0] for u in s.inputs()]
            return np.mean(xs) if xs else (s.loc[1] * 8 + s.loc[0]) / 63
        row = sorted(layers[layer], key=key)
        half = 0.5 * min(1.0, len(row) / 45)            # short layers are drawn narrower
        for x, s in zip(np.linspace(0.5 - half, 0.5 + half, len(row)) if len(row) > 1 else [0.5], row):
            pos[s.uid] = (x, layer)
    return pos


def draw_network(ax, net):
    pos, somata = soma_positions(net), {s.uid: s for s in net.somata}
    for sign in (1, -1):
        lines = [[pos[t[1]], pos[s.uid]] for s in net.somata for d in s.branches() for t in d.synapses
                 if is_soma_synapse(t) and somata[t[1]].sign == sign]
        ax.add_collection(LineCollection(lines, colors=colour(sign), linewidths=0.5, alpha=0.4, zorder=1))
        xy = np.array([pos[s.uid] for s in net.somata if s.sign == sign])
        ax.scatter(*xy.T, s=20, color=colour(sign), edgecolor="white", linewidth=0.6, zorder=2)
    top = max(y for _, y in pos.values())
    ax.axhspan(-0.22, 0.22, color="#efefef", zorder=0)
    ax.text(0.5, 0, "fixed wavelet features, 243 channels on an 8 x 8 grid", ha="center", va="center", color=MUTED, fontsize=9)
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.4, top + 0.5), yticks=range(1, top + 1), xticks=[], ylabel="layer")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def draw_neuron(ax, net, soma):
    """The dendrite trees of one soma, opened upwards. Every dot is a synapse."""
    ends = []

    def width(d):
        return max(1.0, sum(width(c) for c in d.children))

    def branch(d, x0, y0, left):
        w = width(d)
        x, y = left + w / 2, d.depth
        ax.plot([x0, x], [y0, y], color=INK, lw=2.4 - 0.6 * d.depth, solid_capstyle="round", zorder=2)
        # synapses sit along the last part of their branch, on alternating sides
        n = len(d)
        for k, (t, weight) in enumerate(zip(d.synapses, d.weights)):
            f = 1 - 0.72 * k / max(n - 1, 1)
            px, py = x0 + (x - x0) * f, y0 + (y - y0) * f
            side = 0.11 if k % 2 else -0.11
            ends.append((px + side, py, weight > 0, is_soma_synapse(t)))
            ax.plot([px, px + side], [py, py], color=GRID, lw=0.8, zorder=1)
        for c in d.children:
            branch(c, x, y, left)
            left += width(c)

    left = 0.0
    total = sum(width(d) for d in soma.dendrites)
    for d in soma.dendrites:
        branch(d, total / 2, 0, left)
        left += width(d)
    for positive in (True, False):
        for from_soma, face in ((False, colour(1 if positive else -1)), (True, "white")):
            xy = np.array([(x, y) for x, y, p, f in ends if p == positive and f == from_soma])
            if len(xy):
                ax.scatter(*xy.T, s=16, facecolor=face, edgecolor=colour(1 if positive else -1), linewidth=1.1, zorder=3)
    ax.scatter([total / 2], [0], s=230, color=colour(soma.sign), edgecolor="white", linewidth=1.5, zorder=4)
    ax.set(xlim=(-0.2, total + 0.2), ylim=(-0.4, 3.3), xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def network_figure(net, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1.75, 1], gridspec_kw=dict(wspace=0.06))
    c = net.counts()
    draw_network(a, net)
    a.set_title(f"The whole network after growth: {c['somata']} neurons, {c['layers']} layers", loc="left", fontsize=11)
    # an example that reads other neurons and has a tree three levels deep
    deep = [s for s in net.somata if max(d.depth for d in s.branches()) == net.limits.max_depth] or net.somata
    soma = max(deep, key=lambda s: (len(s.inputs()), len(s.branches())))
    draw_neuron(b, net, soma)
    b.set_title("One of its neurons", loc="left", fontsize=11)
    dot = lambda label, **k: Line2D([], [], ls="", marker="o", label=label, **k)
    fig.legend(handles=[dot("excitatory", color=BLUE, ms=6), dot("inhibitory", color=RED, ms=6),
                        dot("synapse from a wavelet feature", color=MUTED, ms=5),
                        dot("synapse from another neuron", mfc="white", mec=MUTED, ms=5)],
               loc="lower center", ncols=4, frameon=False, fontsize=9, labelcolor=MUTED, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.09)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def accuracy_figure(networks, baselines, path):
    """Test accuracy, mean of three seeds. Left: the trained models. Right: the wiring control."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 2.4), width_ratios=[1.75, 1], gridspec_kw=dict(wspace=0.42))

    def bars(ax, rows, title):
        for y, (label, value, main) in enumerate(reversed(rows)):
            ax.barh(y, value, height=0.52, color=BLUE if main else "#b9b9b9")
            ax.text(value + 0.8, y, f"{value:.1f}%", va="center", color=INK)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in reversed(rows)], xlim=(0, 86), xticks=[])
        ax.set_title(title, loc="left", fontsize=11)
        ax.tick_params(length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)

    pct = lambda r, k: 100 * r["mean"][k]
    bars(a, [("Grown dendritic network, 9.9k", pct(networks["finetuned"], "ten_views"), True),
             ("Selected features, linear, 9.9k", pct(baselines["selected"], "ten_views"), False),
             ("All features, linear, 155k", pct(baselines["dense"], "ten_views"), False)],
         "Test accuracy on CIFAR-10, ten views")
    bars(b, [("Grown wiring", pct(networks["grown"], "one_view"), True),
             ("Random wiring", pct(networks["random"], "one_view"), False)],
         "Before fine-tuning, one view")
    fig.subplots_adjust(left=0.2, right=0.99, top=0.86, bottom=0.03)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    net, _, _ = load_network(args.results / "networks" / "grown_seed1.json")
    network_figure(net, args.out / "network.png")
    read = lambda name: json.loads((args.results / name).read_text())
    if (args.results / "networks.json").exists() and (args.results / "baselines.json").exists():
        accuracy_figure(read("networks.json"), read("baselines.json"), args.out / "accuracy.png")


if __name__ == "__main__":
    main()
