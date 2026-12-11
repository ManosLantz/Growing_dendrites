"""A dendritic network on a feature map of shape (C, H, W).

Vocabulary
----------
soma      a neuron. It sits at a pixel (y, x) of the map and owns a few dendrite trees.
dendrite  one branch of a tree: a handful of synapses, a bias and a ReLU. Its output flows to its
          parent branch, or to the soma if it is a primary (depth 1) dendrite.
synapse   one weighted input of a branch. Either a single feature ``(c, y, x)`` from the branch's
          3x3 patch, or ``("s", uid)``, the output of an earlier soma that lies in that patch.

Forward pass, somata in creation order
    branch(x) = relu(sum_features w x + sum_somata w z + bias + sum_children branch(x))
    soma(x)   = relu(sum_primaries branch(x))
    z(x)      = soma(x) / sd                      what other somata read; sd is fixed on training data
    scores    = [soma_1(x), ..., soma_n(x), 1] @ W

Wiring rules
    laminar     every soma has a layer, fixed at birth, and reads only somata of the layer below.
                Layer 1 reads only the feature map. The number of layers is not set by hand.
    Dale's law  a soma is excitatory or inhibitory, and all its outgoing synapses carry that sign.
"""
import json
from dataclasses import dataclass, field

import numpy as np

PATCH_RADIUS = 1        # a branch reads a 3x3 patch and sits within one pixel of its parent
BIAS_SCALE = 0.1


@dataclass(frozen=True)
class Limits:
    """How large a tree may get."""

    max_synapses: int = 12      # per branch
    max_children: int = 3       # per branch
    max_primaries: int = 5      # per soma
    max_depth: int = 3          # levels of branches


@dataclass
class Dendrite:
    loc: tuple
    synapses: list
    weights: list
    bias: float
    depth: int = 1
    children: list = field(default_factory=list)

    def __len__(self):
        return len(self.synapses)

    def subtree(self):
        """This branch and everything above it, parents before children."""
        return [self] + [n for child in self.children for n in child.subtree()]


@dataclass
class Soma:
    uid: int
    loc: tuple
    layer: int = 1
    sign: int = 1               # +1 excitatory, -1 inhibitory
    sd: float = 1.0             # output standard deviation on the training set
    dendrites: list = field(default_factory=list)

    def branches(self):
        return [n for d in self.dendrites for n in d.subtree()]

    def inputs(self):
        """uids of the somata this soma reads."""
        return {s[1] for n in self.branches() for s in n.synapses if is_soma_synapse(s)}


def is_soma_synapse(synapse):
    return synapse[0] == "s"


class DendriticNetwork:
    """The structure, its forward pass and the random edits the grower chooses from."""

    def __init__(self, shape, rng, n_classes=10, limits=Limits(), inhibitory_fraction=0.2):
        self.shape = tuple(shape)
        self.rng = rng
        self.n_classes = n_classes
        self.limits = limits
        self.inhibitory_fraction = inhibitory_fraction
        self.somata = []
        self._next_uid = 0

    # ---------------------------------------------------------------- size
    @property
    def n_params(self):
        """Synaptic weights, branch biases and readout weights (the class intercepts are not counted)."""
        branches = [n for s in self.somata for n in s.branches()]
        return sum(len(n) for n in branches) + len(branches) + self.n_classes * len(self.somata)

    def soma_depths(self):
        """uid -> 1 + the longest chain of somata below it."""
        depth = {}
        for s in self.somata:                   # creation order: the inputs already have a depth
            depth[s.uid] = 1 + max((depth[u] for u in s.inputs()), default=0)
        return depth

    def counts(self):
        branches = [n for s in self.somata for n in s.branches()]
        synapses = [t for n in branches for t in n.synapses]
        return dict(
            params=self.n_params,
            somata=len(self.somata),
            dendrites=len(branches),
            synapses=len(synapses),
            soma_to_soma=sum(is_soma_synapse(t) for t in synapses),
            layers=max(self.soma_depths().values(), default=0),
        )

    def readers(self):
        """uid -> uids of the somata that read it."""
        out = {}
        for s in self.somata:
            for u in s.inputs():
                out.setdefault(u, set()).add(s.uid)
        return out

    def downstream(self, uid, readers):
        """Every soma whose output depends on soma ``uid``."""
        out, stack = set(), [uid]
        while stack:
            for v in readers.get(stack.pop(), ()):
                if v not in out:
                    out.add(v)
                    stack.append(v)
        return out

    # ---------------------------------------------------------------- what may connect where
    def _patch(self, loc):
        _, H, W = self.shape
        (y, x), r = loc, PATCH_RADIUS
        return [(i, j) for i in range(max(0, y - r), min(H, y + r + 1))
                for j in range(max(0, x - r), min(W, x + r + 1))]

    def free_features(self, dendrite):
        """Features of the branch's patch that it does not read yet."""
        have = set(dendrite.synapses)
        return [(c, y, x) for y, x in self._patch(dendrite.loc) for c in range(self.shape[0])
                if (c, y, x) not in have]

    def free_somata(self, dendrite, soma_uid):
        """Earlier somata in the branch's patch, one layer below, that it does not read yet."""
        have = {t[1] for t in dendrite.synapses if is_soma_synapse(t)}
        layer = next(s.layer for s in self.somata if s.uid == soma_uid)
        (y, x), r = dendrite.loc, PATCH_RADIUS
        return [s.uid for s in self.somata
                if s.uid < soma_uid and s.uid not in have and s.layer == layer - 1
                and abs(s.loc[0] - y) <= r and abs(s.loc[1] - x) <= r]

    def has_room(self, dendrite):
        return len(dendrite) < self.limits.max_synapses

    def can_branch(self, dendrite):
        return dendrite.depth < self.limits.max_depth and len(dendrite.children) < self.limits.max_children

    # ---------------------------------------------------------------- random new parts
    def _weight(self, fan_in):
        return float(self.rng.normal(0.0, 1 / np.sqrt(fan_in)))

    def _soma_weight(self, uid, weight):
        """Dale's law: the presynaptic soma sets the sign."""
        return next(s.sign for s in self.somata if s.uid == uid) * abs(weight)

    def new_dendrite(self, parent_loc, depth, n_synapses, soma_uid=None, soma_fraction=0.0):
        """A random branch next to its parent, with part of its synapses on earlier somata if asked."""
        spots = self._patch(parent_loc)
        d = Dendrite(loc=spots[self.rng.integers(len(spots))], synapses=[], weights=[],
                     bias=float(self.rng.normal(0, BIAS_SCALE)), depth=depth)
        k = min(n_synapses, self.limits.max_synapses)
        n_soma = 0
        if soma_fraction > 0:
            pool = self.free_somata(d, soma_uid)
            n_soma = min(len(pool), int(round(soma_fraction * k)))
            if n_soma:
                d.synapses += [("s", pool[p]) for p in self.rng.choice(len(pool), n_soma, replace=False)]
        pool = self.free_features(d)
        picks = self.rng.choice(len(pool), min(k - n_soma, len(pool)), replace=False)
        d.synapses += [pool[p] for p in picks]
        weights = self.rng.normal(0.0, 1 / np.sqrt(max(len(d), 1)), len(d))
        d.weights = [self._soma_weight(t[1], w) if is_soma_synapse(t) else w
                     for t, w in zip(d.synapses, weights)]
        return d

    def add_soma(self, n_dendrites=2, n_synapses=4, soma_fraction=0.0):
        """Append a random soma. With ``soma_fraction`` > 0 it goes one layer above a nearby soma."""
        _, H, W = self.shape
        s = Soma(uid=self._next_uid, loc=(int(self.rng.integers(H)), int(self.rng.integers(W))))
        self._next_uid += 1
        s.sign = -1 if self.rng.random() < self.inhibitory_fraction else 1
        if soma_fraction > 0:
            r = 2 * PATCH_RADIUS
            near = sorted({t.layer for t in self.somata
                           if abs(t.loc[0] - s.loc[0]) <= r and abs(t.loc[1] - s.loc[1]) <= r})
            if near:
                s.layer = near[self.rng.integers(len(near))] + 1
        self.somata.append(s)
        for _ in range(n_dendrites):
            s.dendrites.append(self.new_dendrite(s.loc, 1, n_synapses, s.uid, soma_fraction))
        return s

    def new_feature_synapse(self, dendrite):
        """(synapse, weight) for a random free feature."""
        pool = self.free_features(dendrite)
        return pool[self.rng.integers(len(pool))], self._weight(len(dendrite) + 1)

    def new_soma_synapse(self, soma, dendrite):
        """(synapse, weight) for a random free soma of the layer below."""
        pool = self.free_somata(dendrite, soma.uid)
        uid = pool[self.rng.integers(len(pool))]
        return ("s", uid), self._soma_weight(uid, self._weight(len(dendrite) + 1))

    # ---------------------------------------------------------------- forward
    def column(self, X, synapse, Z):
        """Values of one presynaptic input for every image. X is (N, C*H*W), Z maps uid -> soma output."""
        if is_soma_synapse(synapse):
            return Z[synapse[1]]
        c, y, x = synapse
        _, H, W = self.shape
        return X[:, c * H * W + y * W + x]

    def synaptic_input(self, X, dendrite, Z):
        """Bias plus weighted synapses, without the children."""
        _, H, W = self.shape
        pre = np.full(len(X), dendrite.bias)
        feats = [k for k, t in enumerate(dendrite.synapses) if not is_soma_synapse(t)]
        if feats:
            idx = [c * H * W + y * W + x for c, y, x in (dendrite.synapses[k] for k in feats)]
            pre = pre + X[:, idx] @ np.asarray([dendrite.weights[k] for k in feats])
        for t, w in zip(dendrite.synapses, dendrite.weights):
            if is_soma_synapse(t):
                pre = pre + w * Z[t[1]]
        return pre

    def dendrite_output(self, X, dendrite, Z):
        pre = self.synaptic_input(X, dendrite, Z)
        for child in dendrite.children:
            pre = pre + self.dendrite_output(X, child, Z)
        return np.maximum(pre, 0.0)

    def soma_output(self, X, soma, Z):
        return np.maximum(sum(self.dendrite_output(X, d, Z) for d in soma.dendrites), 0.0)

    def design_matrix(self, X, fit=False):
        """[soma_1 ... soma_n, 1], the matrix the linear readout multiplies. ``fit`` re-estimates every
        soma's output scale and belongs on training data only."""
        Z, columns = {}, []
        for s in self.somata:
            out = self.soma_output(X, s, Z)
            if fit:
                s.sd = float(out.std()) + 1e-6
            Z[s.uid] = out / s.sd
            columns.append(out)
        return np.stack(columns + [np.ones(len(X))], 1)

    # ---------------------------------------------------------------- saving
    def to_dict(self):
        def dendrite(d):
            return dict(loc=list(d.loc), synapses=[list(t) for t in d.synapses], weights=[float(w) for w in d.weights],
                        bias=d.bias, depth=d.depth, children=[dendrite(c) for c in d.children])
        return dict(
            shape=list(self.shape), n_classes=self.n_classes, next_uid=self._next_uid,
            inhibitory_fraction=self.inhibitory_fraction, limits=vars(self.limits),
            somata=[dict(uid=s.uid, loc=list(s.loc), layer=s.layer, sign=s.sign, sd=s.sd,
                         dendrites=[dendrite(d) for d in s.dendrites]) for s in self.somata])

    @classmethod
    def from_dict(cls, data, rng=None):
        def dendrite(d):
            return Dendrite(loc=tuple(d["loc"]), synapses=[tuple(t) for t in d["synapses"]], weights=list(d["weights"]),
                            bias=d["bias"], depth=d["depth"], children=[dendrite(c) for c in d["children"]])
        net = cls(data["shape"], rng or np.random.default_rng(0), data["n_classes"], Limits(**data["limits"]),
                  data["inhibitory_fraction"])
        net.somata = [Soma(uid=s["uid"], loc=tuple(s["loc"]), layer=s["layer"], sign=s["sign"], sd=s["sd"],
                           dendrites=[dendrite(d) for d in s["dendrites"]]) for s in data["somata"]]
        net._next_uid = data["next_uid"]
        return net


def save_network(path, net, readout, **info):
    """One JSON file with the structure, the weights, the readout (somata + 1, classes) and any extra facts."""
    with open(path, "w") as f:
        json.dump(dict(info, network=net.to_dict(), readout=np.asarray(readout).tolist()), f, separators=(",", ":"))


def load_network(path):
    """(network, readout, everything else in the file)"""
    with open(path) as f:
        data = json.load(f)
    return DendriticNetwork.from_dict(data.pop("network")), np.array(data.pop("readout")), data
