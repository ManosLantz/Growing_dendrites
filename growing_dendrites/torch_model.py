"""A grown network as a PyTorch module, to train its weights by gradient descent with the structure fixed.

Every synapse, branch bias and readout weight is trainable. The network computes exactly what
``DendriticNetwork`` computes: somata are evaluated level by level (a soma reads only shallower ones), and
inside a level the branches run from the tips of the trees towards the somata.
"""
import numpy as np
import torch
import torch.nn as nn

from growing_dendrites.network import is_soma_synapse


class TorchDendriticNetwork(nn.Module):
    """``readout`` is the least squares readout on raw soma outputs, shape (somata + 1, classes), bias last."""

    def __init__(self, net, readout):
        super().__init__()
        C, H, W = net.shape
        index = {s.uid: i for i, s in enumerate(net.somata)}
        branch_soma, parent, depth, bias = [], [], [], []
        feature, feature_branch, feature_w = [], [], []
        source, source_branch, source_w = [], [], []

        def add(d, soma, parent_branch):
            b = len(bias)
            branch_soma.append(soma); parent.append(parent_branch); depth.append(d.depth); bias.append(d.bias)
            for t, w in zip(d.synapses, d.weights):
                if is_soma_synapse(t):
                    source.append(index[t[1]]); source_branch.append(b); source_w.append(w)
                else:
                    c, y, x = t
                    feature.append(c * H * W + y * W + x); feature_branch.append(b); feature_w.append(w)
            for child in d.children:
                add(child, soma, b)

        for i, s in enumerate(net.somata):
            for d in s.dendrites:
                add(d, i, -1)

        self.n_branches, self.n_somata = len(bias), len(net.somata)
        long = lambda v: torch.tensor(v, dtype=torch.long)
        real = lambda v: torch.tensor(np.asarray(v, dtype=np.float64), dtype=torch.float32)
        for name, v in dict(feature=feature, feature_branch=feature_branch, source=source,
                            source_branch=source_branch).items():
            self.register_buffer(name, long(v))
        self.feature_w, self.source_w = nn.Parameter(real(feature_w)), nn.Parameter(real(source_w))
        self.bias = nn.Parameter(real(bias))
        self.register_buffer("feature_sign", torch.sign(self.feature_w.detach()))
        self.register_buffer("source_sign", torch.sign(self.source_w.detach()))
        self.register_buffer("sd", real([s.sd for s in net.somata]))        # scale of what other somata read

        # the readout sees (soma - centre) / scale, which conditions gradient descent without changing the function
        self.register_buffer("centre", torch.zeros(self.n_somata))
        self.register_buffer("scale", self.sd.clone())
        self.readout = nn.Linear(self.n_somata, net.n_classes)
        with torch.no_grad():
            self.readout.weight.copy_(real(readout[:-1]).T * self.scale)
            self.readout.bias.copy_(real(readout[-1]))

        # evaluation order: levels of somata, inside a level the deepest branches first
        levels = net.soma_depths()
        level = np.array([levels[s.uid] for s in net.somata])
        branch_soma, parent, depth = map(np.array, (branch_soma, parent, depth))
        self.n_steps = []
        for k, value in enumerate(np.unique(level)):
            somata = np.flatnonzero(level == value)
            branches = np.flatnonzero(np.isin(branch_soma, somata))
            self._index(f"somata_{k}", somata)
            self._index(f"incoming_{k}", np.flatnonzero(np.isin(source_branch, branches)))
            steps = np.unique(depth[branches])[::-1]
            for j, dep in enumerate(steps):
                b = branches[depth[branches] == dep]
                self._index(f"branches_{k}_{j}", b)
                self._index(f"target_{k}_{j}", branch_soma[b] if dep == 1 else parent[b])
            self.n_steps.append(len(steps))         # the last step holds the primary dendrites, depth 1

    def _index(self, name, values):
        self.register_buffer(name, torch.tensor(values, dtype=torch.long), persistent=False)

    def soma_outputs(self, X):
        """Raw output of every soma, shape (batch, somata)."""
        zeros = lambda n: X.new_zeros(len(X), n)
        inputs = zeros(self.n_branches).index_add(1, self.feature_branch, X[:, self.feature] * self.feature_w) + self.bias
        raw, z = zeros(self.n_somata), zeros(self.n_somata)
        for k, n_steps in enumerate(self.n_steps):
            into = getattr(self, f"incoming_{k}")
            if len(into):
                inputs = inputs.index_add(1, self.source_branch[into], z[:, self.source[into]] * self.source_w[into])
            for j in range(n_steps):
                branches, target = getattr(self, f"branches_{k}_{j}"), getattr(self, f"target_{k}_{j}")
                out = torch.relu(inputs[:, branches])
                if j < n_steps - 1:
                    inputs = inputs.index_add(1, target, out)
                else:
                    total = zeros(self.n_somata).index_add(1, target, out)
            somata = getattr(self, f"somata_{k}")
            out = torch.relu(total[:, somata])
            raw = raw.index_copy(1, somata, out)
            z = z.index_copy(1, somata, out / self.sd[somata])
        return raw

    def forward(self, X):
        return self.readout((self.soma_outputs(X) - self.centre) / self.scale)

    @torch.no_grad()
    def centre_readout(self, X, batch=2000):
        """Centre and scale the readout inputs with their training statistics. The outputs do not change."""
        raw = torch.cat([self.soma_outputs(x) for x in X.split(batch)])
        mean, std = raw.mean(0), raw.std(0) + 1e-6
        self.readout.bias += self.readout.weight @ ((mean - self.centre) / self.scale)
        self.readout.weight *= std / self.scale
        self.centre.copy_(mean)
        self.scale.copy_(std)

    @torch.no_grad()
    def project_signs(self):
        """Keep every synapse's sign (clip at zero), so excitatory stays excitatory and Dale's law holds."""
        self.feature_w.copy_(self.feature_sign * torch.relu(self.feature_sign * self.feature_w))
        self.source_w.copy_(self.source_sign * torch.relu(self.source_sign * self.source_w))

    @torch.no_grad()
    def write_back(self, net):
        """Copy the trained weights into ``net`` and return the readout on raw soma outputs."""
        feature_w, source_w = iter(self.feature_w.tolist()), iter(self.source_w.tolist())
        branches = [d for s in net.somata for d in s.branches()]
        for d, b in zip(branches, self.bias.tolist()):
            d.bias = b
            d.weights = [next(source_w if is_soma_synapse(t) else feature_w) for t in d.synapses]
        W = (self.readout.weight.double() / self.scale.double()).T
        b = self.readout.bias.double() - self.centre.double() @ W
        return torch.cat([W, b[None]]).cpu().numpy()
