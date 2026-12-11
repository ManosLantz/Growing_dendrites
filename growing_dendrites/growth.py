"""Greedy structure growth driven by least squares alone.

Synaptic weights are random and fixed while the network grows. The readout always solves

    W = argmin ||H W - Y||^2 + lam ||W||^2        H = [soma outputs, 1], Y = one-hot labels

so the value of a structural edit is the exact drop of that residual. Each step draws random candidates of
every move, scores all of them and keeps the one with the largest drop per parameter it costs.

    move        what it adds                                            parameters
    synapse     one feature synapse on a branch with room               1
    lateral     one synapse from an earlier soma                        1
    dendrite    a primary dendrite with 4 synapses                      5
    branch      a child branch with 4 synapses                          5
    soma        a soma with two dendrites, reading the feature map      20
    deep_soma   the same, half of its synapses on earlier somata        20

Two things make this affordable.
    Gram updates    an edit changes k columns of H, so H'H and H'Y are updated instead of rebuilt and only a
                    small linear system is solved.
    cached branches a candidate re-evaluates only the branches between the edit and the soma, then only the
                    somata downstream of it.
"""
import numpy as np

from growing_dendrites.network import is_soma_synapse

CANDIDATES = dict(synapse=15, dendrite=8, soma=8, branch=8, lateral=15, deep_soma=8)
N_DENDRITES, N_SYNAPSES = 2, 4      # a new soma has 2 dendrites, a new dendrite has 4 synapses
DEEP_FRACTION = 0.5                 # share of a deep soma's synapses that come from earlier somata


def ridge_fit(H, Y, lam):
    """Ridge regression. Returns the weights and the residual sum of squares."""
    W = np.linalg.solve(H.T @ H + lam * np.eye(H.shape[1]), H.T @ Y)
    return W, float(((H @ W - Y) ** 2).sum())


def residual_after(H, Y, G, HtY, lam, changes, new_column=None):
    """Residual sum of squares of the ridge readout after an edit, without touching H.

    ``G`` and ``HtY`` are H'H and H'Y. ``changes`` maps a column index to its new values and
    ``new_column`` is an optional extra column.
    """
    Gn, HtYn = G.copy(), HtY.copy()
    J = C = None
    if changes:
        J = np.fromiter(changes.keys(), int)
        C = np.stack([changes[j] for j in J], 1)
        B = H.T @ C
        B[J, :] = C.T @ C
        Gn[:, J] = B
        Gn[J, :] = B.T
        HtYn[J] = C.T @ Y
    if new_column is not None:
        g = H.T @ new_column
        if J is not None:
            g[J] = C.T @ new_column
        Gn = np.block([[Gn, g[:, None]], [g[None, :], np.array([[new_column @ new_column]])]])
        HtYn = np.vstack([HtYn, (new_column @ Y)[None]])
    W = np.linalg.solve(Gn + lam * np.eye(len(Gn)), HtYn)
    return float((Y ** 2).sum() - 2 * (W * HtYn).sum() + (W * (Gn @ W)).sum())


class BranchCache:
    """What every branch computes on the training set, so an edit is evaluated along its path only.

    pre[uid][id(branch)]  input of the branch before its ReLU, children included
    base[uid]             sum of the soma's primary dendrites
    """

    def __init__(self, net, X):
        self.net, self.X = net, X
        self.pre, self.base = {}, {}

    def _fill_dendrite(self, d, Z, pre):
        p = self.net.synaptic_input(self.X, d, Z)
        for child in d.children:
            p = p + np.maximum(self._fill_dendrite(child, Z, pre), 0.0)
        pre[id(d)] = p
        return p

    def fill(self, soma, Z):
        """Recompute everything of one soma and return its output."""
        pre = {}
        self.base[soma.uid] = sum(np.maximum(self._fill_dendrite(d, Z, pre), 0.0) for d in soma.dendrites)
        self.pre[soma.uid] = pre
        return np.maximum(self.base[soma.uid], 0.0)

    def _propagate(self, d, pre, deltas):
        """New output of a branch when ``deltas`` (id(branch) -> added input) hit its subtree, or None."""
        delta = deltas.get(id(d))
        for child in d.children:
            out = self._propagate(child, pre, deltas)
            if out is not None:
                diff = out - np.maximum(pre[id(child)], 0.0)
                delta = diff if delta is None else delta + diff
        return None if delta is None else np.maximum(pre[id(d)] + delta, 0.0)

    def edited_output(self, soma, deltas=None, new_primary=None):
        """Soma output if some branches received extra input, or if a primary dendrite was added."""
        pre, base = self.pre[soma.uid], self.base[soma.uid]
        if deltas:
            for d in soma.dendrites:
                out = self._propagate(d, pre, deltas)
                if out is not None:
                    base = base + (out - np.maximum(pre[id(d)], 0.0))
        if new_primary is not None:
            base = base + new_primary
        return np.maximum(base, 0.0)


class Grower:
    """Grows ``net`` in place on training features X (N, C*H*W) and one-hot targets Y (N, K).

    X should be column-major (``order="F"``): a branch reads a few columns for every image.
    """

    def __init__(self, net, X, Y, lam=1e-2, candidates=None):
        self.net, self.X, self.Y, self.lam = net, X, np.asarray(Y, dtype=np.float64), lam
        self.rng = net.rng
        self.candidates = dict(CANDIDATES, **(candidates or {}))
        self.cache = BranchCache(net, X)
        self.Z, columns = {}, []
        for s in net.somata:
            columns.append(self._rescale(s, self.cache.fill(s, self.Z)))
        self.H = np.stack(columns + [np.ones(len(X))], 1)
        self.W, self.rss = ridge_fit(self.H, self.Y, lam)
        self.log = []

    # ---------------------------------------------------------------- one candidate edit
    def _propose(self, kind):
        """Draw one random edit without keeping it. None if the draw has nowhere to go."""
        net, rng = self.net, self.rng
        if kind in ("soma", "deep_soma"):
            s = net.add_soma(N_DENDRITES, N_SYNAPSES, DEEP_FRACTION if kind == "deep_soma" else 0.0)
            net.somata.pop()
            return None if kind == "deep_soma" and not s.inputs() else dict(kind=kind, new=s)

        i = int(rng.integers(len(net.somata)))
        s = net.somata[i]
        if kind == "dendrite":
            if len(s.dendrites) >= net.limits.max_primaries:
                return None
            return dict(kind=kind, soma=i, new=net.new_dendrite(s.loc, 1, N_SYNAPSES))

        fits = dict(branch=net.can_branch,
                    synapse=lambda d: net.has_room(d) and net.free_features(d),
                    lateral=lambda d: net.has_room(d) and net.free_somata(d, s.uid))[kind]
        targets = [d for d in s.branches() if fits(d)]
        if not targets:
            return None
        d = targets[rng.integers(len(targets))]
        if kind == "branch":
            new = net.new_dendrite(d.loc, d.depth + 1, N_SYNAPSES)
        elif kind == "synapse":
            new = net.new_feature_synapse(d)
        else:
            new = net.new_soma_synapse(s, d)
        return dict(kind=kind, soma=i, at=d, new=new)

    def _candidates(self, kind, n, both_signs):
        """Random edits of one kind. A new feature synapse is tried with both signs, so the grower picks
        excitation or inhibition. Synapses from somata have no choice, Dale's law fixes their sign."""
        for _ in range(n):
            edit = self._propose(kind)
            if edit is None:
                continue
            yield edit
            if both_signs and kind == "synapse":
                synapse, w = edit["new"]
                yield dict(edit, new=(synapse, -w))

    def _edited_column(self, edit):
        """Output of the soma an edit creates or changes."""
        net, kind, new = self.net, edit["kind"], edit["new"]
        if kind in ("soma", "deep_soma"):
            return net.soma_output(self.X, new, self.Z)
        s = net.somata[edit["soma"]]
        if kind == "dendrite":
            return self.cache.edited_output(s, new_primary=net.dendrite_output(self.X, new, self.Z))
        if kind == "branch":
            added = net.dendrite_output(self.X, new, self.Z)
        else:
            synapse, w = new
            added = w * net.column(self.X, synapse, self.Z)
        return self.cache.edited_output(s, {id(edit["at"]): added})

    def _cascade(self, i, column, readers):
        """Soma i changes, so everything downstream changes too. Returns {soma index: new output}."""
        net = self.net
        changes = {i: column}
        uid = net.somata[i].uid
        downstream = net.downstream(uid, readers)
        if not downstream:
            return changes
        dz = {uid: column / _scale(column) - self.Z[uid]}
        for k, s in enumerate(net.somata):              # creation order: inputs are updated before readers
            if s.uid not in downstream:
                continue
            deltas = {}
            for d in s.branches():
                for w, t in zip(d.weights, d.synapses):
                    if is_soma_synapse(t) and t[1] in dz:
                        v = w * dz[t[1]]
                        deltas[id(d)] = v if id(d) not in deltas else deltas[id(d)] + v
            out = self.cache.edited_output(s, deltas)
            changes[k] = out
            dz[s.uid] = out / _scale(out) - self.Z[s.uid]
        return changes

    def cost(self, kind):
        """Parameters an edit adds."""
        if kind in ("synapse", "lateral"):
            return 1
        if kind in ("dendrite", "branch"):
            return N_SYNAPSES + 1
        return N_DENDRITES * (N_SYNAPSES + 1) + self.net.n_classes

    # ---------------------------------------------------------------- one growth step
    def _best(self, kinds, random_choice):
        """The candidate with the largest residual drop per parameter over ``kinds``."""
        G, HtY = self.H.T @ self.H, self.H.T @ self.Y
        readers = self.net.readers()
        best = None
        for _ in range(5):                              # a rare draw has no valid candidate: draw again
            for kind in kinds:
                n = 1 if random_choice else self.candidates[kind]
                for edit in self._candidates(kind, n, both_signs=not random_choice):
                    column = self._edited_column(edit)
                    new_soma = kind in ("soma", "deep_soma")
                    changes = {} if new_soma else self._cascade(edit["soma"], column, readers)
                    rss = residual_after(self.H, self.Y, G, HtY, self.lam, changes, column if new_soma else None)
                    gain = (self.rss - rss) / self.cost(kind)
                    if best is None or gain > best["gain"]:
                        best = dict(edit, gain=gain, changes=changes)
            if best is not None:
                return best
        return None

    def _rescale(self, soma, out):
        soma.sd = _scale(out)
        self.Z[soma.uid] = out / soma.sd
        return out

    def _apply(self, edit):
        net, kind, new = self.net, edit["kind"], edit["new"]
        if kind in ("soma", "deep_soma"):
            net.somata.append(new)
            out = self._rescale(new, self.cache.fill(new, self.Z))
            self.H = np.hstack([self.H[:, :-1], out[:, None], self.H[:, -1:]])
        else:
            if kind == "dendrite":
                net.somata[edit["soma"]].dendrites.append(new)
            elif kind == "branch":
                edit["at"].children.append(new)
            else:
                edit["at"].synapses.append(new[0])
                edit["at"].weights.append(new[1])
            for j in sorted(edit["changes"]):
                self.H[:, j] = self._rescale(net.somata[j], self.cache.fill(net.somata[j], self.Z))
        self.W, self.rss = ridge_fit(self.H, self.Y, self.lam)

    def step(self, kind=None, random_choice=False):
        """Make one edit and return its kind.

        kind            only consider this move
        random_choice   take the first valid candidate instead of the best one (the random wiring control)
        """
        edit = self._best([kind] if kind else list(CANDIDATES), random_choice)
        if edit is None:                                # this move is impossible right now: take any other
            return self.step() if kind else None
        self._apply(edit)
        self.log.append(dict(kind=edit["kind"], gain=edit["gain"], rss=self.rss, params=self.net.n_params))
        return edit["kind"]

    def accuracy(self, X, y):
        return float((np.argmax(self.net.design_matrix(X) @ self.W, 1) == y).mean())


def _scale(out):
    return float(out.std()) + 1e-6
