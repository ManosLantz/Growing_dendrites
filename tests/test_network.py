"""Small random networks on random data. No downloads, a few seconds on a CPU."""
import numpy as np
import pytest
import torch

from growing_dendrites.baselines import gram, select_entries
from growing_dendrites.growth import Grower, residual_after, ridge_fit
from growing_dendrites.network import DendriticNetwork, Limits, is_soma_synapse, load_network, save_network
from growing_dendrites.torch_model import TorchDendriticNetwork

SHAPE = (4, 5, 5)
LIMITS = Limits(max_synapses=6, max_children=2, max_primaries=3, max_depth=3)


def toy_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = np.asfortranarray(rng.normal(size=(n, np.prod(SHAPE))).astype(np.float32))
    y = np.argmax(X @ rng.normal(size=(X.shape[1], 3)) + np.abs(X[:, :3]), 1)
    return X, np.eye(3)[y], y


@pytest.fixture(scope="module")
def grown():
    X, Y, _ = toy_data()
    net = DendriticNetwork(SHAPE, np.random.default_rng(1), n_classes=3, limits=LIMITS)
    for _ in range(12):
        net.add_soma()
    grower = Grower(net, X, Y)
    start = grower.rss
    for kind in ["deep_soma", "lateral", "branch", "dendrite", "soma"] * 4:
        grower.step(kind)
    for _ in range(60):
        grower.step()
    return grower, start


def test_growth_lowers_the_residual(grown):
    grower, start = grown
    rss = [m["rss"] for m in grower.log]
    free = rss[-61:]                                # the steps where the grower chose the move itself
    assert all(b <= a + 1e-6 for a, b in zip(free, free[1:])) and rss[-1] < start
    assert {m["kind"] for m in grower.log} == {"synapse", "lateral", "branch", "dendrite", "soma", "deep_soma"}


def test_cached_columns_equal_a_fresh_forward_pass(grown):
    grower, _ = grown
    assert np.allclose(grower.H, grower.net.design_matrix(grower.X))
    assert np.allclose(grower.W, ridge_fit(grower.H, grower.Y, grower.lam)[0])


def test_the_predicted_gain_is_the_real_one(grown):
    """The score of a candidate equals the residual drop per parameter once the edit is made."""
    X, Y, _ = toy_data(seed=3)
    net = DendriticNetwork(SHAPE, np.random.default_rng(5), n_classes=3, limits=LIMITS)
    for _ in range(6):
        net.add_soma()
    g = Grower(net, X, Y)
    for kind in ["deep_soma", "synapse", "lateral", "branch", "dendrite", "soma", "deep_soma", "lateral", "synapse"]:
        before, params = g.rss, net.n_params
        done = g.step(kind)
        assert net.n_params - params == g.cost(done)
        assert (before - g.rss) / g.cost(done) == pytest.approx(g.log[-1]["gain"], rel=1e-6, abs=1e-8)


def test_gram_update_equals_a_direct_solve():
    rng = np.random.default_rng(0)
    H, Y = rng.normal(size=(200, 12)), rng.normal(size=(200, 3))
    changes, new = {2: rng.normal(size=200), 7: rng.normal(size=200)}, rng.normal(size=200)
    edited = H.copy()
    for j, c in changes.items():
        edited[:, j] = c
    edited = np.hstack([edited, new[:, None]])
    fast = residual_after(H, Y, H.T @ H, H.T @ Y, 1e-2, changes, new)
    assert fast == pytest.approx(ridge_fit(edited, Y, 1e-2)[1], rel=1e-9)


def test_wiring_rules_hold(grown):
    net = grown[0].net
    somata = {s.uid: s for s in net.somata}
    n_soma_synapses = 0
    for s in net.somata:
        assert len(s.dendrites) <= LIMITS.max_primaries
        for d in s.branches():
            assert len(d) <= LIMITS.max_synapses and len(set(d.synapses)) == len(d)
            assert len(d.children) <= LIMITS.max_children and d.depth <= LIMITS.max_depth
            for t, w in zip(d.synapses, d.weights):
                if is_soma_synapse(t):
                    n_soma_synapses += 1
                    source = somata[t[1]]
                    assert source.uid < s.uid and source.layer == s.layer - 1           # layered, no cycles
                    assert np.sign(w) == source.sign                                    # Dale's law
                    assert max(abs(source.loc[0] - d.loc[0]), abs(source.loc[1] - d.loc[1])) <= 1
                else:
                    assert max(abs(t[1] - d.loc[0]), abs(t[2] - d.loc[1])) <= 1         # local inputs
    assert n_soma_synapses > 0


def test_the_same_seed_grows_the_same_network():
    def run():
        X, Y, _ = toy_data()
        net = DendriticNetwork(SHAPE, np.random.default_rng(7), n_classes=3, limits=LIMITS)
        for _ in range(3):
            net.add_soma()
        g = Grower(net, X, Y)
        for _ in range(25):
            g.step()
        return net.to_dict()
    assert run() == run()


def test_torch_model_equals_the_numpy_network(grown):
    grower, _ = grown
    X, net = grower.X, grower.net
    model = TorchDendriticNetwork(net, grower.W)
    expected = net.design_matrix(X) @ grower.W
    Xt = torch.from_numpy(np.ascontiguousarray(X))
    assert np.allclose(model(Xt).detach().numpy(), expected, atol=1e-3)
    model.centre_readout(Xt)
    assert np.allclose(model(Xt).detach().numpy(), expected, atol=1e-3)


def test_training_keeps_signs_and_survives_saving(grown, tmp_path):
    grower, _ = grown
    _, _, y = toy_data()
    net = DendriticNetwork.from_dict(grower.net.to_dict())
    model = TorchDendriticNetwork(net, grower.W)
    X = torch.from_numpy(np.ascontiguousarray(grower.X))
    model.centre_readout(X)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.5)
    before = model.feature_w.detach().clone()
    for _ in range(20):
        optimiser.zero_grad()
        torch.nn.functional.cross_entropy(model(X), torch.tensor(y)).backward()
        optimiser.step()
        model.project_signs()
    assert not torch.equal(before, model.feature_w)
    assert (model.feature_w * model.feature_sign >= 0).all() and (model.source_w * model.source_sign >= 0).all()

    readout = model.write_back(net)
    save_network(tmp_path / "net.json", net, readout, seed=1)
    loaded, W, info = load_network(tmp_path / "net.json")
    assert info == dict(seed=1) and loaded.to_dict() == net.to_dict()
    assert np.allclose(loaded.design_matrix(grower.X) @ W, model(X).detach().numpy(), atol=1e-3)


def test_selection_respects_the_budget_and_finds_the_true_inputs():
    rng = np.random.default_rng(0)
    X = torch.tensor(rng.normal(size=(500, 40)), dtype=torch.float32)
    W = torch.zeros(40, 2, dtype=torch.float64)
    W[[3, 11, 20], 0] = torch.tensor([2.0, -1.5, 1.0], dtype=torch.float64)
    W[[5, 30], 1] = torch.tensor([1.0, 3.0], dtype=torch.float64)
    G, XtY = gram(X, X.double() @ W)
    copy = G.clone()
    fitted, support = select_entries(G, XtY, 5, 1e-6)
    assert torch.equal(G, copy)                             # the caller's Gram matrix is left as it was
    assert torch.equal(support > 0, W != 0) and torch.allclose(fitted, W, atol=1e-4)
