# Growing dendrites

A neural network that builds its own wiring. It starts from ten random neurons. At every step it tries many small changes, a new synapse, a new dendrite or a new neuron, and keeps the one that lowers a least squares error the most per parameter it costs.

This is my course project for CS573 Optimization Methods, University of Crete, a self building dendritic network.

![The grown network, 280 neurons in 10 layers, next to the dendrite tree of one neuron](figures/network.png)

I set the size limits and the number of steps. The optimizer chose the rest, how many neurons, how many layers, the shape of every dendrite and what each synapse reads.

## Results

CIFAR-10 test accuracy, mean of three seeds. Every model reads the same fixed wavelet features, which have no learned weights. The parameter count covers every learned weight and bias.

| Model | Parameters | Ten views | One view |
|---|---|---|---|
| **Grown dendritic network** | **9.9k** | **73.1%** | **70.1%** |
| Linear, best selected features | 9.9k | 71.3% | 69.3% |
| Linear, all features | 155k | 69.4% | 67.5% |

Does the wiring matter, or only the number of parts? The control repeats the same sequence of changes but picks each one at random, so it ends with about the same number of neurons, dendrites and synapses. In about 1% of its steps the change has no valid place, and there it takes a normal greedy step. Before any gradient training, on one view:

| Wiring | Parameters | One view |
|---|---|---|
| **Grown** | **9.9k** | **65.7%** |
| Random | 9.9k | 54.4% |

Training the weights closes part of this gap.

![The accuracies of the two tables as bars](figures/accuracy.png)

How to read these numbers:

* The fairest comparison is the second row. It spends the same budget on linear weights picked one by one with the same least squares idea, and gets the same training. The grown network leads it by about 2 points.
* Ten views means the predictions for ten small shifts and flips of each test image are averaged. One view is the plain test image.
* All models learn from 20,000 of the 50,000 training images. The epoch and the ridge strength are picked on another 4,000 of them, never on the test images.
* The goal is a small network whose structure is found by optimization. Large convolutional networks are far more accurate on CIFAR-10.

## How it works

**Features.** A two layer wavelet scattering transform turns each image into 243 channels on an 8 by 8 grid. It is fixed.

**Neurons.** A neuron has up to five dendrites, which can branch up to three levels deep. Each branch holds up to 12 synapses from a 3 by 3 patch, sums them, and applies a ReLU. Two rules come from biology. A neuron is excitatory or inhibitory, and this fixes the sign of all its outgoing synapses. Neurons form layers, and each reads only the layer below.

**Growth as least squares.** While the network grows, its synapses keep their random weights and only the linear readout is fitted,

```math
\min_W \ \lVert HW - Y \rVert_F^2 + \lambda \lVert W \rVert_F^2
```

where $H$ holds the output of every neuron for every image and $Y$ the labels. This problem has an exact solution, so the value of a change is exact too. It is the drop of the error divided by the number of new parameters. Each step scores up to 77 random candidates and keeps the best.

Two tricks make 4,000 steps possible on a laptop. A change touches only a few columns of $H$, so the Gram matrix $H^TH$ is updated and not rebuilt. Every branch remembers its activity, so a candidate is evaluated only along its path to the neuron and through the neurons that read it.

**Training.** When the structure is ready, all weights are trained with SGD on the cross entropy loss. After every step each synapse is projected back to its original sign.

## Run it

```bash
git clone https://github.com/ManosLantz/Growing_dendrites
cd Growing_dendrites
pip install -e ".[test]"
pytest                                  # small random networks, no downloads

python scripts/evaluate.py              # recompute the accuracy of the saved networks
python scripts/grow.py --seed 1         # grow a network and its random control, CPU
python scripts/finetune.py --seed 1     # train its weights, GPU
python scripts/baselines.py             # the two linear models, GPU
python scripts/figures.py
```

CIFAR-10 downloads itself the first time. The networks of all three seeds, grown, random and trained, are in `results/networks` as plain JSON files with every synapse in them. The same seed grows exactly the same network again. Training on a GPU is not exactly repeatable, so a new run gives slightly different weights and accuracies.

| Path | What is in it |
|---|---|
| `growing_dendrites/network.py` | neurons, dendrites, synapses and the forward pass |
| `growing_dendrites/growth.py` | greedy growth, Gram updates, cached branches |
| `growing_dendrites/torch_model.py` | the same network in PyTorch, for training |
| `growing_dendrites/baselines.py` | dense ridge and greedy feature selection |
| `tests/` | the predicted gain equals the real one, the wiring rules hold, PyTorch equals NumPy |
| `homework/` | the two course homeworks that led here, joint work with Spyros Anagnostopoulos |

## A later check on Homework 2

Homework 2 trains Homework 1's grown layer end to end. It finishes 3.5 points above random wiring and 2.8 above a uniform layer. After handing it in, we threw away every weight and drew new random ones before training, so only the wiring was kept. The grown wiring still won on every seed, by 1.7 points over random wiring and by 1.9 over the uniform layer (three seeds). So the wiring itself carries about half of the lead, and the weights the grower picked carry the rest.

This matches the lottery ticket result (Frankle and Carbin, 2019): a sparse structure found by an algorithm trains best from its own starting weights. Pruning studies also find that a good structure keeps part of its value when trained from scratch (Liu et al., 2019). Before any training, Homework 1's large lead came mostly from picking synapses whose random weights happened to be useful. That is close to the supermask idea (Zhou et al., 2019; Ramanujan et al., 2020).

## References

* S. Chavlis, P. Poirazi. [Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning](https://doi.org/10.1038/s41467-025-56297-9). Nature Communications 16, 943, 2025. The idea of a network with explicit dendrites.
* J. Bruna, S. Mallat. [Invariant scattering convolution networks](https://doi.org/10.1109/TPAMI.2012.230). IEEE TPAMI 35(8), 2013. The wavelet features, computed with [Kymatio](https://www.kymat.io).
* S. Chen, C. Cowan, P. Grant. [Orthogonal least squares learning algorithm for radial basis function networks](https://doi.org/10.1109/72.80341). IEEE Transactions on Neural Networks 2(2), 1991. The greedy selection behind the linear baseline.
* J. Frankle, M. Carbin. [The lottery ticket hypothesis: finding sparse, trainable neural networks](https://arxiv.org/abs/1803.03635). ICLR, 2019.
* Z. Liu, M. Sun, T. Zhou, G. Huang, T. Darrell. [Rethinking the value of network pruning](https://arxiv.org/abs/1810.05270). ICLR, 2019.
* H. Zhou, J. Lan, R. Liu, J. Yosinski. [Deconstructing lottery tickets: zeros, signs, and the supermask](https://arxiv.org/abs/1905.01067). NeurIPS, 2019.
* V. Ramanujan, M. Wortsman, A. Kembhavi, A. Farhadi, M. Rastegari. [What's hidden in a randomly weighted neural network?](https://doi.org/10.1109/CVPR42600.2020.01191) CVPR, 2020.

I wrote the code with help from [Claude Code](https://claude.com/claude-code), an AI coding assistant.

MIT licence.
