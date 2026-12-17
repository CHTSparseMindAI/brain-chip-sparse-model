# BrainChip Sparse Model

Sparse spiking neural networks for MNIST on the **BrainChip Akida 1.0** simulator:
train a small spiking-friendly CNN, prune it with a state-of-the-art unstructured
method (**SNIP**), remove neurons that become disconnected (**chain removal**, from
the Cannistraci-Hebb SNN paper), and compare the dense vs sparse models on the
Akida simulator.

This project is the companion code for the experiment described in
[`report.md`](report.md). It demonstrates *where* the sparsity advantage comes from:
unstructured zero-weights alone do **not** reduce compute on Akida, but removing
whole disconnected neurons shrinks the network's tensor shapes and cuts the
analytical MAC / synaptic-operation count.

## Results at a glance

| Metric | Dense | Sparse 95% | Sparse 98% |
|---|---|---|---|
| **Akida SNN simulator accuracy** | **98.76%** | **81.59%** | **40.64%** |
| Pruned weight sparsity | 0% | 94.9% | 97.7% |
| Disconnected channels removed | 0 | 4 | 11 |
| Node (channel) sparsity | 0% | 4.2% | 11.5% |
| Parameters (deployed) | 34,094 | 32,886 | 29,239 |
| Analytical MACs / inference | 194,496 | 180,380 | 166,660 |

> Figures are from one representative run; see [`report.md`](report.md) for the
> full comparison and a per-metric explanation. Exact numbers can drift slightly
> between runs (see *Limitations*).
Note: the software simulator has **no power sensor**, so no energy numbers are
claimed; the table shows only metrics that can be measured or deterministically
counted in simulation.

## Repository layout

```
.
├── mnist_snn/          # importable package with the shared building blocks
│   ├── model.py        #   CNN definition + analytical metrics (sparsity, params, MACs)
│   ├── data.py         #   MNIST loading
│   ├── prune.py        #   SNIP pruning + disconnected-neuron (chain) removal
│   └── evaluate.py     #   Akida 1.0 conversion + simulator evaluation
├── scripts/            # executable entry points
│   ├── train_dense.py  #   train + quantize the dense model
│   ├── prune_sparse.py #   SNIP-prune + chain-removal + train + quantize (--ratio)
│   ├── compare.py      #   dense vs sparse comparison -> report.md
│   └── evaluate.py     #   evaluate a single model file
├── models/             # generated .h5 models + results JSON (git-ignored)
├── Dockerfile          # MetaTF environment (Linux aarch64)
├── Makefile            # convenience targets
└── report.md           # generated comparison report
```

## Setup

The BrainChip **MetaTF** stack (`akida`, `quantizeml`, `cnn2snn`, `akida-models`,
TensorFlow) is Linux-only. The recommended way to run it on macOS/Windows is the
provided Docker image.

```bash
# build the environment
docker build -t metatf-env .

# run the container with this repo mounted at /workspace
docker run -it --rm -v "$PWD:/workspace" metatf-env bash
```

All commands below are run from inside the container (or via the `Makefile`).

## Usage

```bash
# 1. train the dense model (models/mnist_snn_i8_w4_a4.h5)
python scripts/train_dense.py

# 2. train sparse models (SNIP pruning + disconnected-neuron removal)
python scripts/prune_sparse.py --ratio 0.95
python scripts/prune_sparse.py --ratio 0.98

# 3. compare dense vs sparse on the Akida simulator -> report.md
python scripts/compare.py

# (optional) evaluate a single model file
python scripts/evaluate.py models/mnist_snn_sparse98_i8_w4_a4.h5
```

Or, from the host, using the `Makefile` (adjust `CONTAINER` if needed):

```bash
make train                       # dense
make prune RATIO=0.95            # sparse 95%
make prune RATIO=0.98            # sparse 98%
make compare                     # report.md
make evaluate MODEL=models/mnist_snn_i8_w4_a4.h5
```

## Method

- **Model** — `Conv2D(32,3,s2) -> BN -> ReLU6 -> SeparableConv2D(64,3,s2) -> BN ->
  ReLU6 -> Flatten -> Dense(10)`, quantized to Akida 1.0's 8/4/4 scheme
  (8-bit input, 4-bit weights, 4-bit activations, per-tensor).
- **Pruning** — [SNIP](https://arxiv.org/abs/1810.02340) (Single-shot Network
  Pruning based on Connection Sensitivity), a gradient-based *unstructured*
  pruning method: each connection is scored by `|w · dL/dw|` at initialization and
  the bottom `p%` are removed in one shot, then the mask is held fixed through
  training and QAT.
- **Chain removal** — after pruning, any hidden neuron (convolutional output
  channel) that lost *all* its incoming links is physically deleted, shrinking the
  tensor shapes. This is the step that turns unstructured weight sparsity into a
  real, physically-smaller model, following *Cannistraci-Hebb Training on
  Ultra-Sparse Spiking Neural Networks* (Hua et al., ICLR 2026).

## Limitations

- **No energy numbers**: the Akida software simulator cannot measure power/energy
  (it requires real silicon and a power sensor). `report.md` deliberately omits
  energy and simulator wall-clock speed, which is dominated by Python overhead.
- **One-shot pruning, no regrowth**: SNIP's mask is fixed after initialization.
  At 98% sparsity accuracy degrades because there is no link regrowth; the
  Cannistraci-Hebb paper recovers accuracy at ultra-sparsity with its CH3-L3
  link-prediction stage, which is not implemented here.
- **Run-to-run variance**: the seeds are fixed, but TensorFlow's CPU operations
  (and therefore SNIP scores and which channels get fully disconnected) are not
  bit-deterministic, so exact accuracy / removed-channel counts can drift
  slightly between runs. The qualitative result is stable: at 50% sparsity no
  neuron fully disconnects; at 95–98% several do and are removed.

## License

Add a `LICENSE` file before making the repository public.
