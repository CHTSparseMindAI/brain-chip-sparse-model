"""Sparse MNIST spiking neural network on the BrainChip Akida simulator.

This package contains the shared building blocks for the demo pipeline:

1. train a dense, spiking-friendly CNN on MNIST and quantize it for Akida 1.0;
2. produce sparse versions with SNIP pruning + disconnected-neuron removal;
3. convert the quantized models to Akida 1.0 SNNs and evaluate them on the
   software simulator.

Public API (used by the scripts in `scripts/`):

- :func:`mnist_snn.model.build_model`
- :func:`mnist_snn.data.load_mnist`
- :func:`mnist_snn.prune.snip_prune`
- :func:`mnist_snn.prune.remove_disconnected_channels`
- :func:`mnist_snn.evaluate.evaluate_akida`
- metrics: :func:`mnist_snn.model.weight_sparsity`,
  :func:`mnist_snn.model.num_params`, :func:`mnist_snn.model.macs_of`
"""
from mnist_snn import data, evaluate, model, prune

__all__ = ["data", "evaluate", "model", "prune"]
