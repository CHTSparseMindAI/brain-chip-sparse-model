# Report: Sparse vs Dense MNIST SNN on the BrainChip Akida 1.0 Simulator

## Objective

Train a simple spiking-friendly CNN on MNIST, produce **sparse versions** by removing parameters with **unstructured sparsity** using a state-of-the-art pruning method (SNIP), remove any neuron disconnected by the pruning, then evaluate on the BrainChip Akida simulator and compare accuracy and model size. Only metrics that can actually be measured or deterministically counted are reported: no simulator wall-clock speed and no energy numbers (neither can be meaningfully obtained in simulation).

## Environment

- **MetaTF** 2.19.3 (`akida` 2.19.3, `quantizeml` 1.2.5, `cnn2snn` 2.19.3, `akida-models` 1.14.2)
- TensorFlow 2.19.1 / tf_keras 2.19.0, Python 3.11, Linux aarch64 container
- Target: **Akida 1.0** (AKD1000), quantization scheme **8/4/4** (8-bit input, 4-bit weights, 4-bit activations), per-tensor activations

## Model

3-layer CNN: `Conv2D(32,3,s2) -> BN -> ReLU6 -> SeparableConv2D(64,3,s2) -> BN -> ReLU6 -> Flatten -> Dense(10)` (**34,094 parameters**). ReLU6 and the single `SeparableConv2D` block are required by the Akida 1.0 conversion rules.

## Pruning method: SNIP + disconnected-neuron removal

**SNIP** (Single-shot Network Pruning based on Connection Sensitivity, Lee et al., NeurIPS 2019) is a state-of-the-art gradient-based unstructured pruning method. At initialization, each connection is scored by `s = |w * dL/dw|` (its sensitivity to the loss), and the bottom `p`% of connections globally are removed in one shot; the surviving network is then trained normally with the mask held fixed through training and QAT.

After pruning we apply the **chain-removal** step from *Cannistraci-Hebb Spiking Neural Networks* (Hua et al., ICLR 2026): any hidden neuron (convolutional output channel) that lost **all** of its incoming links is physically deleted, shrinking the tensor shapes and the synaptic operation count. This is the step that converts unstructured weight sparsity into a real, physically-smaller model on Akida.

## Results

| Metric | Dense | Sparse 95% | Sparse 98% |
|---|---|---|---|
| Parameters (deployed) | 34,094 | 32,886 | 29,239 |
| **Pruned weight sparsity** | 0.00% | **94.93%** | **97.73%** |
| Disconnected channels removed | 0 | **4** | **11** |
| **Node (channel) sparsity** | 0.00% | **4.17%** | **11.46%** |
| **Akida SNN simulator accuracy** | **98.76%** | **81.59%** | **40.64%** |
| Minimal mapping (NP cores) | 2 | 2 | 2 |
| Akida binary size | 36.2 KB | 35.0 KB | 31.4 KB |
| *Analytical MACs / inference (from model graph)* | *194,496* | *180,380* | *166,660* |
| Deployed 4-bit weight sparsity | 33.57% | 96.62% | 98.54% |

### What each metric means

- **Parameters (deployed)** — total number of trainable + non-trainable weights in the converted model. Counted directly from the model tensors. Shows that neuron removal makes the model physically smaller.
- **Pruned weight sparsity** — fraction of the model's weights that SNIP set to zero. Counted from the trained weights. 0% = dense; the target pruning ratio is applied to all convolutional/dense kernels.
- **Disconnected channels removed** — number of hidden output channels whose incoming links were all pruned to zero, then physically deleted by the chain-removal step. Counted during pruning (conv + separable channels).
- **Node (channel) sparsity** — the fraction of all hidden channels removed (removed / 96). This is the structural sparsity that actually shrinks the network; unstructured weight sparsity alone does not.
- **Akida SNN simulator accuracy** — accuracy after converting the quantized model to a spiking network and running it on the Akida 1.0 simulator (`convert` + `evaluate`). This is the final deployed accuracy.
- **Minimal mapping (NP cores)** — number of Akida neural processor cores the model needs when mapped minimally (the smallest possible mapping). Reported as the count of CNP/FNP cores (HRC host core excluded).
- **Akida binary size** — size in bytes of the serialized Akida model buffer. Shows the on-device footprint; a physically smaller model produces a smaller binary.
- **Analytical MACs / inference** — theoretical multiply-accumulate operations per input, computed from the layer shapes (dense-execution upper bound). *Computed, not measured*; it counts every weight once per output position and ignores both zero weights and event-driven spike sparsity.
- **Deployed 4-bit weight sparsity** — fraction of zero entries in the final 4-bit integer weights as deployed on the Akida model. Higher than the pruned sparsity because 4-bit quantization rounds small weights to zero.

## Analysis

- **Accuracy vs sparsity**: 95% unstructured pruning with disconnected-neuron removal keeps accuracy at 81.59% (98.76% dense); at 98% accuracy drops to 40.64% because SNIP is one-shot and mask-fixed with no regrowth. The CH-SNN paper recovers accuracy at ultra-sparsity with its CH3-L3 link-prediction regrowth stage, which is not implemented here.
- **The mechanism (chain removal) activates**: at 95% sparsity 2 conv + 2 separable channels are disconnected and removed (4.2% node sparsity); at 98% it is 2 conv + 9 separable channels (11.5% node sparsity). This shrinks the deployed model from 34,094 to 29,239 parameters (-14.2%), cuts analytical MACs from 194,496 to 166,660 (-14.3%) and reduces the Akida binary from 36.2 KB to 31.4 KB (-13.3%).
- **No speed or energy numbers are reported**: simulator wall-clock throughput is dominated by Python overhead and run-to-run noise for these tiny models, and the simulator has no power sensor (`statistics`/`macs` require real hardware). Speed and energy can only be measured on silicon; here we report the deterministic reductions (parameters, node sparsity, MACs, binary size) as the reproducible proxy.
