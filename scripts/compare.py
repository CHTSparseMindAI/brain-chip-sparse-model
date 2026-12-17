"""Compare dense vs sparse MNIST SNNs on the Akida 1.0 simulator and write report.md.

Only metrics that can actually be measured or deterministically counted are
reported: accuracy, parameter/sparsity counts, minimal mapping, binary size and
analytical MACs. No simulator wall-clock speed and no energy numbers (neither
can be meaningfully obtained in simulation).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tensorflow as tf

from mnist_snn import data, evaluate

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MODELS_DIR = ROOT / "models"
MODELS = [
    ("dense", "mnist_snn_i8_w4_a4.h5", "mnist_snn_i8_w4_a4_results.json"),
    ("sparse (SNIP 95%)", "mnist_snn_sparse95_i8_w4_a4.h5", "mnist_snn_sparse95_i8_w4_a4_results.json"),
    ("sparse (SNIP 98%)", "mnist_snn_sparse98_i8_w4_a4.h5", "mnist_snn_sparse98_i8_w4_a4_results.json"),
]


def pct(a, b):
    return f"{(b - a) / a * 100:+.1f}%" if a else "n/a"


def main():
    tf.random.set_seed(0)
    np.random.seed(0)

    (_, _), (x_test, y_test) = data.load_mnist()
    x_test = x_test.astype(np.uint8)
    y_test = y_test.astype(np.int32)

    results = {}
    print("=" * 78)
    print("Dense vs Sparse MNIST SNN on the Akida 1.0 simulator")
    print("=" * 78)
    for label, path, sidecar in MODELS:
        r = evaluate.evaluate_akida(str(MODELS_DIR / path), x_test, y_test)
        with open(MODELS_DIR / sidecar) as f:
            meta = json.load(f)
        r["removed_conv"] = meta.get("removed_channels", {}).get("conv2d", 0)
        r["removed_sep"] = meta.get("removed_channels", {}).get("separable_conv2d", 0)
        r["node_sparsity"] = meta.get("node_sparsity", 0.0)
        results[label] = r
        print(f"\n--- {label} ---")
        print(f"  Parameters               : {r['params']:,}")
        print(f"  Pruned weight sparsity   : {r['keras_sparsity']*100:.2f}%")
        print(f"  Node (channel) sparsity  : {r['node_sparsity']*100:.2f}% "
              f"(conv -{r['removed_conv']}, sepconv -{r['removed_sep']})")
        print(f"  Akida SNN accuracy       : {r['akida_acc']*100:.2f}%")
        print(f"  Minimal mapping          : {r['nps']} NP cores")
        print(f"  Akida binary size        : {r['binary_bytes']/1024:.1f} KB")
        print(f"  Analytical MACs          : {r['macs']:,}")
        print(f"  Deployed 4-bit sparsity  : {r['akida_sparsity']*100:.2f}%")

    d = results["dense"]
    s95 = results["sparse (SNIP 95%)"]
    s98 = results["sparse (SNIP 98%)"]

    lines = []
    lines.append("# Report: Sparse vs Dense MNIST SNN on the BrainChip Akida 1.0 Simulator\n")
    lines.append("## Objective\n")
    lines.append("Train a simple spiking-friendly CNN on MNIST, produce **sparse versions** by removing parameters "
                "with **unstructured sparsity** using a state-of-the-art pruning method (SNIP), remove any neuron "
                "disconnected by the pruning, then evaluate on the BrainChip Akida simulator and compare accuracy "
                "and model size. Only metrics that can actually be measured or deterministically counted are reported: "
                "no simulator wall-clock speed and no energy numbers (neither can be meaningfully obtained in simulation).\n")
    lines.append("## Environment\n")
    lines.append("- **MetaTF** 2.19.3 (`akida` 2.19.3, `quantizeml` 1.2.5, `cnn2snn` 2.19.3, `akida-models` 1.14.2)")
    lines.append("- TensorFlow 2.19.1 / tf_keras 2.19.0, Python 3.11, Linux aarch64 container")
    lines.append("- Target: **Akida 1.0** (AKD1000), quantization scheme **8/4/4** (8-bit input, 4-bit weights, 4-bit activations), per-tensor activations\n")
    lines.append("## Model\n")
    lines.append("3-layer CNN: `Conv2D(32,3,s2) -> BN -> ReLU6 -> SeparableConv2D(64,3,s2) -> BN -> ReLU6 -> Flatten -> Dense(10)` "
                f"(**{d['params']:,} parameters**). ReLU6 and the single `SeparableConv2D` block are required by the "
                "Akida 1.0 conversion rules.\n")
    lines.append("## Pruning method: SNIP + disconnected-neuron removal\n")
    lines.append("**SNIP** (Single-shot Network Pruning based on Connection Sensitivity, Lee et al., NeurIPS 2019) is a "
                "state-of-the-art gradient-based unstructured pruning method. At initialization, each connection is scored by "
                "`s = |w * dL/dw|` (its sensitivity to the loss), and the bottom `p`% of connections globally are removed in "
                "one shot; the surviving network is then trained normally with the mask held fixed through training and QAT.\n")
    lines.append("After pruning we apply the **chain-removal** step from *Cannistraci-Hebb Spiking Neural Networks* "
                "(Hua et al., ICLR 2026): any hidden neuron (convolutional output channel) that lost **all** of its incoming "
                "links is physically deleted, shrinking the tensor shapes and the synaptic operation count. This is the step "
                "that converts unstructured weight sparsity into a real, physically-smaller model on Akida.\n")
    lines.append("## Results\n")
    lines.append("| Metric | Dense | Sparse 95% | Sparse 98% |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Parameters (deployed) | {d['params']:,} | {s95['params']:,} | {s98['params']:,} |")
    lines.append(f"| **Pruned weight sparsity** | 0.00% | **{s95['keras_sparsity']*100:.2f}%** | **{s98['keras_sparsity']*100:.2f}%** |")
    lines.append(f"| Disconnected channels removed | 0 | **{s95['removed_conv']+s95['removed_sep']}** | **{s98['removed_conv']+s98['removed_sep']}** |")
    lines.append(f"| **Node (channel) sparsity** | 0.00% | **{s95['node_sparsity']*100:.2f}%** | **{s98['node_sparsity']*100:.2f}%** |")
    lines.append(f"| **Akida SNN simulator accuracy** | **{d['akida_acc']*100:.2f}%** | **{s95['akida_acc']*100:.2f}%** | **{s98['akida_acc']*100:.2f}%** |")
    lines.append(f"| Minimal mapping (NP cores) | {d['nps']} | {s95['nps']} | {s98['nps']} |")
    lines.append(f"| Akida binary size | {d['binary_bytes']/1024:.1f} KB | {s95['binary_bytes']/1024:.1f} KB | {s98['binary_bytes']/1024:.1f} KB |")
    lines.append(f"| *Analytical MACs / inference (from model graph)* | *{d['macs']:,}* | *{s95['macs']:,}* | *{s98['macs']:,}* |")
    lines.append(f"| Deployed 4-bit weight sparsity | {d['akida_sparsity']*100:.2f}% | {s95['akida_sparsity']*100:.2f}% | {s98['akida_sparsity']*100:.2f}% |")
    lines.append("")
    lines.append("### What each metric means\n")
    lines.append("- **Parameters (deployed)** — total number of trainable + non-trainable weights in the converted model. "
                "Counted directly from the model tensors. Shows that neuron removal makes the model physically smaller.")
    lines.append("- **Pruned weight sparsity** — fraction of the model's weights that SNIP set to zero. Counted from the "
                "trained weights. 0% = dense; the target pruning ratio is applied to all convolutional/dense kernels.")
    lines.append("- **Disconnected channels removed** — number of hidden output channels whose incoming links were all "
                "pruned to zero, then physically deleted by the chain-removal step. Counted during pruning (conv + separable channels).")
    lines.append("- **Node (channel) sparsity** — the fraction of all hidden channels removed (removed / 96). This is the "
                "structural sparsity that actually shrinks the network; unstructured weight sparsity alone does not.")
    lines.append("- **Akida SNN simulator accuracy** — accuracy after converting the quantized model to a spiking network "
                "and running it on the Akida 1.0 simulator (`convert` + `evaluate`). This is the final deployed accuracy.")
    lines.append("- **Minimal mapping (NP cores)** — number of Akida neural processor cores the model needs when mapped "
                "minimally (the smallest possible mapping). Reported as the count of CNP/FNP cores (HRC host core excluded).")
    lines.append("- **Akida binary size** — size in bytes of the serialized Akida model buffer. Shows the on-device "
                "footprint; a physically smaller model produces a smaller binary.")
    lines.append("- **Analytical MACs / inference** — theoretical multiply-accumulate operations per input, computed from "
                "the layer shapes (dense-execution upper bound). *Computed, not measured*; it counts every weight once per "
                "output position and ignores both zero weights and event-driven spike sparsity.")
    lines.append("- **Deployed 4-bit weight sparsity** — fraction of zero entries in the final 4-bit integer weights as "
                "deployed on the Akida model. Higher than the pruned sparsity because 4-bit quantization rounds small "
                "weights to zero.")
    lines.append("")
    lines.append("## Analysis\n")
    lines.append("- **Accuracy vs sparsity**: 95% unstructured pruning with disconnected-neuron removal keeps accuracy at "
                f"{s95['akida_acc']*100:.2f}% ({d['akida_acc']*100:.2f}% dense); at 98% accuracy drops to "
                f"{s98['akida_acc']*100:.2f}% because SNIP is one-shot and mask-fixed with no regrowth. The CH-SNN paper "
                "recovers accuracy at ultra-sparsity with its CH3-L3 link-prediction regrowth stage, which is not implemented here.")
    lines.append(f"- **The mechanism (chain removal) activates**: at 95% sparsity {s95['removed_conv']} conv + "
                f"{s95['removed_sep']} separable channels are disconnected and removed "
                f"({s95['node_sparsity']*100:.1f}% node sparsity); at 98% it is {s98['removed_conv']} conv + "
                f"{s98['removed_sep']} separable channels ({s98['node_sparsity']*100:.1f}% node sparsity). This shrinks the "
                f"deployed model from {d['params']:,} to {s98['params']:,} parameters ({pct(d['params'], s98['params'])}), cuts "
                f"analytical MACs from {d['macs']:,} to {s98['macs']:,} ({pct(d['macs'], s98['macs'])}) and reduces the Akida "
                f"binary from {d['binary_bytes']/1024:.1f} KB to {s98['binary_bytes']/1024:.1f} KB "
                f"({pct(d['binary_bytes'], s98['binary_bytes'])}).")
    lines.append("- **No speed or energy numbers are reported**: simulator wall-clock throughput is dominated by Python "
                "overhead and run-to-run noise for these tiny models, and the simulator has no power sensor (`statistics`/`macs` "
                "require real hardware). Speed and energy can only be measured on silicon; here we report the deterministic "
                "reductions (parameters, node sparsity, MACs, binary size) as the reproducible proxy.")

    report_path = ROOT / "report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {report_path}")


if __name__ == "__main__":
    main()
