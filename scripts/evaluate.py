"""Evaluate a single quantized MNIST model on the Akida 1.0 simulator.

Usage:
    python scripts/evaluate.py models/mnist_snn_i8_w4_a4.h5
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="path to a quantized .h5 model")
    args = ap.parse_args()

    tf.random.set_seed(0)
    np.random.seed(0)

    (_, _), (x_test, y_test) = data.load_mnist()
    x_test = x_test.astype(np.uint8)
    y_test = y_test.astype(np.int32)

    r = evaluate.evaluate_akida(args.model, x_test, y_test)
    print(f"Parameters            : {r['params']:,}")
    print(f"Pruned weight sparsity: {r['keras_sparsity']*100:.2f}%")
    print(f"Akida SNN accuracy    : {r['akida_acc']*100:.2f}%")
    print(f"Minimal mapping       : {r['nps']} NP cores")
    print(f"Akida binary size     : {r['binary_bytes']/1024:.1f} KB")
    print(f"Analytical MACs       : {r['macs']:,}")
    print(f"Deployed 4-bit sparsity: {r['akida_sparsity']*100:.2f}%")


if __name__ == "__main__":
    main()
