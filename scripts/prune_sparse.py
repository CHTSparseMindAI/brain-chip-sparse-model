"""Generate a sparse MNIST SNN via SNIP pruning + disconnected-neuron removal.

Pipeline: build float CNN -> SNIP prune p% -> remove disconnected channels ->
train (mask fixed) -> quantize 8/4/4 -> QAT (mask fixed) -> save.

Usage:
    python scripts/prune_sparse.py --ratio 0.95
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.optimizers import Adam

from quantizeml.models import QuantizationParams, quantize

from mnist_snn import data, model, prune
from mnist_snn.model import HIDDEN_CHANNELS

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MODELS_DIR = ROOT / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.95,
                    help="fraction of prunable weights to remove (global unstructured)")
    args = ap.parse_args()
    ratio = args.ratio
    tag = f"{int(round(ratio * 100))}"

    tf.random.set_seed(0)
    np.random.seed(0)

    (x_train, y_train), (x_test, y_test) = data.load_mnist()

    model_keras = model.build_model(name="mnist_snn_sparse")
    n_snip = min(512, len(x_train))
    masks, init_sparsity = prune.snip_prune(model_keras, x_train[:n_snip], y_train[:n_snip], ratio)
    print(f"SNIP one-shot pruning: {init_sparsity*100:.2f}% of prunable weights removed")

    model_keras, removed = prune.remove_disconnected_channels(model_keras)
    masks = prune.mask_from_weights(model_keras)
    print(f"Disconnected channels removed: conv2d {removed['conv2d']}/32, "
          f"separable_conv2d {removed['separable_conv2d']}/64")

    model_keras.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    model_keras.fit(x_train, y_train, epochs=10, validation_split=0.1, verbose=2,
                    callbacks=[prune.mask_callback(model_keras, masks)])

    score = model_keras.evaluate(x_test, y_test, verbose=0)
    float_acc = float(score[1])
    print(f"Sparse float test accuracy: {float_acc:.4f}")
    print(f"Sparse float weight sparsity: {model.weight_sparsity(model_keras)*100:.2f}%")

    qparams = QuantizationParams(
        input_weight_bits=8,
        weight_bits=4,
        activation_bits=4,
        per_tensor_activations=True,
    )
    model_quantized = quantize(
        model_keras,
        qparams=qparams,
        samples=x_train,
        num_samples=1024,
        batch_size=100,
        epochs=2,
    )
    model_quantized.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    model_quantized.fit(x_train, y_train, epochs=3, validation_split=0.1, verbose=2,
                        callbacks=[prune.mask_callback(model_quantized, masks)])

    score = model_quantized.evaluate(x_test, y_test, verbose=0)
    print(f"Sparse quantized (8/4/4 QAT) test accuracy: {score[1]:.4f}")
    print(f"Sparse quantized weight sparsity: {model.weight_sparsity(model_quantized)*100:.2f}%")

    MODELS_DIR.mkdir(exist_ok=True)
    out_path = MODELS_DIR / f"mnist_snn_sparse{tag}_i8_w4_a4.h5"
    model_quantized.save(str(out_path))
    print(f"Saved sparse quantized model: {out_path}")

    results = {
        "prune_ratio": ratio,
        "float_acc": float_acc,
        "quantized_acc": float(score[1]),
        "pruned_sparsity": float(model.weight_sparsity(model_quantized)),
        "params": model.num_params(model_keras),
        "removed_channels": removed,
        "node_sparsity": (removed["conv2d"] + removed["separable_conv2d"]) / HIDDEN_CHANNELS,
    }
    with open(MODELS_DIR / f"mnist_snn_sparse{tag}_i8_w4_a4_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results sidecar.")


if __name__ == "__main__":
    main()
