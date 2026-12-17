"""Train the dense MNIST CNN and quantize it for Akida 1.0.

Pipeline: train float -> quantize 8/4/4 (per-tensor, mandatory for Akida 1.0)
-> QAT fine-tune -> save to ``models/mnist_snn_i8_w4_a4.h5``.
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
import tf_keras as keras
from tf_keras.optimizers import Adam

from quantizeml.models import QuantizationParams, quantize

from mnist_snn import data, model

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MODELS_DIR = ROOT / "models"


def main():
    tf.random.set_seed(0)
    np.random.seed(0)

    (x_train, y_train), (x_test, y_test) = data.load_mnist()

    model_keras = model.build_model()
    model_keras.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=Adam(learning_rate=1e-3),
        metrics=["accuracy"],
    )
    model_keras.fit(x_train, y_train, epochs=8, validation_split=0.1, verbose=2)

    score = model_keras.evaluate(x_test, y_test, verbose=0)
    float_acc = float(score[1])
    print(f"Float test accuracy: {float_acc:.4f}")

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
    model_quantized.fit(x_train, y_train, epochs=3, validation_split=0.1, verbose=2)

    score = model_quantized.evaluate(x_test, y_test, verbose=0)
    print(f"Quantized (8/4/4 QAT) test accuracy: {score[1]:.4f}")

    MODELS_DIR.mkdir(exist_ok=True)
    out_path = MODELS_DIR / "mnist_snn_i8_w4_a4.h5"
    model_quantized.save(str(out_path))
    print(f"Saved quantized model: {out_path}")

    results = {"float_acc": float_acc, "quantized_acc": float(score[1])}
    with open(MODELS_DIR / "mnist_snn_i8_w4_a4_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results sidecar.")


if __name__ == "__main__":
    main()
