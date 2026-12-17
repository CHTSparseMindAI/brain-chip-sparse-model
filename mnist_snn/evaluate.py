"""Convert a quantized Keras model to Akida 1.0 and measure deploy metrics.

Only metrics that can actually be measured on the simulator (or deterministically
counted) are reported. The software simulator has no power sensor, so energy is
not measured here; simulator wall-clock throughput is dominated by Python
overhead and is therefore not reported either.
"""
import numpy as np
import tensorflow as tf

import akida
from cnn2snn import AkidaVersion, convert, set_akida_version
from quantizeml import load_model

from mnist_snn.model import macs_of, num_params, per_layer_sparsity, weight_sparsity


def akida_weight_sparsity(model):
    """Sparsity of the 4-bit integer weights readable on the Akida model."""
    total = zeros = 0
    per_layer = {}
    for layer in model.layers:
        try:
            w = np.asarray(layer.variables["weights"])
        except Exception:
            continue
        nz = int(np.count_nonzero(w == 0))
        total += w.size
        zeros += nz
        per_layer[layer.name] = nz / w.size
    return zeros / total, per_layer


def evaluate_akida(model_path: str, x_test, y_test) -> dict:
    """Load a quantized model, convert to Akida 1.0 and return deploy metrics.

    ``x_test`` / ``y_test`` must be the uint8 MNIST test set. Returns accuracy,
    parameter/sparsity counts, minimal mapping NP cores, binary size and the
    analytical MAC count.
    """
    with set_akida_version(AkidaVersion.v1):
        mq = load_model(model_path, compile_model=False)
        ks, ks_per_layer = weight_sparsity(mq), per_layer_sparsity(mq)
        n_params = num_params(mq)
        macs = macs_of(mq)
        ma = convert(mq)

    acc = float(ma.evaluate(x_test, y_test))

    device = akida.AKD1000()
    ma.map(device, mode=akida.MapMode.Minimal)
    comp = ma.component_count
    nps = sum(v for k, v in comp.items() if "HRC" not in str(k))
    binary_bytes = len(ma.to_buffer())
    as_, as_per_layer = akida_weight_sparsity(ma)

    return {
        "params": n_params,
        "macs": macs,
        "keras_sparsity": ks,
        "keras_per_layer": ks_per_layer,
        "akida_acc": acc,
        "nps": nps,
        "components": comp,
        "binary_bytes": binary_bytes,
        "akida_sparsity": as_,
        "akida_per_layer": as_per_layer,
    }
