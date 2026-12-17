"""Model definition and analytical metrics for the MNIST SNN demo.

The architecture is a small CNN that follows the Akida 1.0 conversion rules:
stride-based downsampling (no max-pooling), bounded ReLU6 activations, and a
single ``SeparableConv2D`` block (Akida 1.0 does not accept a ``DepthwiseConv2D``
immediately followed by a 1x1 ``Conv2D``).
"""
import numpy as np
import tensorflow as tf
import tf_keras as keras

# Kernel attributes that carry the actual weights we prune. Biases and
# BatchNormalization parameters are intentionally left untouched.
PRUNABLE = {
    "conv2d": ["kernel"],
    "separable_conv2d": ["depthwise_kernel", "pointwise_kernel"],
    "dense": ["kernel"],
}

# Number of hidden channels in the default model: 32 (conv2d) + 64 (separable).
HIDDEN_CHANNELS = 32 + 64


def build_model(name: str = "mnist_snn", conv_filters: int = 32, sep_filters: int = 64):
    """Build the spiking-friendly CNN used throughout the demo.

    ``conv_filters`` / ``sep_filters`` let callers rebuild the same architecture
    with fewer channels (used by disconnected-neuron removal).
    """
    return keras.models.Sequential(
        [
            keras.layers.Input(shape=(28, 28, 1), name="input", dtype=tf.uint8),
            keras.layers.Rescaling(1.0 / 255),
            keras.layers.Conv2D(filters=conv_filters, kernel_size=3, strides=2, name="conv2d"),
            keras.layers.BatchNormalization(name="bn1"),
            keras.layers.ReLU(max_value=6.0),
            keras.layers.SeparableConv2D(filters=sep_filters, kernel_size=3, strides=2, padding="same", name="separable_conv2d"),
            keras.layers.BatchNormalization(name="bn2"),
            keras.layers.ReLU(max_value=6.0),
            keras.layers.Flatten(),
            keras.layers.Dense(10, name="dense"),
        ],
        name,
    )


def get_prunable_tensors(model):
    """Return a list of ``(layer_name, attr, tensor)`` for every prunable kernel."""
    out = []
    for layer in model.layers:
        for attr in PRUNABLE.get(layer.name, []):
            out.append((layer.name, attr, getattr(layer, attr)))
    return out


def weight_sparsity(model) -> float:
    """Fraction (0..1) of zero entries across all prunable kernels."""
    total = zeros = 0
    for _, _, w in get_prunable_tensors(model):
        total += tf.size(w).numpy()
        zeros += tf.math.count_nonzero(tf.equal(w, 0)).numpy()
    return zeros / total


def per_layer_sparsity(model) -> dict:
    """Per-kernel fraction (0..1) of zero entries, keyed by ``layer/attr``."""
    out = {}
    for lname, attr, w in get_prunable_tensors(model):
        z = tf.math.count_nonzero(tf.equal(w, 0)).numpy()
        out[f"{lname}/{attr}"] = z / tf.size(w).numpy()
    return out


def num_params(model) -> int:
    """Total number of trainable + non-trainable weights in a model."""
    return int(np.sum([np.prod(w.shape) for w in model.trainable_weights + model.non_trainable_weights]))


def macs_of(model) -> int:
    """Analytical multiply-accumulate (MAC) count per inference.

    Computed from the layer shapes of a (quantized) Keras model. This is the
    dense-execution upper bound: it counts every weight once per output
    position and ignores both zero weights and event-driven spike sparsity.
    """
    total = 0
    for layer in model.layers:
        depthwise = getattr(layer, "depthwise_kernel", None)
        pointwise = getattr(layer, "pointwise_kernel", None)
        kernel = getattr(layer, "kernel", None)
        out = getattr(layer, "output_shape", None)
        if out is None:
            continue
        out = [int(d) for d in out[1:] if d is not None]
        if depthwise is not None:
            k_h, k_w, c_in, mult = [int(x) for x in depthwise.shape[:4]]
            h, w = out[0], out[1]
            total += h * w * c_in * mult * k_h * k_w  # depthwise part
            if pointwise is not None:  # fused separable pointwise part
                total += h * w * int(pointwise.shape[-1]) * c_in * mult
        elif kernel is not None:
            shape = [int(x) for x in kernel.shape]
            if len(shape) == 4:  # conv (incl. 1x1 pointwise)
                k_h, k_w, c_in, c_out = shape
                h, w = out[0], out[1]
                total += h * w * c_out * k_h * k_w * c_in
            elif len(shape) == 2:  # dense
                total += shape[0] * shape[1]
    return total
