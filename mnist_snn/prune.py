"""SNIP pruning and disconnected-neuron (chain) removal.

SNIP (Single-shot Network Pruning based on Connection Sensitivity, Lee et al.,
NeurIPS 2019) scores every connection by ``s = |w * dL/dw|`` at initialization
and keeps the top ``(1 - ratio)`` connections globally.

Unstructured zero-weights do not skip any synaptic operation on Akida 1.0, so
after SNIP pruning we additionally perform the chain-removal step described in
*Cannistraci-Hebb Spiking Neural Networks* (Hua et al., ICLR 2026): any hidden
neuron (convolutional output channel) that lost ALL of its incoming links is
physically removed, shrinking the tensor shapes and the synaptic operation
count.
"""
import numpy as np
import tensorflow as tf
import tf_keras as keras

from mnist_snn.model import build_model, get_prunable_tensors


def snip_prune(model, x, y, ratio: float):
    """One-shot SNIP pruning at initialization.

    Returns ``(masks, sparsity)`` where ``masks`` maps layer name -> attr ->
    binary mask and ``sparsity`` is the fraction of prunable weights removed.
    The pruned weights are zeroed in-place on ``model``.
    """
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    with tf.GradientTape() as tape:
        logits = model(x, training=True)
        loss = loss_fn(y, logits)
    grads = tape.gradient(loss, model.trainable_weights)
    grad_by_var = {w.name: g for w, g in zip(model.trainable_weights, grads) if g is not None}

    scores = []
    for _, _, w in get_prunable_tensors(model):
        scores.append(tf.reshape(tf.abs(w * grad_by_var[w.name]), [-1]))
    all_scores = tf.concat(scores, axis=0).numpy()
    threshold = np.quantile(all_scores, ratio)

    masks = {}
    total = kept = 0
    for lname, attr, w in get_prunable_tensors(model):
        g = grad_by_var[w.name]
        mask = tf.cast(tf.abs(w * g) >= threshold, w.dtype)
        masks.setdefault(lname, {})[attr] = mask
        w.assign(w * mask)
        total += tf.size(w).numpy()
        kept += tf.reduce_sum(mask).numpy()
    return masks, 1.0 - kept / total


def remove_disconnected_channels(model):
    """Drop hidden output channels that lost every incoming link after pruning.

    Returns ``(rebuilt_model, removed)`` where ``rebuilt_model`` has its Conv2D /
    SeparableConv2D filters reduced to the surviving channels and ``removed`` is
    ``{"conv2d": n, "separable_conv2d": m}``.
    """
    conv = model.get_layer("conv2d")
    sep = model.get_layer("separable_conv2d")
    dense = model.get_layer("dense")

    conv_k = np.asarray(conv.kernel)      # (3,3,1,32)
    dw = np.asarray(sep.depthwise_kernel)  # (3,3,32,1)
    pw = np.asarray(sep.pointwise_kernel)  # (1,1,32,64)
    dense_k = np.asarray(dense.kernel)     # (3136,10) = (7,7,64,10)

    # conv2d output channel i is disconnected when all of its 9 weights are zero.
    keep_conv = conv_k.reshape(-1, conv_k.shape[-1]).any(axis=0)  # (32,)
    # separable output channel c is disconnected when its whole pointwise column
    # is zero over the *surviving* input channels.
    pw2d = pw[0, 0]                        # (32,64)
    keep_sep = pw2d[keep_conv].any(axis=0)  # (64,)

    removed_conv = int((~keep_conv).sum())
    removed_sep = int((~keep_sep).sum())

    k1 = int(keep_conv.sum())
    k2 = int(keep_sep.sum())

    rebuilt = build_model(name="mnist_snn_sparse", conv_filters=k1, sep_filters=k2)
    rebuilt.get_layer("conv2d").kernel.assign(conv_k[..., keep_conv])
    rebuilt.get_layer("conv2d").bias.assign(np.asarray(conv.bias)[keep_conv])
    rebuilt.get_layer("separable_conv2d").depthwise_kernel.assign(dw[:, :, keep_conv, :])
    rebuilt.get_layer("separable_conv2d").pointwise_kernel.assign(
        pw2d[np.ix_(keep_conv, keep_sep)][None, None, ...]
    )
    rebuilt.get_layer("separable_conv2d").bias.assign(np.asarray(sep.bias)[keep_sep])
    rebuilt.get_layer("dense").kernel.assign(
        dense_k.reshape(7, 7, 64, 10)[:, :, keep_sep, :].reshape(-1, 10)
    )
    rebuilt.get_layer("dense").bias.assign(np.asarray(dense.bias))

    return rebuilt, {"conv2d": removed_conv, "separable_conv2d": removed_sep}


def mask_from_weights(model):
    """Masks that pin every current zero-weight at zero during training."""
    masks = {}
    for lname, attr, w in get_prunable_tensors(model):
        m = tf.cast(tf.not_equal(w, 0), w.dtype)
        masks.setdefault(lname, {})[attr] = m
    return masks


def mask_callback(model, masks):
    """Keras callback re-applying the pruning mask at the end of each epoch."""

    def _apply(epoch, logs=None):
        for lname, attrs in masks.items():
            layer = model.get_layer(lname)
            for attr, m in attrs.items():
                getattr(layer, attr).assign(getattr(layer, attr) * m)

    return keras.callbacks.LambdaCallback(on_epoch_end=_apply)
