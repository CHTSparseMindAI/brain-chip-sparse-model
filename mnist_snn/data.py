"""MNIST loading helpers."""
import numpy as np
from tf_keras.datasets import mnist


def load_mnist():
    """Load MNIST and add the channel dimension Akida expects: (N, H, W, 1)."""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    return (x_train, y_train), (x_test, y_test)
