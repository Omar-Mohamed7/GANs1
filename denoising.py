"""
utils/denoising.py
------------------
Noise injection helpers and a convenience wrapper for evaluating
any encoder-decoder model as a denoising autoencoder.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def add_gaussian_noise(
    images: np.ndarray | tf.Tensor,
    noise_factor: float = 0.3,
    clip: bool = True,
) -> np.ndarray:
    """
    Add zero-mean Gaussian noise to a batch of images.

    Parameters
    ----------
    images       : (N, H, W, C) array in [0, 1]
    noise_factor : standard deviation of the Gaussian noise
    clip         : whether to clip output to [0, 1]
    """
    images = np.asarray(images, dtype=np.float32)
    noisy  = images + noise_factor * np.random.randn(*images.shape).astype(np.float32)
    if clip:
        noisy = np.clip(noisy, 0.0, 1.0)
    return noisy


def add_salt_pepper_noise(
    images: np.ndarray,
    amount: float = 0.05,
) -> np.ndarray:
    """Replace `amount` fraction of pixels with 0 or 1 at random."""
    images  = np.copy(np.asarray(images, dtype=np.float32))
    n_total = images.size
    n_salt  = int(n_total * amount / 2)
    n_pepper = n_salt

    coords = tuple(np.random.randint(0, s, n_salt) for s in images.shape)
    images[coords] = 1.0

    coords = tuple(np.random.randint(0, s, n_pepper) for s in images.shape)
    images[coords] = 0.0

    return images


def denoise(
    model,
    noisy_images: np.ndarray | tf.Tensor,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Run noisy images through an AE / VAE and return denoised reconstructions.

    Works for both Autoencoder (returns tensor) and VAE (returns (x_hat, mu, lv)).
    """
    noisy_images = np.asarray(noisy_images, dtype=np.float32)
    results = []

    for start in range(0, len(noisy_images), batch_size):
        batch = tf.constant(noisy_images[start : start + batch_size])
        out   = model(batch, training=False)
        if isinstance(out, (tuple, list)):
            out = out[0]          # VAE returns (x_hat, mu, log_var)
        results.append(out.numpy())

    return np.concatenate(results, axis=0)
