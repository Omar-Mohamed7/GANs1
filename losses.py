"""
training/losses.py
------------------
Standalone loss functions (also usable outside the model .train_step).
"""

import tensorflow as tf
from tensorflow import keras


def reconstruction_loss_bce(x: tf.Tensor, x_hat: tf.Tensor) -> tf.Tensor:
    """Binary Cross-Entropy summed over spatial dims, averaged over batch."""
    return tf.reduce_mean(
        tf.reduce_sum(
            keras.losses.binary_crossentropy(x, x_hat),
            axis=(1, 2),
        )
    )


def reconstruction_loss_mse(x: tf.Tensor, x_hat: tf.Tensor) -> tf.Tensor:
    """MSE reconstruction loss (alternative)."""
    return tf.reduce_mean(tf.reduce_sum(tf.square(x - x_hat), axis=(1, 2, 3)))


def kl_divergence_loss(mu: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
    """
    KL divergence between N(mu, sigma^2) and N(0,1).
    KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    """
    return -0.5 * tf.reduce_mean(
        tf.reduce_sum(1.0 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
    )


def vae_loss(
    x: tf.Tensor,
    x_hat: tf.Tensor,
    mu: tf.Tensor,
    log_var: tf.Tensor,
    beta: float = 1.0,
):
    """Combined VAE ELBO loss."""
    recon = reconstruction_loss_bce(x, x_hat)
    kl    = kl_divergence_loss(mu, log_var)
    return recon + beta * kl, recon, kl
