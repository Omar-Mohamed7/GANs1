"""
main.py
-------
End-to-end entry point for local execution.
For Google Colab use the notebook at notebooks/experiment.ipynb instead.
"""

import os
import numpy as np
import tensorflow as tf

from autoencoder import Autoencoder
from vae import VAE
from trainer import Trainer, TrainConfig
from data_loader import (
    load_course_dataset,
    load_noisy_dataset,
)
from visualization import (
    plot_reconstructions,
    plot_denoising,
    plot_latent_2d,
    plot_latent_traversal,
    plot_generated_samples,
    plot_loss_curves,
)
from denoising import (
    add_gaussian_noise,
    denoise,
)

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
LATENT_DIM  = 16
BETA        = 1.0      # β-VAE weight (1 = standard VAE)
EPOCHS      = 30
LR          = 1e-3
BATCH_SIZE  = 64

TRAIN_CFG = TrainConfig(
    epochs        = EPOCHS,
    learning_rate = LR,
    checkpoint_dir = "./checkpoints",
    log_dir        = "./logs",
)


def main():
    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[1/6] Loading dataset …")
    train_ds, val_ds, image_shape = load_course_dataset(batch_size=BATCH_SIZE)
    print(f"      Image shape: {image_shape}")

    # Grab a numpy batch for visualisation
    sample_batch = np.concatenate(
        [b.numpy() for b in val_ds.take(2)], axis=0
    )[:64]

    # ── 2. Train AE ───────────────────────────────────────────────────────────
    print("\n[2/6] Training Autoencoder …")
    ae = Autoencoder(latent_dim=LATENT_DIM, image_shape=image_shape)
    ae_trainer = Trainer(ae, TRAIN_CFG)
    ae_history = ae_trainer.train(train_ds, val_ds)

    # ── 3. Train VAE ──────────────────────────────────────────────────────────
    print("\n[3/6] Training VAE …")
    vae = VAE(latent_dim=LATENT_DIM, image_shape=image_shape, beta=BETA)
    vae_trainer = Trainer(vae, TRAIN_CFG)
    vae_history = vae_trainer.train(train_ds, val_ds)

    # ── 4. Visualise reconstructions ──────────────────────────────────────────
    print("\n[4/6] Generating visualisations …")

    ae_recon  = ae(tf.constant(sample_batch), training=False).numpy()
    vae_recon = vae(tf.constant(sample_batch), training=False)[0].numpy()

    plot_reconstructions(sample_batch, ae_recon,  title="AE Reconstructions",
                         save_name="ae_reconstructions.png")
    plot_reconstructions(sample_batch, vae_recon, title="VAE Reconstructions",
                         save_name="vae_reconstructions.png")

    # ── 5. Latent space ───────────────────────────────────────────────────────
    # Collect labels if available (MNIST fallback includes them)
    all_z_ae, all_z_vae, all_labels = [], [], []
    for batch in val_ds.take(20):
        imgs = batch if not isinstance(batch, (tuple, list)) else batch[0]
        z_ae  = ae.encode(imgs).numpy()
        mu, _, _ = vae.encode(imgs)
        z_vae = mu.numpy()
        all_z_ae.append(z_ae)
        all_z_vae.append(z_vae)
        # Dummy labels (no class info in the unlabelled pipeline)
        all_labels.append(np.zeros(len(imgs), dtype=int))

    z_ae_all    = np.concatenate(all_z_ae)
    z_vae_all   = np.concatenate(all_z_vae)
    labels_all  = np.concatenate(all_labels)

    plot_latent_2d(z_ae_all,  labels_all, title="AE Latent Space",
                   save_name="ae_latent_2d.png")
    plot_latent_2d(z_vae_all, labels_all, title="VAE Latent Space (μ)",
                   save_name="vae_latent_2d.png")

    # ── 6. Generation, denoising, loss curves ─────────────────────────────────
    generated = vae.generate(n=32).numpy()
    plot_generated_samples(generated, save_name="vae_generated.png")

    noisy = add_gaussian_noise(sample_batch, noise_factor=0.3)
    ae_denoised  = denoise(ae,  noisy)
    vae_denoised = denoise(vae, noisy)

    plot_denoising(sample_batch, noisy, ae_denoised,
                   save_name="ae_denoising.png")
    plot_denoising(sample_batch, noisy, vae_denoised,
                   save_name="vae_denoising.png")

    plot_loss_curves(ae_history, vae_history, save_name="loss_curves.png")

    print("\n✓ All outputs saved to ./outputs/")


if __name__ == "__main__":
    main()
