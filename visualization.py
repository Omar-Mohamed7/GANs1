"""
utils/visualization.py
-----------------------
All plotting helpers: reconstructions, latent spaces, generated samples,
loss curves, and denoising comparisons.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend for script runs
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

import tensorflow as tf


# ── Colour palette ────────────────────────────────────────────────────────────
_CMAP      = "viridis"
_FIG_DPI   = 150
_SAVE_DIR  = "./outputs"

import os
os.makedirs(_SAVE_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_numpy(x) -> np.ndarray:
    if isinstance(x, tf.Tensor):
        return x.numpy()
    return np.asarray(x)


def _save(fig, name: str):
    path = os.path.join(_SAVE_DIR, name)
    fig.savefig(path, dpi=_FIG_DPI, bbox_inches="tight")
    print(f"Saved → {path}")
    return path


# ── 1. Reconstruction grid ────────────────────────────────────────────────────

def plot_reconstructions(
    originals:       np.ndarray,
    reconstructions: np.ndarray,
    n:               int = 10,
    title:           str = "Reconstruction",
    save_name:       str = "reconstructions.png",
):
    """Plot n original / reconstructed pairs side-by-side."""
    originals       = _to_numpy(originals)[:n]
    reconstructions = _to_numpy(reconstructions)[:n]

    fig, axes = plt.subplots(2, n, figsize=(n * 1.6, 3.6))
    fig.patch.set_facecolor("#0d0d0d")

    for i in range(n):
        for row, img in enumerate([originals[i], reconstructions[i]]):
            ax = axes[row, i]
            ax.imshow(img.squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                label = "Original" if row == 0 else "Reconstructed"
                ax.set_ylabel(label, color="white", fontsize=9)

    fig.suptitle(title, color="white", fontsize=13, y=1.02)
    plt.tight_layout()
    _save(fig, save_name)
    plt.show()
    return fig


# ── 2. Denoising comparison ───────────────────────────────────────────────────

def plot_denoising(
    clean:   np.ndarray,
    noisy:   np.ndarray,
    denoised: np.ndarray,
    n:       int = 10,
    save_name: str = "denoising.png",
):
    """Three-row grid: clean / noisy / denoised."""
    clean    = _to_numpy(clean)[:n]
    noisy    = _to_numpy(noisy)[:n]
    denoised = _to_numpy(denoised)[:n]

    fig, axes = plt.subplots(3, n, figsize=(n * 1.6, 4.8))
    fig.patch.set_facecolor("#0d0d0d")
    rows = ["Clean", "Noisy", "Denoised"]

    for row_idx, imgs in enumerate([clean, noisy, denoised]):
        for col_idx in range(n):
            ax = axes[row_idx, col_idx]
            ax.imshow(imgs[col_idx].squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col_idx == 0:
                ax.set_ylabel(rows[row_idx], color="white", fontsize=9)

    fig.suptitle("Denoising Autoencoder", color="white", fontsize=13, y=1.02)
    plt.tight_layout()
    _save(fig, save_name)
    plt.show()
    return fig


# ── 3. 2-D Latent space scatter ───────────────────────────────────────────────

def plot_latent_2d(
    latent_codes: np.ndarray,
    labels:       np.ndarray,
    title:        str  = "Latent Space (2-D)",
    save_name:    str  = "latent_2d.png",
    use_pca:      bool = True,
):
    """
    Scatter plot of latent codes.
    If latent_dim > 2, PCA is applied to project to 2-D.
    """
    latent_codes = _to_numpy(latent_codes)
    labels       = _to_numpy(labels).astype(int)

    coords = latent_codes
    xlabel, ylabel = "z₁", "z₂"

    if latent_codes.shape[1] > 2:
        if use_pca:
            pca    = PCA(n_components=2)
            coords = pca.fit_transform(latent_codes)
            ev     = pca.explained_variance_ratio_
            xlabel = f"PC1 ({ev[0]*100:.1f}%)"
            ylabel = f"PC2 ({ev[1]*100:.1f}%)"
        else:
            coords = latent_codes[:, :2]

    n_classes = len(np.unique(labels))
    cmap      = plt.get_cmap("tab10", n_classes)

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#161616")

    sc = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=labels, cmap="tab10", vmin=-0.5, vmax=n_classes - 0.5,
        s=6, alpha=0.7, linewidths=0,
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_ticks(range(n_classes))
    cb.ax.tick_params(colors="white")
    cb.set_label("Class", color="white")

    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.tick_params(colors="white")
    ax.set_xlabel(xlabel, color="white")
    ax.set_ylabel(ylabel, color="white")
    ax.set_title(title,   color="white", fontsize=13)

    plt.tight_layout()
    _save(fig, save_name)
    plt.show()
    return fig


# ── 4. VAE latent traversal (2-D grid) ───────────────────────────────────────

def plot_latent_traversal(
    vae_model,
    n:         int   = 15,
    z_range:   float = 3.0,
    latent_dim: int  = 2,
    save_name: str   = "latent_traversal.png",
):
    """
    2-D traversal grid for VAEs with latent_dim == 2.
    Works by sweeping (z1, z2) on a uniform grid in [-z_range, z_range].
    """
    if latent_dim != 2:
        print("Latent traversal only available for 2-D latent space.")
        return

    grid  = np.linspace(-z_range, z_range, n)
    digit_size = 28          # adjust if needed
    canvas = np.zeros((digit_size * n, digit_size * n))

    for i, zi in enumerate(grid):
        for j, zj in enumerate(grid):
            z        = np.array([[zi, zj]], dtype=np.float32)
            x_hat    = vae_model.decode(tf.constant(z)).numpy()
            img      = x_hat[0].squeeze()
            canvas[i * digit_size:(i + 1) * digit_size,
                   j * digit_size:(j + 1) * digit_size] = img

    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor("#0d0d0d")
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title("VAE Latent Space Traversal (z₁ vs z₂)",
                 color="white", fontsize=13)
    _save(fig, save_name)
    plt.show()
    return fig


# ── 5. Generated samples ──────────────────────────────────────────────────────

def plot_generated_samples(
    samples:   np.ndarray,
    title:     str = "VAE Generated Samples",
    save_name: str = "generated_samples.png",
):
    """Display a grid of images sampled from the VAE prior."""
    samples = _to_numpy(samples)
    n       = len(samples)
    cols    = min(n, 8)
    rows    = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    fig.patch.set_facecolor("#0d0d0d")
    axes = np.array(axes).flatten()

    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(samples[i].squeeze(), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    fig.suptitle(title, color="white", fontsize=13)
    plt.tight_layout()
    _save(fig, save_name)
    plt.show()
    return fig


# ── 6. Loss curves ────────────────────────────────────────────────────────────

def plot_loss_curves(
    ae_history,
    vae_history,
    save_name: str = "loss_curves.png",
):
    """
    Plot training / validation loss curves for both AE and VAE.
    For the VAE, also plot recon_loss and kl_loss separately.
    """
    fig = plt.figure(figsize=(14, 5))
    fig.patch.set_facecolor("#0d0d0d")
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    for ax in axes:
        ax.set_facecolor("#161616")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.tick_params(colors="white")

    # ── AE total loss ──────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(ae_history.history["loss"],     label="train", color="#4fc3f7")
    ax.plot(ae_history.history["val_loss"], label="val",   color="#ef5350", linestyle="--")
    ax.set_title("AE Loss",      color="white")
    ax.set_xlabel("Epoch",       color="white")
    ax.set_ylabel("BCE Loss",    color="white")
    ax.legend(facecolor="#222", labelcolor="white")

    # ── VAE total loss ─────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(vae_history.history["loss"],     label="train", color="#4fc3f7")
    ax.plot(vae_history.history["val_loss"], label="val",   color="#ef5350", linestyle="--")
    ax.set_title("VAE Total Loss", color="white")
    ax.set_xlabel("Epoch",         color="white")
    ax.set_ylabel("ELBO Loss",     color="white")
    ax.legend(facecolor="#222", labelcolor="white")

    # ── VAE component losses ───────────────────────────────────────────────
    ax = axes[2]
    ax.plot(vae_history.history.get("recon_loss",     []),
            label="recon (train)", color="#a5d6a7")
    ax.plot(vae_history.history.get("val_recon_loss", []),
            label="recon (val)",   color="#a5d6a7", linestyle="--")
    ax.plot(vae_history.history.get("kl_loss",        []),
            label="KL (train)",    color="#ffcc80")
    ax.plot(vae_history.history.get("val_kl_loss",    []),
            label="KL (val)",      color="#ffcc80",   linestyle="--")
    ax.set_title("VAE Component Losses", color="white")
    ax.set_xlabel("Epoch",               color="white")
    ax.legend(facecolor="#222", labelcolor="white", fontsize=7)

    _save(fig, save_name)
    plt.show()
    return fig
