"""
utils/data_loader.py
--------------------
tf.data pipeline for the course dataset.

Expected dataset layout (after mounting Google Drive):
    DATA_PATH/
        train/   (images or .npy array)
        test/    (images or .npy array)

If the dataset is not yet available the loader falls back to MNIST so
the rest of the pipeline can be developed and tested locally.
"""

from __future__ import annotations

import os
import zipfile
import numpy as np
import tensorflow as tf
from typing import Tuple

# ── Dataset paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ZIP_PATH = os.path.join(PROJECT_ROOT, "medical-mnist.zip")
DEFAULT_EXTRACT_DIR = os.path.join(PROJECT_ROOT, "medical-mnist")
DATA_PATH = os.environ.get("DATA_PATH", DEFAULT_EXTRACT_DIR)
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_SIZE   = (28, 28)   # adjust to your dataset
BATCH_SIZE   = 64
BUFFER_SIZE  = 10_000
AUTOTUNE     = tf.data.AUTOTUNE
RANDOM_SEED  = 42

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ── Preprocessing ─────────────────────────────────────────────────────────────

def _preprocess(image: tf.Tensor) -> tf.Tensor:
    """Cast to float32, normalise to [0, 1], ensure channel dim."""
    image = tf.cast(image, tf.float32) / 255.0
    if image.shape.rank == 2:
        image = tf.expand_dims(image, axis=-1)       # (H, W) → (H, W, 1)
    image = tf.image.resize(image, IMAGE_SIZE)
    return image


def _augment(image: tf.Tensor) -> tf.Tensor:
    """Light augmentation for training (random horizontal flip)."""
    image = tf.image.random_flip_left_right(image)
    return image


def _has_images(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    for name in os.listdir(path):
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate) and name.lower().endswith(_IMAGE_EXTS):
            return True
    return False


def _looks_like_class_root(path: str) -> bool:
    """Check if path contains class subdirectories with images."""
    if not os.path.isdir(path):
        return False

    child_dirs = [
        os.path.join(path, d)
        for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d))
    ]
    if len(child_dirs) < 2:
        return False

    dirs_with_images = sum(1 for d in child_dirs if _has_images(d))
    return dirs_with_images >= 2


def _find_class_root(start_path: str, max_depth: int = 3) -> str | None:
    """Find a directory that matches image_dataset_from_directory layout."""
    if _looks_like_class_root(start_path):
        return start_path

    start_depth = start_path.rstrip(os.sep).count(os.sep)
    for root, dirs, _ in os.walk(start_path):
        depth = root.rstrip(os.sep).count(os.sep) - start_depth
        if depth > max_depth:
            dirs[:] = []
            continue
        if _looks_like_class_root(root):
            return root
    return None


def _extract_zip_if_needed(zip_path: str, extract_to: str) -> str:
    """Extract dataset zip only when target folder does not already exist."""
    if os.path.isdir(extract_to) and any(os.scandir(extract_to)):
        return extract_to

    os.makedirs(extract_to, exist_ok=True)
    print(f"Extracting dataset from '{zip_path}' to '{extract_to}' ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    return extract_to


def _resolve_medical_mnist_root(data_path: str) -> str | None:
    """Resolve a valid class-root directory for Medical MNIST, if available."""
    candidate_paths = []

    if data_path:
        if data_path.lower().endswith(".zip") and os.path.exists(data_path):
            extract_to = os.path.splitext(data_path)[0]
            candidate_paths.append(_extract_zip_if_needed(data_path, extract_to))
        elif os.path.isdir(data_path):
            candidate_paths.append(data_path)

    if os.path.exists(DEFAULT_ZIP_PATH):
        candidate_paths.append(
            _extract_zip_if_needed(DEFAULT_ZIP_PATH, DEFAULT_EXTRACT_DIR)
        )

    for path in candidate_paths:
        root = _find_class_root(path)
        if root:
            return root
    return None


def _build_image_ds(
    ds: tf.data.Dataset,
    augment: bool,
    batch_size: int,
) -> tf.data.Dataset:
    """Convert a labeled image dataset into an unlabeled model-ready pipeline."""
    ds = ds.map(lambda images, labels: images, num_parallel_calls=AUTOTUNE)
    ds = ds.map(_preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=AUTOTUNE)
    if batch_size != ds.element_spec.shape[0]:
        ds = ds.unbatch().batch(batch_size, drop_remainder=True)
    return ds.prefetch(AUTOTUNE)


def _load_medical_mnist_datasets(
    image_root: str,
    batch_size: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Load Medical MNIST from class folders and return image-only datasets."""
    train_raw = tf.keras.utils.image_dataset_from_directory(
        image_root,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        validation_split=0.2,
        subset="training",
        seed=RANDOM_SEED,
        shuffle=True,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        image_root,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        validation_split=0.2,
        subset="validation",
        seed=RANDOM_SEED,
        shuffle=False,
    )

    train_ds = _build_image_ds(train_raw, augment=True, batch_size=batch_size)
    val_ds = _build_image_ds(val_raw, augment=False, batch_size=batch_size)
    return train_ds, val_ds


# ── Dataset builders ─────────────────────────────────────────────────────────

def _numpy_to_dataset(
    x: np.ndarray,
    augment: bool = False,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(x)
    ds = ds.map(_preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=AUTOTUNE)
    ds = (
        ds
        .shuffle(BUFFER_SIZE)
        .batch(batch_size, drop_remainder=True)
        .prefetch(AUTOTUNE)
    )
    return ds


def load_course_dataset(
    data_path: str = DATA_PATH,
    batch_size: int = BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tuple]:
    """
    Load the course-provided dataset from *data_path*.

    Returns
    -------
    train_ds, val_ds, image_shape  (H, W, C)
    """

    train_npy = os.path.join(data_path, "train.npy")
    test_npy  = os.path.join(data_path, "test.npy")

    if os.path.exists(train_npy) and os.path.exists(test_npy):
        x_train = np.load(train_npy)
        x_test  = np.load(test_npy)
        print(f"Loaded course dataset: train={x_train.shape}, test={x_test.shape}")
        train_ds = _numpy_to_dataset(x_train, augment=True, batch_size=batch_size)
        val_ds = _numpy_to_dataset(x_test, augment=False, batch_size=batch_size)
    else:
        medical_root = _resolve_medical_mnist_root(data_path)
        if medical_root:
            print(f"Loaded Medical MNIST from '{medical_root}'")
            train_ds, val_ds = _load_medical_mnist_datasets(medical_root, batch_size)
        else:
            # ── Fallback: MNIST for local development ──────────────────────
            print(
                f"[WARNING] No dataset found at '{data_path}', and no usable "
                "Medical MNIST zip/folder was detected.\n"
                "          Falling back to MNIST for local development."
            )
            (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
            train_ds = _numpy_to_dataset(x_train, augment=True, batch_size=batch_size)
            val_ds = _numpy_to_dataset(x_test, augment=False, batch_size=batch_size)

    # Infer image_shape from one batch
    sample_batch = next(iter(train_ds))
    image_shape  = tuple(sample_batch.shape[1:])   # (H, W, C)

    return train_ds, val_ds, image_shape


def load_noisy_dataset(
    data_path: str = DATA_PATH,
    noise_factor: float = 0.3,
    batch_size: int = BATCH_SIZE,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tuple]:
    """
    Same as load_course_dataset but returns (noisy, clean) pairs for denoising.
    """

    train_clean, val_clean, _ = load_course_dataset(
        data_path=data_path,
        batch_size=batch_size,
    )

    def _add_noise_pairs(ds: tf.data.Dataset, shuffle: bool) -> tf.data.Dataset:
        def _add_noise(image):
            noisy = image + noise_factor * tf.random.normal(shape=tf.shape(image))
            noisy = tf.clip_by_value(noisy, 0.0, 1.0)
            return noisy, image

        ds = ds.map(_add_noise, num_parallel_calls=AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(BUFFER_SIZE)
        return ds.prefetch(AUTOTUNE)

    train_ds = _add_noise_pairs(train_clean, shuffle=True)
    val_ds = _add_noise_pairs(val_clean, shuffle=False)

    sample_batch  = next(iter(train_ds))
    image_shape   = tuple(sample_batch[0].shape[1:])

    return train_ds, val_ds, image_shape
