"""
training/trainer.py
-------------------
High-level Trainer that wraps model.fit() and records history for plots.
"""

from __future__ import annotations

import os
import tensorflow as tf
from tensorflow import keras
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainConfig:
    epochs:       int   = 30
    learning_rate: float = 1e-3
    checkpoint_dir: str = "./checkpoints"
    log_dir:        str = "./logs"


class Trainer:
    """Generic trainer for AE and VAE models."""

    def __init__(self, model: keras.Model, config: TrainConfig):
        self.model  = model
        self.config = config
        self.history = None

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate)
        )

    def _callbacks(self) -> list:
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.log_dir,        exist_ok=True)

        return [
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(
                    self.config.checkpoint_dir,
                    f"{self.model.name}_best.weights.h5",
                ),
                save_weights_only=True,
                save_best_only=True,
                monitor="val_loss",
                verbose=0,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                verbose=1,
            ),
            keras.callbacks.TensorBoard(
                log_dir=os.path.join(self.config.log_dir, self.model.name),
                histogram_freq=1,
            ),
        ]

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds:   tf.data.Dataset,
    ) -> keras.callbacks.History:
        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=self._callbacks(),
        )
        return self.history

    def load_best_weights(self):
        path = os.path.join(
            self.config.checkpoint_dir,
            f"{self.model.name}_best.weights.h5",
        )
        if os.path.exists(path):
            self.model.load_weights(path)
            print(f"Loaded best weights from {path}")
        else:
            print(f"No checkpoint found at {path}")
