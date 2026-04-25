"""
models/autoencoder.py
---------------------
Standard (deterministic) Autoencoder with configurable architecture.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class Encoder(keras.Model):
    """Convolutional encoder that maps input images to a latent vector."""

    def __init__(self, latent_dim: int = 16, name: str = "encoder", **kwargs):
        super().__init__(name=name, **kwargs)
        self.latent_dim = latent_dim

        # ---- Convolutional feature extractor ----
        self.conv1 = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")
        self.conv2 = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")
        self.conv3 = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")

        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.bn3 = layers.BatchNormalization()

        self.flatten = layers.Flatten()
        self.dense  = layers.Dense(latent_dim, activation="relu", name="latent_code")

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.bn1(self.conv1(x), training=training)
        x = self.bn2(self.conv2(x), training=training)
        x = self.bn3(self.conv3(x), training=training)
        x = self.flatten(x)
        return self.dense(x)

    def get_config(self):
        config = super().get_config()
        config.update({"latent_dim": self.latent_dim})
        return config


class Decoder(keras.Model):
    """Transposed-convolution decoder that maps a latent vector back to image space."""

    def __init__(
        self,
        latent_dim: int = 16,
        output_shape: tuple = (28, 28, 1),
        name: str = "decoder",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.latent_dim   = latent_dim
        self._output_shape = output_shape

        h, w, c = output_shape
        # Spatial size after 3 stride-2 convolutions
        self._init_h = h // 8
        self._init_w = w // 8

        self.dense   = layers.Dense(self._init_h * self._init_w * 128, activation="relu")
        self.reshape = layers.Reshape((self._init_h, self._init_w, 128))

        self.deconv1 = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")
        self.deconv2 = layers.Conv2DTranspose(64,  3, strides=2, padding="same", activation="relu")
        self.deconv3 = layers.Conv2DTranspose(32,  3, strides=2, padding="same", activation="relu")
        self.out     = layers.Conv2DTranspose(c,   3, padding="same", activation="sigmoid")

        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.bn3 = layers.BatchNormalization()

    def call(self, z: tf.Tensor, training: bool = False) -> tf.Tensor:
        x = self.dense(z)
        x = self.reshape(x)
        x = self.bn1(self.deconv1(x), training=training)
        x = self.bn2(self.deconv2(x), training=training)
        x = self.bn3(self.deconv3(x), training=training)
        x = self.out(x)
        target_h, target_w, _ = self._output_shape
        if x.shape[1] != target_h or x.shape[2] != target_w:
            x = tf.image.resize(x, size=(target_h, target_w))
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"latent_dim": self.latent_dim, "output_shape": self._output_shape})
        return config


class Autoencoder(keras.Model):
    """Full AE: Encoder + Decoder wired together."""

    def __init__(
        self,
        latent_dim: int = 16,
        image_shape: tuple = (28, 28, 1),
        name: str = "autoencoder",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.latent_dim  = latent_dim
        self.image_shape = image_shape

        self.encoder = Encoder(latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim, output_shape=image_shape)

        # Tracks
        self.total_loss_tracker = keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        z    = self.encoder(x, training=training)
        return self.decoder(z, training=training)

    def encode(self, x: tf.Tensor) -> tf.Tensor:
        """Return latent codes (inference, no training)."""
        return self.encoder(x, training=False)

    def decode(self, z: tf.Tensor) -> tf.Tensor:
        """Reconstruct from latent codes."""
        return self.decoder(z, training=False)

    def train_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            x_hat = self(x, training=True)
            loss  = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.binary_crossentropy(x, x_hat),
                    axis=(1, 2),
                )
            )
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.total_loss_tracker.update_state(loss)
        return {"loss": self.total_loss_tracker.result()}

    def test_step(self, data):
        x    = data[0] if isinstance(data, (tuple, list)) else data
        x_hat = self(x, training=False)
        loss  = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.binary_crossentropy(x, x_hat),
                axis=(1, 2),
            )
        )
        self.total_loss_tracker.update_state(loss)
        return {"loss": self.total_loss_tracker.result()}

    def get_config(self):
        config = super().get_config()
        config.update({"latent_dim": self.latent_dim, "image_shape": self.image_shape})
        return config
