"""
models/vae.py
-------------
Variational Autoencoder with reparameterization trick.
The encoder outputs (mu, log_var); the decoder mirrors the AE decoder.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class Sampling(layers.Layer):
    """Reparameterization trick: z = mu + eps * sigma, eps ~ N(0,I)."""

    def call(self, inputs):
        mu, log_var = inputs
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * log_var) * eps


class VAEEncoder(keras.Model):
    """Convolutional encoder that outputs (mu, log_var, z)."""

    def __init__(self, latent_dim: int = 16, name: str = "vae_encoder", **kwargs):
        super().__init__(name=name, **kwargs)
        self.latent_dim = latent_dim

        self.conv1 = layers.Conv2D(32,  3, strides=2, padding="same", activation="relu")
        self.conv2 = layers.Conv2D(64,  3, strides=2, padding="same", activation="relu")
        self.conv3 = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")

        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.bn3 = layers.BatchNormalization()

        self.flatten  = layers.Flatten()
        self.dense    = layers.Dense(256, activation="relu")

        self.mu_layer      = layers.Dense(latent_dim, name="mu")
        self.log_var_layer = layers.Dense(latent_dim, name="log_var")
        self.sampling      = Sampling(name="z")

    def call(self, x: tf.Tensor, training: bool = False):
        x = self.bn1(self.conv1(x), training=training)
        x = self.bn2(self.conv2(x), training=training)
        x = self.bn3(self.conv3(x), training=training)
        x = self.flatten(x)
        x = self.dense(x)

        mu      = self.mu_layer(x)
        log_var = self.log_var_layer(x)
        z       = self.sampling([mu, log_var])
        return mu, log_var, z

    def get_config(self):
        config = super().get_config()
        config.update({"latent_dim": self.latent_dim})
        return config


class VAEDecoder(keras.Model):
    """Transposed-convolution decoder (identical structure to AE Decoder)."""

    def __init__(
        self,
        latent_dim: int = 16,
        output_shape: tuple = (28, 28, 1),
        name: str = "vae_decoder",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.latent_dim    = latent_dim
        self._output_shape = output_shape

        h, w, c = output_shape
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


class VAE(keras.Model):
    """
    Variational Autoencoder.

    Loss = Reconstruction Loss (BCE) + β * KL Divergence
    KL  = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    """

    def __init__(
        self,
        latent_dim: int = 16,
        image_shape: tuple = (28, 28, 1),
        beta: float = 1.0,
        name: str = "vae",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.latent_dim  = latent_dim
        self.image_shape = image_shape
        self.beta        = beta

        self.encoder = VAEEncoder(latent_dim=latent_dim)
        self.decoder = VAEDecoder(latent_dim=latent_dim, output_shape=image_shape)

        # Metric trackers
        self.total_loss_tracker   = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker   = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker      = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
        ]

    # ------------------------------------------------------------------ #
    #  Forward pass                                                        #
    # ------------------------------------------------------------------ #
    def call(self, x: tf.Tensor, training: bool = False):
        mu, log_var, z = self.encoder(x, training=training)
        x_hat          = self.decoder(z,  training=training)
        return x_hat, mu, log_var

    def encode(self, x: tf.Tensor):
        """Return (mu, log_var, z) without gradient tracking."""
        return self.encoder(x, training=False)

    def decode(self, z: tf.Tensor) -> tf.Tensor:
        return self.decoder(z, training=False)

    def generate(self, n: int = 16) -> tf.Tensor:
        """Sample n images from the prior N(0,I)."""
        z = tf.random.normal(shape=(n, self.latent_dim))
        return self.decoder(z, training=False)

    # ------------------------------------------------------------------ #
    #  Loss helpers                                                        #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reconstruction_loss(x: tf.Tensor, x_hat: tf.Tensor) -> tf.Tensor:
        return tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.binary_crossentropy(x, x_hat),
                axis=(1, 2),
            )
        )

    @staticmethod
    def _kl_loss(mu: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
        return -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + log_var - tf.square(mu) - tf.exp(log_var), axis=1)
        )

    # ------------------------------------------------------------------ #
    #  Train / test steps                                                  #
    # ------------------------------------------------------------------ #
    def train_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        with tf.GradientTape() as tape:
            x_hat, mu, log_var = self(x, training=True)
            recon_loss = self._reconstruction_loss(x, x_hat)
            kl_loss    = self._kl_loss(mu, log_var)
            total_loss = recon_loss + self.beta * kl_loss

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss":       self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss":    self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        x = data[0] if isinstance(data, (tuple, list)) else data
        x_hat, mu, log_var = self(x, training=False)
        recon_loss = self._reconstruction_loss(x, x_hat)
        kl_loss    = self._kl_loss(mu, log_var)
        total_loss = recon_loss + self.beta * kl_loss

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss":       self.total_loss_tracker.result(),
            "recon_loss": self.recon_loss_tracker.result(),
            "kl_loss":    self.kl_loss_tracker.result(),
        }

    def get_config(self):
        config = super().get_config()
        config.update({
            "latent_dim":  self.latent_dim,
            "image_shape": self.image_shape,
            "beta":        self.beta,
        })
        return config
