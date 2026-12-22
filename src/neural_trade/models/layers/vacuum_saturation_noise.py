"""VacuumSaturationNoise layer (moved from model.py in Phase B6), and the vacuum_overflow head's
``signal_energy`` form (NT-126)."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

#: ``Config.VAC_OVERFLOW_FORM`` values (NT-126): ``overflow`` is the head the models build inline (the
#: energy of the noise-filled projection above E_max), ``signal_energy`` is :func:`vacuum_signal_energy`
VAC_OVERFLOW_FORMS = ("overflow", "signal_energy")


def vacuum_signal_energy(h_perp):
    """``[B, 1]``: the per-window energy ``q = mean_d h^2`` of the T-perp projection ``h_perp`` taken BEFORE
    the vacuum noise (``Config.VAC_OVERFLOW_FORM: signal_energy``, NT-126), the vacuum_overflow head of that form.

    ``h_perp`` is a tanh output, so ``q`` lies in [0, 1). It is smooth and holds no noise, so autodiff gives its
    exact gradient (the overflow head's noise level is under ``stop_gradient``, which made autodiff disagree in
    sign with a finite difference), and it is the same at ``training=True`` and ``training=False`` (the overflow
    head is 0 at inference). A window whose ``q`` is not finite gets 0, as in the overflow head."""
    h = tf.cast(h_perp, tf.float32)
    q = tf.reduce_mean(tf.square(h), axis=1, keepdims=True)
    return tf.where(tf.math.is_finite(q), q, tf.zeros_like(q))


class VacuumSaturationNoise(layers.Layer):
    """Vacuum Saturation Noise layer for the T_⊥ perpendicular subspace.

    Maintains maximum vacuum kernel energy density at all times:
        natural_noise + artificial_noise = VACUUM_E_MAX (per dimension)

    During training:
    1. Measure actual per-dimension energy:  energy[d] = mean(h²[:, d])   [T_PERP_DIM]
    2. Compute deficit:                      deficit[d] = relu(E_max - energy[d])
    3. Inject calibrated Gaussian noise:     noise ~ N(0, stop_grad(sqrt(deficit + ε)))
    4. Return h + noise  (saturated subspace)

    The noise is stop-gradient w.r.t. the deficit measurement so the network learns to
    fill the vacuum with real signal rather than chasing the artificial noise level.

    During inference (training=False): pass-through (deterministic predictions).

    The per-sample mean energy above E_max (computed downstream as a Lambda layer)
    is the observable T_⊥ overflow intensity — proportional to the fraction of the
    prediction residual that lives in the hidden perpendicular subspace. With
    ``Config.VAC_OVERFLOW_FORM: signal_energy`` (NT-126) the head reads this layer's
    INPUT instead (:func:`vacuum_signal_energy`); the noise then feeds only ``t_perp_magnitude``.
    """

    def __init__(self, e_max=1.0, eps=1e-8, seeded=False, **kwargs):
        super().__init__(**kwargs)
        self.e_max = float(e_max)
        self.eps   = float(eps)
        # seeded (NT-092, Config.SEEDED_STOCHASTIC_LAYERS, default False): tf.random.normal below is
        # otherwise TF's legacy stateful random op, whose per-op state advances on every call and
        # cannot be reset from Python - fine for one training run, wrong for screen phase 2's reused
        # model (a later trial's noise draws would continue an earlier trial's stream instead of
        # starting from its own seed). When True, a per-layer tf.random.Generator (a plain attribute,
        # not tracked as a weight - the same pattern Keras's own Dropout uses) replaces it;
        # training/reset.reset_stateful_rngs finds and resets it exactly like a Dropout layer's own
        # generator. False (default) is bit-for-bit the pre-NT-092 behaviour.
        self.seeded = bool(seeded)
        self._generator = tf.random.Generator.from_seed(0) if self.seeded else None

    def call(self, h_perp, training=None):
        if not training:
            return h_perp

        # h_perp: [B, T_PERP_DIM], values in (-1, 1) due to upstream tanh
        h = tf.cast(h_perp, tf.float32)

        # Batch-level per-dimension energy measurement
        energy_per_dim = tf.reduce_mean(tf.square(h), axis=0)          # [T_PERP_DIM]

        # Deficit = how much energy is missing to reach E_max per dim
        deficit = tf.nn.relu(
            tf.constant(self.e_max, dtype=tf.float32) - energy_per_dim
        )                                                                # [T_PERP_DIM]

        # Stop-gradient: noise level is treated as a constant forcing signal,
        # not a target the network learns to game by minimising deficit.
        noise_std = tf.stop_gradient(
            tf.sqrt(deficit + tf.constant(self.eps, dtype=tf.float32))
        )                                                                # [T_PERP_DIM]

        if self._generator is not None:
            noise = self._generator.normal(shape=tf.shape(h), dtype=tf.float32)
        else:
            noise = tf.random.normal(shape=tf.shape(h), dtype=tf.float32)  # [B, T_PERP_DIM]
        return h + noise * noise_std                                    # broadcast over B

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'e_max': self.e_max, 'eps': self.eps, 'seeded': self.seeded})
        return cfg
