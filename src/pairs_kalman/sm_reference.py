"""El mismo modelo de P1 escrito con statsmodels. SOLO para verificar nuestro código.

Ningún modelo del trabajo usa este fichero: sirve para contrastar nuestra log-verosimilitud y
nuestro arranque exacto con una implementación independiente y muy probada (el filtro de Kalman
de statsmodels, con inicialización difusa exacta de Durbin y Koopman).

Modelo (el de kalman.py):
    y1_t = (1, x_t) alpha_t + eps_t,   eps_t ~ N(0, h)
    alpha_t = alpha_{t-1} + eta_t,     eta_t ~ N(0, Q),   Q = [[q_mu, q12], [q12, q_gamma]]
"""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.statespace.mlemodel import MLEModel


class TVPReference(MLEModel):
    """Regresión con coeficientes que siguen un paseo aleatorio (time-varying parameters).

    Parámetros del modelo, en este orden: (q_mu, q_gamma, h) y, si full_Q=True, también q12
    (la covarianza de fuera de la diagonal de Q).
    """

    def __init__(self, y1, x, full_Q=False):
        y1 = np.asarray(y1, dtype=float)
        x = np.asarray(x, dtype=float)
        super().__init__(endog=y1, k_states=2, k_posdef=2)
        self.full_Q = full_Q

        # Matriz de diseño Z_t = (1, x_t): cambia cada día, así que tiene una "rebanada" por día.
        design = np.ones((1, 2, len(y1)))
        design[0, 1, :] = x
        self["design"] = design
        self["transition"] = np.eye(2)      # paseo aleatorio: alpha_t = alpha_{t-1} + eta_t
        self["selection"] = np.eye(2)

        # Arranque difuso EXACTO ("no sé nada del estado"), no el aproximado con kappa = 1e6.
        self.ssm.initialize_diffuse()
        # No se cuentan los 2 primeros días en la verosimilitud: son los que gasta el arranque.
        self.loglikelihood_burn = 2

    @property
    def param_names(self):
        names = ["q_mu", "q_gamma", "h"]
        return names + ["q12"] if self.full_Q else names

    @property
    def start_params(self):
        start = [1e-6, 1e-5, 1e-4]
        return np.array(start + [0.0] if self.full_Q else start)

    # Para que el optimizador de statsmodels trabaje en logaritmos (varianzas siempre positivas).
    def transform_params(self, unconstrained):
        constrained = np.array(unconstrained, dtype=float)
        constrained[:3] = np.exp(constrained[:3])
        return constrained

    def untransform_params(self, constrained):
        unconstrained = np.array(constrained, dtype=float)
        unconstrained[:3] = np.log(unconstrained[:3])
        return unconstrained

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        q12 = params[3] if self.full_Q else 0.0
        self["state_cov"] = np.array([[params[0], q12], [q12, params[1]]])
        self["obs_cov", 0, 0] = params[2]


def reference_loglike(y1, x, Q, h):
    """Log-verosimilitud de statsmodels en el mismo theta, con la misma convención (sin 2 días)."""
    Q = np.asarray(Q, dtype=float)
    model = TVPReference(y1, x, full_Q=True)
    return float(model.loglike([Q[0, 0], Q[1, 1], h, Q[0, 1]]))


def reference_state_after_two_days(y1, x, Q, h):
    """a_{2|2} y P_{2|2} según statsmodels, para comparar con kalman.exact_start."""
    Q = np.asarray(Q, dtype=float)
    model = TVPReference(y1, x, full_Q=True)
    with warnings.catch_warnings():
        # statsmodels avisa de que mezclar "burn" y arranque difuso exacto confunde algunos de sus
        # resúmenes (grados de libertad). Aquí solo se leen los estados filtrados: no afecta.
        warnings.simplefilter("ignore")
        res = model.filter([Q[0, 0], Q[1, 1], h, Q[0, 1]])
    return res.filtered_state[:, 1], res.filtered_state_cov[:, :, 1]
