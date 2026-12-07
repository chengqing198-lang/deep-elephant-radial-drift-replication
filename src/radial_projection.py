"""Ring-mean-centered angular residual projection (Equation 3) and saturation diagnostics."""
from __future__ import annotations

import numpy as np


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return s if keepdims else np.squeeze(s, axis=axis)


def project_angular_residual(
    base_logp: np.ndarray,
    raw_delta: np.ndarray,
    valid_mask: np.ndarray,
    *,
    bound_scale: float = 4.0,
    ring_mean_center: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Project angular logits within each discrete step-length ring while preserving base ring mass.

    Parameters
    ----------
    base_logp : ndarray of shape (R, A)
        Base log-probabilities over R radial rings and A azimuth sectors.
    raw_delta : ndarray of shape (R, A)
        Unconstrained directional residual logits emitted by the neural head.
    valid_mask : ndarray of shape (R, A), bool
        True for admissible directional sectors in each ring.
    bound_scale : float
        Smooth hyperbolic-tangent amplitude scale M > 0.
    ring_mean_center : bool
        If True, subtract valid-sector ring mean before applying M * tanh(./M).

    Returns
    -------
    logp_out : ndarray of shape (R, A)
        Projected log-probabilities (-inf on invalid cells).
    health : dict
        Diagnostic health metrics: within_ring_std, max_abs_logit_diff,
        saturation_frac, and max_ring_mass_err.
    """
    base_logp = np.asarray(base_logp, dtype=np.float64)
    raw_delta = np.asarray(raw_delta, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    out = np.full_like(base_logp, -np.inf, dtype=np.float64)

    stds: list[float] = []
    diffs: list[float] = []
    sat_flags: list[np.ndarray] = []
    mass_errs: list[float] = []

    for r in range(base_logp.shape[0]):
        m = valid_mask[r]
        if not np.any(m):
            continue
        b = base_logp[r, m]
        d = raw_delta[r, m]
        d_eff = d - float(np.mean(d)) if ring_mean_center else d
        t = np.tanh(d_eff / bound_scale)
        d_hat = bound_scale * t
        lse_base = float(_logsumexp(b))
        lse_adj = float(_logsumexp(b + d_hat))
        lp_new = b + d_hat - lse_adj + lse_base
        out[r, m] = lp_new

        stds.append(float(np.std(d_hat)))
        diffs.append(float(np.max(np.abs(lp_new - b))))
        sat_flags.append(np.abs(t) >= 0.99)
        mass_errs.append(float(abs(np.sum(np.exp(lp_new)) - np.sum(np.exp(b)))))

    sat_all = np.concatenate(sat_flags) if sat_flags else np.array([False])
    health = {
        "within_ring_std": float(np.mean(stds)) if stds else 0.0,
        "max_abs_logit_diff": float(np.max(diffs)) if diffs else 0.0,
        "saturation_frac": float(np.mean(sat_all)),
        "max_ring_mass_err": float(np.max(mass_errs)) if mass_errs else 0.0,
    }
    return out, health
