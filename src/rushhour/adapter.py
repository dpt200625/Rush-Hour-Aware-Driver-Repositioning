"""Test-time adapter: a frozen ranker's score plus standardised surprises, combined by a conditional logit.

P(candidate j is best | state) = softmax_j( theta . phi_j ),  phi = [frozen score, history, surprises] / noise scale.
theta starts from a short calibration period and is then updated online by a delayed Newton step: the labels
of decision time t enter only once every arrival window of t has closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

K = 8
TERMS = ["dest_hist_net", "inflow_surprise", "req_surprise_30", "req_surprise_60", "drop_surprise_30", "near_req_surprise"]
NAMES = ["frozen score", *TERMS]
FULL = [*TERMS, "head"]    # the final method


def design(rows: pd.DataFrame, score, terms: list[str] = TERMS) -> np.ndarray:
    """States x candidates x terms. Counts are divided by the state's Poisson noise scale, so one unit
    means one standard deviation in busy and quiet states alike."""
    volume = 2 * rows["dest_hist_req"].to_numpy("float64") - rows["dest_hist_net"].to_numpy("float64")
    scale = np.sqrt(volume.reshape(-1, K).mean(1) + 1).repeat(K)
    cols = [np.asarray(score, "float64"), *(rows[c].to_numpy("float64") / scale for c in terms)]
    x = np.stack(cols, axis=1).reshape(-1, K, len(cols))
    return x - x.mean(1, keepdims=True)


def _softmax(u: np.ndarray) -> np.ndarray:
    e = np.exp(u - u.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _grad_hess(x: np.ndarray, y: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the negative log-likelihood; y is the index of the best candidate."""
    p = _softmax(x @ theta)
    centred = x - (p[..., None] * x).sum(1, keepdims=True)
    grad = -(x[np.arange(len(y)), y] - (p[..., None] * x).sum(1)).sum(0)
    return grad, np.einsum("nk,nki,nkj->ij", p, centred, centred)


def fit(x: np.ndarray, y: np.ndarray, ridge: float = 1.0, steps: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Newton's method for the convex conditional logit; returns theta and the Hessian at the optimum."""
    theta = np.zeros(x.shape[2])
    eye = ridge * np.eye(len(theta))
    for _ in range(steps):
        g, h = _grad_hess(x, y, theta)
        theta = theta - np.linalg.solve(h + eye, g + ridge * theta)
    return theta, _grad_hess(x, y, theta)[1] + eye


def run_online(x, y, t, ready, theta, hess, forget: float) -> tuple[np.ndarray, np.ndarray]:
    """Score states in time order, updating theta with every label that is already known.

    ready[i] is the time at which the label of state i is complete. `forget` < 1 per decision time
    discounts old evidence. Returns the scores and the path of theta (one row per decision time).
    """
    theta, hess, prior = theta.copy(), hess.copy(), hess.copy()
    scores, path = np.empty(x.shape[:2]), []
    times, start = np.unique(t, return_index=True)
    stop = np.append(start[1:], len(t))
    batch_ready = np.maximum.reduceat(ready, start)
    done = 0
    for i, now in enumerate(times):
        while done < i and batch_ready[done] <= now:
            b = slice(start[done], stop[done])
            g, h = _grad_hess(x[b], y[b], theta)
            hess = forget * hess + (1 - forget) * 0.02 * prior + h
            theta = theta - np.linalg.solve(hess, g)
            done += 1
        scores[start[i]:stop[i]] = x[start[i]:stop[i]] @ theta
        path.append(theta.copy())
    return scores, np.array(path)
