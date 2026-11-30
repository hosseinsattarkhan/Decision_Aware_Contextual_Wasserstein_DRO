"""Predictors, Wasserstein robust action values, and training objectives.

* ``fit_nll``: softmax predictor fitted by (ridge-penalized) negative log-likelihood.
* ``fit_da``:  decision-aware predictor: realized cost of a soft policy over robust
  action values plus an NLL term (alpha) and the same ridge penalty.
* ``prepare`` / ``robust_cost``: exact finite-support Wasserstein robust cost of each
  action as the lower envelope of affine functions of the predicted distribution q
  (finite-dimensional dual; breakpoints in the dual variable eta).
"""
import numpy as np
from scipy.optimize import minimize

RIDGE = 0.0005          # lambda: ridge penalty on the weight matrix (both objectives)


def softmax(a):
    a = a - np.max(a, axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def features(z):
    return np.column_stack([np.ones(len(z)), z])


def truth(z, shift):
    """True conditional scenario probabilities."""
    return softmax(np.column_stack([2.8 * z - shift, -2.8 * z + shift, np.full(len(z), -0.35)]))


def fit_nll(X, y):
    n = len(y)
    Y = np.eye(3)[y]

    def f(w):
        W = w.reshape(2, 3)
        q = softmax(X @ W)
        value = -np.mean(np.log(q[np.arange(n), y] + 1e-15)) + RIDGE * np.sum(W * W)
        grad = X.T @ (q - Y) / n + 2 * RIDGE * W
        return float(value), grad.ravel()

    r = minimize(f, np.zeros(6), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return r.x.reshape(2, 3), r.fun


def prepare(C, D, rho):
    """Affine pieces (slopes, intercepts) of the robust cost of every action."""
    A = C.shape[0]
    sl, inter, maxk = [], [], 0
    for a in range(A):
        v = C[a]
        lam = [0.0]
        for i in range(3):
            for j in range(3):
                for k in range(j + 1, 3):
                    den = D[i, j] - D[i, k]
                    if abs(den) > 1e-12:
                        z = (v[j] - v[k]) / den
                        if z >= 0 and np.isfinite(z):
                            lam.append(float(z))
        lam = np.unique(np.array(lam))
        sl.append(np.max(v[None, None, :] - lam[:, None, None] * D[None, :, :], axis=2))
        inter.append(lam * rho)
        maxk = max(maxk, len(lam))
    slopes = np.zeros((A, maxk, 3))
    ints = np.full((A, maxk), 1e9)
    for a in range(A):
        slopes[a, :len(sl[a])] = sl[a]
        ints[a, :len(inter[a])] = inter[a]
    return slopes, ints


def robust_cost(q, prep):
    slopes, ints = prep
    scores = np.einsum("ns,aks->nak", q, slopes, optimize=True) + ints[None, :, :]
    return np.min(scores, axis=2)


def decision(q, prep):
    return np.argmin(robust_cost(q, prep), axis=1)


def fit_da(X, y, C, prep, tau, alpha=0.05):
    n = len(y)
    Y = np.eye(3)[y]
    actual = C[:, y].T
    slopes, ints = prep

    def f(w):
        W = w.reshape(2, 3)
        q = softmax(X @ W)
        scores = np.einsum("ns,aks->nak", q, slopes, optimize=True) + ints[None, :, :]
        arg = np.argmin(scores, axis=2)
        r = np.take_along_axis(scores, arg[:, :, None], axis=2)[:, :, 0]
        p = softmax(-r / tau)
        L = np.mean(np.sum(p * actual, axis=1))
        nll = -np.mean(np.log(q[np.arange(n), y] + 1e-15))
        avg = np.sum(p * actual, axis=1, keepdims=True)
        dr = -p * (actual - avg) / (tau * n)
        slope = np.take_along_axis(np.broadcast_to(slopes[None], (n, *slopes.shape)),
                                   arg[:, :, None, None], axis=2)[:, :, 0, :]
        dq = np.einsum("na,nas->ns", dr, slope, optimize=True)
        gradlog = q * (dq - np.sum(q * dq, axis=1, keepdims=True)) + alpha * (q - Y) / n
        return float(L + alpha * nll + RIDGE * np.sum(W * W)), (X.T @ gradlog + 2 * RIDGE * W).ravel()

    res = minimize(f, np.zeros(6), method="L-BFGS-B", jac=True,
                   options={"maxiter": 110, "ftol": 1e-8})
    return res.x.reshape(2, 3), float(res.fun), bool(res.success)
