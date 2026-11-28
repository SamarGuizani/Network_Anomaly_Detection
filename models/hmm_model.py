"""
hmm_model.py
============
Purpose
    Everything that is "the Hidden Markov Model":
      * build and train a Gaussian HMM  lambda = (pi, A, B)  with hmmlearn
        (Baum-Welch / EM),
      * choose the number of hidden states with the BIC,
      * compute emission probabilities b_j(o_t) = N(o_t; mu_j, Sigma_j),
      * a transparent NumPy implementation of the Forward algorithm and of the
        Viterbi algorithm (verified against hmmlearn in train.py),
      * describe the learned hidden states, save / load the trained bundle.

Connections to other files
    * preprocessing/data_preprocessing.py provides X (standardized observations)
      and `lengths` (sequence boundaries).
    * detection/anomaly_detection.py uses `forward_log` (scores) and `viterbi`
      (state path) to classify traffic.
    * train.py trains and saves models/trained_model.pkl; app.py loads it.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "trained_model.pkl"
_TINY = 1e-300


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
VAR_FLOOR = 0.1


class FlooredGaussianHMM(GaussianHMM):
    """GaussianHMM whose M-step keeps every variance >= VAR_FLOOR.

    Why: binary / one-hot features take only two values. Inside a state where
    such a feature is constant, the maximum-likelihood variance tends to 0 and
    the Gaussian density becomes a spike (log-likelihood -> +infinity). The
    floor (10% of the global variance of each standardized feature) is a simple
    regularized EM step that keeps the likelihoods comparable.
    hmmlearn's own `min_covar` is only applied at initialisation.
    """

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        self._covars_ = np.maximum(self._covars_, VAR_FLOOR)


def build_hmm(n_states: int, n_iter: int = 100, seed: int = 42) -> GaussianHMM:
    """Gaussian HMM with diagonal covariances.

    Diagonal covariances keep the number of parameters manageable
    (2*K*D emission parameters instead of K*D*(D+3)/2).
    """
    return FlooredGaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=n_iter,
        tol=1e-2,
        min_covar=VAR_FLOOR,
        random_state=seed,
    )


def train_hmm(X: np.ndarray, lengths: np.ndarray, n_states: int,
              n_iter: int = 100, seed: int = 42) -> GaussianHMM:
    """Estimate pi, A, mu, Sigma with the Baum-Welch (EM) algorithm."""
    model = build_hmm(n_states, n_iter=n_iter, seed=seed)
    model.fit(X, lengths)
    return model


def n_free_parameters(model: GaussianHMM) -> int:
    """(K-1) for pi + K(K-1) for A + K*D means + K*D variances."""
    k, d = model.n_components, model.n_features
    return (k - 1) + k * (k - 1) + 2 * k * d


def bic(model: GaussianHMM, X: np.ndarray, lengths: np.ndarray) -> float:
    """BIC = -2 log P(O | lambda) + p log N   (lower is better)."""
    return -2.0 * model.score(X, lengths) + n_free_parameters(model) * np.log(len(X))


def select_n_states(X_fit, len_fit, X_val, len_val, candidates=range(2, 9),
                    n_iter: int = 100, seed: int = 42, progress=None):
    """Train one HMM per candidate K and compare BIC and validation likelihood.

    Returns (table, models) where `models[K]` is the fitted HMM.
    """
    rows, models = [], {}
    candidates = list(candidates)
    for i, k in enumerate(candidates):
        model = train_hmm(X_fit, len_fit, k, n_iter=n_iter, seed=seed)
        models[k] = model
        rows.append({
            "n_states": k,
            "parameters": n_free_parameters(model),
            "train_loglik": model.score(X_fit, len_fit),
            "val_loglik_per_obs": model.score(X_val, len_val) / len(X_val),
            "BIC": bic(model, X_fit, len_fit),
            "converged": bool(model.monitor_.converged),
        })
        if progress:
            progress((i + 1) / len(candidates), f"K = {k} entraîné")
    return pd.DataFrame(rows), models


# --------------------------------------------------------------------------- #
# Probabilities: emission, Forward, Viterbi
# --------------------------------------------------------------------------- #
def state_variances(model: GaussianHMM) -> np.ndarray:
    """Diagonal of Sigma_j for every state, shape (K, D)."""
    return np.diagonal(model.covars_, axis1=1, axis2=2)


def emission_log_prob(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """log b_j(o_t) for every t and j, shape (T, K).

    b_j(o) = prod_d  1/sqrt(2 pi s2_jd) * exp(-(o_d - mu_jd)^2 / (2 s2_jd))
    """
    mu = model.means_                    # (K, D)
    var = state_variances(model)         # (K, D)
    diff2 = (X[:, None, :] - mu[None, :, :]) ** 2
    return -0.5 * (np.log(2 * np.pi * var)[None] + diff2 / var[None]).sum(axis=2)


def forward_log(model: GaussianHMM, X: np.ndarray, lengths: np.ndarray):
    """Scaled Forward algorithm.

    alpha_1(j)   = pi_j b_j(o_1)
    alpha_t(j)   = [sum_i alpha_{t-1}(i) a_ij] b_j(o_t)
    P(O|lambda)  = sum_j alpha_T(j)

    With scaling, c_t = P(o_t | o_1..o_{t-1}) and log P(O|lambda) = sum_t log c_t.

    Returns
        cond_loglik : (T,)   log P(o_t | o_1..t-1)  -> per-connection score
        filtered    : (T, K) P(q_t = j | o_1..o_t)   (normalized alpha)
        seq_loglik  : (n_seq,) log P(O^(s) | lambda) for each sequence
    """
    log_b = emission_log_prob(model, X)
    A, pi = model.transmat_, model.startprob_
    T, K = log_b.shape
    cond = np.empty(T)
    filtered = np.empty((T, K))
    seq_ll = np.empty(len(lengths))
    start = 0
    for s, L in enumerate(lengths):
        prev = None
        for t in range(start, start + L):
            m = log_b[t].max()
            b = np.exp(log_b[t] - m)                       # rescaled emissions
            a = (pi if prev is None else prev @ A) * b     # unnormalized alpha
            total = max(a.sum(), _TINY)
            cond[t] = np.log(total) + m                    # log c_t
            prev = a / total
            filtered[t] = prev
        seq_ll[s] = cond[start:start + L].sum()
        start += L
    return cond, filtered, seq_ll


def viterbi(model: GaussianHMM, X: np.ndarray, lengths: np.ndarray):
    """Most likely hidden-state path  q* = argmax_Q P(Q | O, lambda).

    delta_1(j) = log pi_j + log b_j(o_1)
    delta_t(j) = max_i [delta_{t-1}(i) + log a_ij] + log b_j(o_t)
    then backtrack with psi_t(j) = argmax_i [...].
    """
    log_b = emission_log_prob(model, X)
    log_a = np.log(model.transmat_ + _TINY)
    log_pi = np.log(model.startprob_ + _TINY)
    states = np.empty(len(X), dtype=int)
    total_logp = 0.0
    start = 0
    for L in lengths:
        delta = log_pi + log_b[start]
        psi = np.empty((L, model.n_components), dtype=int)
        for t in range(1, L):
            cand = delta[:, None] + log_a                  # (from i, to j)
            psi[t] = cand.argmax(axis=0)
            delta = cand.max(axis=0) + log_b[start + t]
        path = np.empty(L, dtype=int)
        path[-1] = delta.argmax()
        total_logp += delta.max()
        for t in range(L - 1, 0, -1):
            path[t - 1] = psi[t, path[t]]
        states[start:start + L] = path
        start += L
    return states, total_logp


def stationary_distribution(A: np.ndarray) -> np.ndarray:
    """pi_inf such that pi_inf A = pi_inf (left eigenvector for eigenvalue 1)."""
    vals, vecs = np.linalg.eig(A.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    return v / v.sum()


def markov_dependence_check(model: GaussianHMM, X, lengths) -> dict:
    """Does the transition matrix carry information on this data?

    Compare log P(O|lambda) with the same model whose rows of A are all replaced
    by the stationary distribution (states independent in time, i.e. a mixture
    model). A gain close to 0 means consecutive records are nearly independent.
    """
    indep = build_hmm(model.n_components)
    indep.n_features = model.n_features
    indep.startprob_ = model.startprob_
    indep.transmat_ = np.tile(stationary_distribution(model.transmat_), (model.n_components, 1))
    indep.means_ = model.means_
    indep.covars_ = state_variances(model)
    ll_hmm = model.score(X, lengths)
    ll_ind = indep.score(X, lengths)
    return {
        "loglik_hmm": ll_hmm,
        "loglik_independent": ll_ind,
        "gain_per_obs": (ll_hmm - ll_ind) / len(X),
    }


# --------------------------------------------------------------------------- #
# Interpretation
# --------------------------------------------------------------------------- #
def describe_states(model: GaussianHMM, feature_names: list[str], top: int = 3) -> pd.DataFrame:
    """Summarize each hidden state by its most distinctive mean features.

    Means are in standardized units (z-scores): +2 means "2 standard deviations
    above the average connection". The names are DESCRIPTIONS of what the model
    learned without labels, not attack types.
    """
    pi_inf = stationary_distribution(model.transmat_)
    rows = []
    for j in range(model.n_components):
        mu = pd.Series(model.means_[j], index=feature_names)
        order = mu.abs().sort_values(ascending=False).index[:top]
        desc = ", ".join(f"{'+' if mu[f] > 0 else '-'}{f}" for f in order)
        rows.append({
            "etat": f"S{j}",
            "part_long_terme": pi_inf[j],
            "auto_transition": model.transmat_[j, j],
            "duree_moyenne": 1.0 / max(1.0 - model.transmat_[j, j], 1e-12),
            "variables_distinctives": desc,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_bundle(bundle: dict, path: Path = MODEL_PATH) -> None:
    """Save the model + preprocessor + thresholds as one joblib file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path = MODEL_PATH) -> dict | None:
    return joblib.load(path) if Path(path).exists() else None
