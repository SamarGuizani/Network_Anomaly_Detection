"""
train.py
========
Rôle
    Pipeline complet d'entraînement, utilisé par l'application (bouton
    « Entraîner ») et en ligne de commande :
      1. séparer entraînement / test (split officiel NSL-KDD s'il existe,
         sinon découpage chronologique : les premiers X % pour l'entraînement) ;
      2. apprendre le prétraitement sur la partie entraînement ;
      3. garder le trafic NORMAL d'entraînement (si labels), dans l'ordre,
         découpé en séquences ; 20 % des séquences servent de validation ;
      4. entraîner le HMM gaussien (Baum-Welch), K fixé ou choisi par BIC ;
      5. vérifier notre Forward / Viterbi contre hmmlearn ;
      6. calibrer les seuils sur la validation ;
      7. sauvegarder le tout dans models/trained_model.pkl.

Utilisation
    python train.py                 # K choisi par BIC parmi 2..8
    python train.py --states 4      # K fixé
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from detection.anomaly_detection import analyze_traffic, calibrate_thresholds, evaluate
from models.hmm_model import (MODEL_PATH, describe_states, forward_log,
                              markov_dependence_check, save_bundle,
                              select_n_states, viterbi)
from preprocessing.data_preprocessing import TrafficPreprocessor, load_dataset, make_lengths

VAL_FRACTION = 0.2
TRAIN, TEST = "entraînement", "test"


def split_parts(df: pd.DataFrame, train_frac: float) -> np.ndarray:
    """'entraînement' / 'test' pour chaque ligne."""
    if "split" in df and set(df["split"].astype(str).unique()) >= {"train", "test"}:
        return np.where(df["split"].astype(str) == "train", TRAIN, TEST)
    cut = int(len(df) * train_frac)
    return np.where(np.arange(len(df)) < cut, TRAIN, TEST)


def fit_hmm_bundle(df: pd.DataFrame, numeric_cols=None, categorical_cols=None,
                   n_states: int | None = 4, candidates=range(2, 9), seq_len: int = 100,
                   train_frac: float = 0.8, normal_only: bool = True, n_iter: int = 100,
                   q_suspect: float = 0.95, q_anomaly: float = 0.99, progress=None) -> tuple[dict, np.ndarray]:
    """Entraîne le HMM sur `df` et renvoie (bundle, partie de chaque ligne)."""
    t0 = time.time()
    df = df.reset_index(drop=True)
    parts = split_parts(df, train_frac)
    train_df = df[parts == TRAIN]

    prep = TrafficPreprocessor(numeric_cols, categorical_cols).fit(train_df)

    has_labels = "is_attack" in df
    use_normal = normal_only and has_labels and (train_df["is_attack"] == 0).sum() >= 4 * seq_len
    source = train_df[train_df["is_attack"] == 0] if use_normal else train_df
    X_all = prep.transform(source)
    lengths_all = make_lengths(len(X_all), seq_len)
    if len(lengths_all) < 2:
        raise ValueError("Pas assez de données d'entraînement : réduisez la taille des séquences.")
    n_val = max(1, int(len(lengths_all) * VAL_FRACTION))
    n_fit_obs = int(lengths_all[:-n_val].sum())
    X_fit, len_fit = X_all[:n_fit_obs], lengths_all[:-n_val]
    X_val, len_val = X_all[n_fit_obs:], lengths_all[-n_val:]

    cands = [n_states] if n_states else list(candidates)
    bic_table, models = select_n_states(X_fit, len_fit, X_val, len_val, cands,
                                        n_iter=n_iter, progress=progress)
    best_k = int(bic_table.loc[bic_table["BIC"].idxmin(), "n_states"])
    model = models[best_k]

    cond_val, _, seq_val = forward_log(model, X_val, len_val)
    our_states, _ = viterbi(model, X_val, len_val)
    val_seq_scores = seq_val / len_val

    bundle = {
        "model": model,
        "preprocessor": prep,
        "feature_names": prep.feature_names_,
        "n_states": best_k,
        "seq_len": seq_len,
        "normal_only": bool(use_normal),
        "thresholds": calibrate_thresholds(cond_val, val_seq_scores, q_suspect, q_anomaly),
        "val_scores": cond_val,
        "val_seq_scores": val_seq_scores,
        "bic_table": bic_table,
        "state_table": describe_states(model, prep.feature_names_),
        "verification": {
            "forward_loglik_ours": float(cond_val.sum()),
            "forward_loglik_hmmlearn": float(model.score(X_val, len_val)),
            "viterbi_agreement": float((our_states == model.predict(X_val, len_val)).mean()),
        },
        "markov_check": markov_dependence_check(model, X_val, len_val),
        "train_info": {
            "train_connections": len(X_fit),
            "val_connections": len(X_val),
            "converged": bool(model.monitor_.converged),
            "iterations": int(model.monitor_.iter),
            "seconds": round(time.time() - t0, 1),
        },
    }
    save_bundle(bundle)
    return bundle, parts


def _print_report(bundle: dict, metrics: dict) -> None:
    print("\n=== Sélection du modèle (BIC, plus petit = meilleur) ===")
    print(bundle["bic_table"].round(3).to_string(index=False))
    print(f"\nK retenu = {bundle['n_states']} états cachés")
    print(bundle["state_table"].round(3).to_string(index=False))
    v = bundle["verification"]
    print(f"\nForward : nous {v['forward_loglik_ours']:.2f} / hmmlearn {v['forward_loglik_hmmlearn']:.2f}"
          f" ; Viterbi identique à {v['viterbi_agreement']:.2%}")
    print(f"Gain de la matrice A : {bundle['markov_check']['gain_per_obs']:+.5f} nats / connexion")
    print("\n=== Évaluation sur la partie test ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate"]:
        print(f"{k:>20}: {metrics[k]:.4f}")
    print(metrics["confusion_matrix"])
    print(metrics["by_category"].round(3))
    print(f"\nModèle sauvegardé : {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner le détecteur HMM sur NSL-KDD")
    parser.add_argument("--states", type=int, default=None, help="nombre d'états cachés (sinon BIC)")
    parser.add_argument("--seq-len", type=int, default=100)
    args = parser.parse_args()
    data = load_dataset()
    b, parts = fit_hmm_bundle(data, n_states=args.states, seq_len=args.seq_len)
    test = data[parts == TEST].reset_index(drop=True)
    _print_report(b, evaluate(analyze_traffic(b, test)))
