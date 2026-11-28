"""
train.py
========
Purpose
    End-to-end training pipeline (also called by the Streamlit app):
      1. load NSL-KDD (data/network_traffic.csv), fit the preprocessor,
      2. keep NORMAL training connections, in their original order, cut them
         into sequences, hold out the last 20% of sequences for validation,
      3. choose K (number of hidden states) with the BIC, or use a given K,
      4. verify our NumPy Forward / Viterbi against hmmlearn,
      5. calibrate anomaly thresholds on the validation sequences,
      6. evaluate on the official KDDTest+ split (never seen in training),
      7. save everything to models/trained_model.pkl.

Usage
    python train.py                 # BIC selection over K = 2..8
    python train.py --states 4      # fixed number of hidden states
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from detection.anomaly_detection import analyze_traffic, calibrate_thresholds, evaluate
from models.hmm_model import (MODEL_PATH, describe_states, forward_log,
                              markov_dependence_check, save_bundle,
                              select_n_states, viterbi)
from preprocessing.data_preprocessing import (TrafficPreprocessor, load_dataset,
                                              make_lengths)

SEQ_LEN = 100
VAL_FRACTION = 0.2


def run_training(n_states: int | None = None, candidates=range(2, 9), seq_len: int = SEQ_LEN,
                 normal_only: bool = True, n_iter: int = 100, progress=None) -> dict:
    t0 = time.time()
    df = load_dataset()
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    # 1. preprocessing: parameters learned on the training split only
    prep = TrafficPreprocessor().fit(train_df)

    # 2. training sequences (file order preserved)
    fit_source = train_df[train_df["label"] == "normal"] if normal_only else train_df
    X_all = prep.transform(fit_source)
    lengths_all = make_lengths(len(X_all), seq_len)
    n_val_seq = max(1, int(len(lengths_all) * VAL_FRACTION))
    n_fit_obs = int(lengths_all[:-n_val_seq].sum())
    X_fit, len_fit = X_all[:n_fit_obs], lengths_all[:-n_val_seq]
    X_val, len_val = X_all[n_fit_obs:], lengths_all[-n_val_seq:]

    # 3. model selection / training (Baum-Welch)
    cands = [n_states] if n_states else list(candidates)
    bic_table, models = select_n_states(X_fit, len_fit, X_val, len_val, cands,
                                        n_iter=n_iter, progress=progress)
    best_k = int(bic_table.loc[bic_table["BIC"].idxmin(), "n_states"])
    model = models[best_k]

    # 4. sanity check of our own algorithms against hmmlearn
    cond_val, _, seq_val = forward_log(model, X_val, len_val)
    our_states, _ = viterbi(model, X_val, len_val)
    verification = {
        "forward_loglik_ours": float(cond_val.sum()),
        "forward_loglik_hmmlearn": float(model.score(X_val, len_val)),
        "viterbi_agreement": float((our_states == model.predict(X_val, len_val)).mean()),
    }

    # 5. thresholds from NORMAL validation traffic
    val_seq_scores = seq_val / len_val
    thresholds = calibrate_thresholds(cond_val, val_seq_scores)

    bundle = {
        "model": model,
        "preprocessor": prep,
        "feature_names": prep.feature_names_,
        "n_states": best_k,
        "seq_len": seq_len,
        "normal_only": normal_only,
        "thresholds": thresholds,
        "val_scores": cond_val,
        "val_seq_scores": val_seq_scores,
        "bic_table": bic_table,
        "state_table": describe_states(model, prep.feature_names_),
        "verification": verification,
        "markov_check": markov_dependence_check(model, X_val, len_val),
        "train_info": {
            "train_connections": len(X_fit),
            "val_connections": len(X_val),
            "train_sequences": len(len_fit),
            "val_sequences": len(len_val),
            "converged": bool(model.monitor_.converged),
            "iterations": int(model.monitor_.iter),
        },
    }

    # 6. evaluation on the official test split
    test_results = analyze_traffic(bundle, test_df)
    bundle["test_metrics"] = evaluate(test_results)
    bundle["train_info"]["seconds"] = round(time.time() - t0, 1)

    # 7. save
    save_bundle(bundle)
    return bundle


def _print_report(b: dict) -> None:
    print("\n=== Model selection (BIC, lower is better) ===")
    print(b["bic_table"].round(3).to_string(index=False))
    print(f"\nSelected K = {b['n_states']} hidden states")
    print("\n=== Hidden states (learned without labels) ===")
    print(b["state_table"].round(3).to_string(index=False))
    print("\nTransition matrix A:\n", np.round(b["model"].transmat_, 3))
    v = b["verification"]
    print(f"\nForward check: ours {v['forward_loglik_ours']:.2f} vs hmmlearn "
          f"{v['forward_loglik_hmmlearn']:.2f}; Viterbi agreement {v['viterbi_agreement']:.4f}")
    m = b["markov_check"]
    print(f"Markov dependence gain per observation: {m['gain_per_obs']:.5f} nats")
    t = b["thresholds"]
    print(f"Thresholds: suspicious < {t['suspicious']:.2f}, anomalous < {t['anomalous']:.2f}, "
          f"sequence < {t['sequence']:.2f}")
    tm = b["test_metrics"]
    print("\n=== Evaluation on KDDTest+ (attack = Suspicious or Anomalous) ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "strict_precision", "strict_recall"]:
        print(f"{k:>17}: {tm[k]:.4f}")
    print("Confusion matrix [rows = actual normal/attack, cols = predicted normal/attack]:")
    print(tm["confusion_matrix"])
    print("\nLevel vs truth:\n", tm["level_vs_truth"])
    print("\nDetection rate by category:\n", tm["by_category"].round(3))
    print(f"\nSaved {MODEL_PATH}  ({b['train_info']['seconds']} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the HMM anomaly detector")
    parser.add_argument("--states", type=int, default=None, help="fixed number of hidden states")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    args = parser.parse_args()
    _print_report(run_training(n_states=args.states, seq_len=args.seq_len))
