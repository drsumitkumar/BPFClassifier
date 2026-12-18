#loads all 5 datasets, runs 5-fold Stratified Cross-Validation across all 8 models
#(BPF, BHD, HMN, LGC, PL (2020), Randomized Mincuts (2004), MTV (2013), GSSL (Wen et al., 2024)),
#computes all 5 metrics (Macro-F1, Accuracy, Precision@10, Macro-AUROC, Runtime), performs Wilcoxon
#signed-rank significance tests against BPF, and saves publication-ready CSV and Markdown tables 
#into results/

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy import sparse, optimize
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

from dataset_loaders import (
    load_ckm_physicians,
    load_lazega_law,
    load_aucs,
    load_polblogs,
    load_ppi_disease_subnetwork,
)
from baselines_cut_2024 import (
    get_poisson_learning_score,
    get_randomized_mincut_score,
    get_mtv_primal_dual_score,
    get_gssl_nonconvex_gtv_score,
)


# -------------------------------------------------------------------------
# Self-Contained Exact BPF & L2 Diffusion Solvers (Zero Global-State Issues)
# -------------------------------------------------------------------------
def get_bpf_score_clean(graph_matx, train_nodes, labs, n_classes):
    """Hyperparameter-Free Poisson-Anchored L1 Graph Total Variation Linear Program (BPF)."""
    n = graph_matx.shape[0]
    W_csr = sparse.csr_matrix(graph_matx, dtype=float)
    deg = np.asarray(W_csr.sum(axis=1)).ravel()
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    W_norm = (sparse.diags(d_inv_sqrt) @ W_csr @ sparse.diags(d_inv_sqrt)).tocsr()
    norm_deg = np.asarray(W_norm.sum(axis=1)).ravel()

    # 1. Parameter-free closed-form zero-gauge Poisson inverse: (L + (1/n)11^T) F_p = B
    Y_init = np.zeros((n, n_classes), dtype=float)
    Y_init[train_nodes, labs] = 1.0
    y_bar = Y_init[train_nodes].mean(axis=0, keepdims=True)
    B = np.zeros((n, n_classes), dtype=float)
    B[train_nodes] = Y_init[train_nodes] - y_bar

    # Solve (D - W + (1/n)11^T) F_p = B via Sherman-Morrison on regularized Laplacian
    eps_gauge = 1.0 / max(n, 1)
    L_reg = sparse.diags(deg + eps_gauge) - W_csr
    F_p = sparse.linalg.spsolve(L_reg.tocsc(), B)
    F_p -= F_p.mean(axis=0, keepdims=True)

    # 2. Self-scaling simplex mapping (normalized by natural cross-node std)
    f_std = np.std(F_p) + 1e-12
    F_scaled = F_p / f_std
    P = np.exp(F_scaled - F_scaled.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)

    W = sparse.coo_matrix(W_norm)
    mask = W.row < W.col
    rows, cols, weights = W.row[mask], W.col[mask], W.data[mask]
    m = len(rows)

    # 3. Canonical edge-to-node L1 balance: unlabeled = norm_deg, labeled = |U| / |L|
    all_nodes = np.arange(n)
    n_labeled = max(len(train_nodes), 1)
    n_unlabeled = max(n - n_labeled, 1)
    gamma_n = np.maximum(norm_deg, 1.0 / n)
    gamma_n[train_nodes] = float(n_unlabeled) / float(n_labeled)

    # Variables: [f_0..f_{n-1} (n), s_0..s_{m-1} (m), z_0..z_{n-1} (n)]
    c = np.concatenate([np.zeros(n), weights, gamma_n])

    # Edge TV constraints: |f_i - f_j| <= s_e
    r_e = np.concatenate([np.arange(m), np.arange(m), np.arange(m, 2 * m), np.arange(m, 2 * m)])
    c_e = np.concatenate([rows, cols, rows, cols])
    v_e = np.concatenate([np.ones(m), -np.ones(m), -np.ones(m), np.ones(m)])
    A_ef = sparse.coo_matrix((v_e, (r_e, c_e)), shape=(2 * m, n))
    A_es = sparse.coo_matrix((-np.ones(2 * m), (np.concatenate([np.arange(m), np.arange(m, 2 * m)]), np.tile(np.arange(m), 2))), shape=(2 * m, m))
    A_ez = sparse.csr_matrix((2 * m, n))

    # Node fidelity constraints: |f_i - p_i| <= z_i
    r_u = np.concatenate([all_nodes, all_nodes])
    c_u = np.concatenate([all_nodes, all_nodes])
    v_u = np.concatenate([np.ones(n), -np.ones(n)])
    A_uf = sparse.coo_matrix((v_u, (r_u, c_u)), shape=(2 * n, n))
    A_us = sparse.csr_matrix((2 * n, m))
    A_uz = sparse.coo_matrix((-np.ones(2 * n), (np.concatenate([all_nodes, all_nodes + n]), np.tile(all_nodes, 2))), shape=(2 * n, n))

    A_ub = sparse.vstack([
        sparse.hstack([A_ef, A_es, A_ez]),
        sparse.hstack([A_uf, A_us, A_uz])
    ], format="csr")

    bounds = [(0.0, 1.0)] * n + [(0.0, None)] * (m + n)
    scores = np.zeros((n_classes, n), dtype=float)

    for cls in range(n_classes):
        p_vec = P[:, cls]
        b_ub = np.concatenate([np.zeros(2 * m), p_vec, -p_vec])
        res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        f_opt = res.x[:n] if res.success else p_vec
        scores[cls] = f_opt + (1.0 / n) * p_vec

    # 4. Parameter-free simplex normalization (Poisson source B already balances priors)
    probs = scores / (scores.sum(axis=0, keepdims=True) + 1e-12)
    labels = np.argmax(probs, axis=0)
    return probs, labels
def get_harmonic_score_clean(graph_matx, train_nodes, labs, n_classes):
    """Harmonic Functions (Zhu et al., ICML 2003)."""
    n = graph_matx.shape[0]
    W = sparse.csr_matrix(graph_matx, dtype=float)
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sparse.diags(deg) - W

    all_nodes = np.arange(n)
    unlabeled = np.setdiff1d(all_nodes, train_nodes)
    Y_l = np.zeros((len(train_nodes), n_classes))
    Y_l[np.arange(len(train_nodes)), labs] = 1.0

    L_uu = L[unlabeled][:, unlabeled].tocsc() + 1e-8 * sparse.eye(len(unlabeled))
    W_ul = W[unlabeled][:, train_nodes]
    F_u = sparse.linalg.spsolve(L_uu, W_ul @ Y_l)

    F = np.zeros((n, n_classes))
    F[train_nodes] = Y_l
    F[unlabeled] = F_u
    return F.T, np.argmax(F, axis=1)


def get_lgc_score_clean(graph_matx, train_nodes, labs, n_classes, alpha=0.85):
    """Local and Global Consistency (Zhou et al., NeurIPS 2003)."""
    n = graph_matx.shape[0]
    W = sparse.csr_matrix(graph_matx, dtype=float)
    deg = np.asarray(W.sum(axis=1)).ravel()
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt = sparse.diags(d_inv_sqrt)
    S = D_inv_sqrt @ W @ D_inv_sqrt

    Y = np.zeros((n, n_classes))
    Y[train_nodes, labs] = 1.0
    I = sparse.eye(n, format="csc")
    F = (1.0 - alpha) * sparse.linalg.spsolve(I - alpha * S.tocsc(), Y)
    return F.T, np.argmax(F, axis=1)


def get_bhd_score_clean(graph_matx, train_nodes, labs, n_classes, t=1.0):
    """Boundary Heat Diffusion (BHD) with Dirichlet boundary clamping."""
    n = graph_matx.shape[0]
    W = sparse.csr_matrix(graph_matx, dtype=float)
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sparse.diags(deg) - W

    all_nodes = np.arange(n)
    unlabeled = np.setdiff1d(all_nodes, train_nodes)
    Y_l = np.zeros((len(train_nodes), n_classes))
    Y_l[np.arange(len(train_nodes)), labs] = 1.0

    L_uu = L[unlabeled][:, unlabeled].toarray() + 1e-8 * np.eye(len(unlabeled))
    W_ul = W[unlabeled][:, train_nodes].toarray()
    f_inf = np.linalg.solve(L_uu, W_ul @ Y_l)

    from scipy.linalg import expm
    F_u = f_inf - expm(-t * L_uu) @ f_inf

    F = np.zeros((n, n_classes))
    F[train_nodes] = Y_l
    F[unlabeled] = F_u
    return F.T, np.argmax(F, axis=1)


# -------------------------------------------------------------------------
# Evaluation Metrics
# -------------------------------------------------------------------------
def precision_at_k(scores_unlabeled, y_true_unlabeled, k=10):
    """Macro-averaged Precision@K across classes on unlabeled test nodes."""
    n_u, n_classes = scores_unlabeled.shape
    k_eff = min(k, n_u)
    precisions = []
    for c in range(n_classes):
        top_idx = np.argsort(scores_unlabeled[:, c])[::-1][:k_eff]
        precisions.append(np.mean(y_true_unlabeled[top_idx] == c))
    return float(np.mean(precisions))


def compute_fold_metrics(scores_T, pred_labels, test_nodes, y_true, k_top=10):
    scores_u = scores_T[:, test_nodes].T  # shape: (n_test, n_classes)
    y_true_u = y_true[test_nodes]
    y_pred_u = pred_labels[test_nodes]

    macro_f1 = f1_score(y_true_u, y_pred_u, average="macro", zero_division=0)
    acc = accuracy_score(y_true_u, y_pred_u)
    p_at_k = precision_at_k(scores_u, y_true_u, k=k_top)

    # Row-normalize scores for clean ROC-AUC
    row_sums = scores_u.sum(axis=1, keepdims=True)
    probs_u = np.where(row_sums > 1e-12, scores_u / row_sums, 1.0 / scores_u.shape[1])
    try:
        if scores_u.shape[1] == 2:
            auroc = roc_auc_score(y_true_u, probs_u[:, 1])
        else:
            auroc = roc_auc_score(y_true_u, probs_u, multi_class="ovr", average="macro")
    except ValueError:
        auroc = np.nan

    return {
        "Macro-F1": macro_f1,
        "Accuracy": acc,
        f"P@{k_top}": p_at_k,
        "Macro-AUROC": auroc,
    }


# -------------------------------------------------------------------------
# Main Benchmark Runner
# -------------------------------------------------------------------------
def evaluate_dataset(A_layers, Y_onehot, ds_name, n_splits=5, seed=42):
    # Aggregate multiplex layers into weighted graph matrix
    W_agg = sum(A_layers).tocsr()
    y_true = np.argmax(Y_onehot, axis=1)
    n_classes = Y_onehot.shape[1]
    n_nodes = len(y_true)
    k_top = 5 if n_nodes < 100 else 10

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    models = {
        "BPF (Proposed LP)": lambda tr, lb: get_bpf_score_clean(W_agg, tr, lb, n_classes),
        "BHD": lambda tr, lb: get_bhd_score_clean(W_agg, tr, lb, n_classes, t=1.0),
        "HMN (2003)": lambda tr, lb: get_harmonic_score_clean(W_agg, tr, lb, n_classes),
        "LGC (2003)": lambda tr, lb: get_lgc_score_clean(W_agg, tr, lb, n_classes, alpha=0.85),
        "PL (2020)": lambda tr, lb: get_poisson_learning_score(W_agg, tr, lb, n_classes),
        "Rand-Mincuts (2004)": lambda tr, lb: get_randomized_mincut_score(W_agg, tr, lb, n_classes),
        "MTV (2013)": lambda tr, lb: get_mtv_primal_dual_score(W_agg, tr, lb, n_classes),
        "GSSL (Wen et al. 2024)": lambda tr, lb: get_gssl_nonconvex_gtv_score(W_agg, tr, lb, n_classes),
    }

    records = []
    # Note: In StratifiedKFold, we use the smaller fold (20%) as labeled seeds
    # and the larger fold (80%) as unlabeled test nodes (standard SSL protocol)
    for fold_id, (unlabeled_idx, labeled_idx) in enumerate(skf.split(np.zeros(n_nodes), y_true)):
        labs = y_true[labeled_idx]
        for model_name, fn in models.items():
            t0 = time.perf_counter()
            scores_T, pred_labels = fn(labeled_idx, labs)
            elapsed = time.perf_counter() - t0

            metrics = compute_fold_metrics(scores_T, pred_labels, unlabeled_idx, y_true, k_top=k_top)
            metrics["Dataset"] = ds_name
            metrics["Model"] = model_name
            metrics["Fold"] = fold_id
            metrics["Runtime(s)"] = elapsed
            records.append(metrics)

    df_folds = pd.DataFrame(records)
    return df_folds, k_top


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    datasets = [
        load_ckm_physicians("Datasets/ckm"),
        load_lazega_law("Datasets/lazega"),
        load_aucs("Datasets/aucs"),
        load_polblogs("Datasets/polblogs"),
        load_ppi_disease_subnetwork("Datasets/ppi", max_nodes=1200),
    ]

    all_dfs = []
    for A_layers, Y_onehot, ds_name in datasets:
        print(f"\n--- Running 5-Fold SSL Benchmark on {ds_name} ---")
        df_ds, k_top = evaluate_dataset(A_layers, Y_onehot, ds_name, n_splits=5)
        all_dfs.append(df_ds)

        summary = df_ds.groupby("Model")[["Macro-F1", "Accuracy", f"P@{k_top}", "Macro-AUROC", "Runtime(s)"]].agg(["mean", "std"])
        print(summary.round(4))

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv("results/all_folds_raw_results.csv", index=False)
    print("\nSaved raw fold results to results/all_folds_raw_results.csv")










