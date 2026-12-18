#implements your four modern and cut-based baselines—Poisson Learning (PL, ICML 2020), 
#Randomized Mincuts (ICML 2004), Multiclass Total Variation (MTV, NeurIPS 2013), and 
#Non-Convex Graph Total Variation SSL (GSSL, Wen et al., ESWA 2024, SCI Q1)—using the 
#exact same (scores_T, pred_labels) return format as your existing get_bpf_score and 
#get_bhd_score functions

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


def get_poisson_learning_score(graph_matx, train_nodes, labs, n_classes, n_iters=100):
    """Poisson Learning (Calder et al., ICML 2020)."""
    n = graph_matx.shape[0]
    W = sparse.csr_matrix(graph_matx, dtype=float)
    W = W.maximum(W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
    D_inv = sparse.diags(deg_inv)
    L = sparse.diags(deg) - W

    Y = np.zeros((n, n_classes), dtype=float)
    Y[train_nodes, labs] = 1.0
    y_bar = np.mean(Y[train_nodes], axis=0)
    B = np.zeros((n, n_classes), dtype=float)
    B[train_nodes] = Y[train_nodes] - y_bar

    F = np.zeros((n, n_classes), dtype=float)
    for _ in range(n_iters):
        F = F + D_inv @ (B - L @ F)

    # Shift/normalize scores to [0, 1] for consistent AUROC/Precision@K evaluation
    F_min = F.min(axis=1, keepdims=True)
    F_max = F.max(axis=1, keepdims=True)
    denom = np.where((F_max - F_min) > 1e-12, (F_max - F_min), 1.0)
    F_norm = (F - F_min) / denom
    labels = np.argmax(F, axis=1)
    return F_norm.T, labels


def get_randomized_mincut_score(graph_matx, train_nodes, labs, n_classes, n_trials=20, noise_scale=0.1, seed=42):
    """Randomized Mincuts (Blum et al., ICML 2004) via Max-Flow / Min-Cut LP Duality."""
    rng = np.random.default_rng(seed)
    n = graph_matx.shape[0]
    W = sparse.csr_matrix(graph_matx, dtype=float)
    W = W.maximum(W.T)
    scale = 10000.0

    scores = np.zeros((n, n_classes), dtype=float)
    train_nodes = np.asarray(train_nodes)
    labs = np.asarray(labs)

    for _ in range(n_trials):
        W_pert = W.copy()
        noise = 1.0 + rng.uniform(-noise_scale, noise_scale, size=W_pert.nnz)
        W_pert.data = np.maximum(1.0, np.round(W_pert.data * scale * noise)).astype(np.int64)
        inf_cap = int(W_pert.data.sum() + 1000)

        for cls in range(n_classes):
            pos_nodes = train_nodes[labs == cls]
            neg_nodes = train_nodes[labs != cls]
            if len(pos_nodes) == 0 or len(neg_nodes) == 0:
                continue

            aug = sparse.lil_matrix((n + 2, n + 2), dtype=np.int64)
            aug[:n, :n] = W_pert
            aug[n, pos_nodes] = inf_cap
            aug[neg_nodes, n + 1] = inf_cap
            aug_csr = aug.tocsr()

            res = maximum_flow(aug_csr, n, n + 1)
            residual = aug_csr - res.flow
            residual.eliminate_zeros()

            reachable = breadth_first_order(residual, i_start=n, directed=True, return_predecessors=False)
            reachable = reachable[reachable < n]
            scores[reachable, cls] += 1.0

    scores /= float(n_trials)
    labels = np.argmax(scores, axis=1)
    return scores.T, labels


def get_mtv_primal_dual_score(graph_matx, train_nodes, labs, n_classes, n_iters=300):
    """Multiclass Total Variation (Bresson et al., NeurIPS 2013) via Chambolle-Pock PDHG."""
    n = graph_matx.shape[0]
    W = sparse.coo_matrix(graph_matx)
    mask = W.row < W.col
    rows, cols, weights = W.row[mask], W.col[mask], W.data[mask]
    m = len(rows)

    if m == 0:
        F = np.zeros((n, n_classes))
        F[train_nodes, labs] = 1.0
        return F.T, np.argmax(F, axis=1)

    edge_idx = np.arange(m)
    K = sparse.coo_matrix(
        (np.concatenate([weights, -weights]),
         (np.concatenate([edge_idx, edge_idx]), np.concatenate([rows, cols]))),
        shape=(m, n)
    ).tocsr()

    deg_max = float(np.max(np.asarray(graph_matx.sum(axis=1))))
    L_norm = np.sqrt(2.0 * max(deg_max, 1e-6))
    tau = 0.9 / L_norm
    sigma = 0.9 / L_norm

    F = np.zeros((n, n_classes), dtype=float)
    F[train_nodes, labs] = 1.0
    F_bar = F.copy()
    P = np.zeros((m, n_classes), dtype=float)

    for _ in range(n_iters):
        P = np.clip(P + sigma * (K @ F_bar), -1.0, 1.0)
        F_old = F.copy()
        F = np.clip(F - tau * (K.T @ P), 0.0, 1.0)
        F[train_nodes, :] = 0.0
        F[train_nodes, labs] = 1.0
        F_bar = 2.0 * F - F_old

    labels = np.argmax(F, axis=1)
    return F.T, labels


def get_gssl_nonconvex_gtv_score(graph_matx, train_nodes, labs, n_classes, gamma=2.0, n_outer=10, n_inner=30):
    """
    Graph-based Semi-Supervised Learning with Non-Convex Graph Total Variation
    Regularization (Wen et al., Expert Systems with Applications, Dec 2024, SCI Q1).
    Solved via Iteratively Reweighted L1 / Primal-Dual splitting (IRLS-PDHG) with
    non-convex MCP/log-sum edge weight reweighting: w_ij^(t) = w_ij / (1 + gamma * |f_i - f_j|).
    """
    n = graph_matx.shape[0]
    W_base = sparse.coo_matrix(graph_matx, dtype=float)
    mask = W_base.row < W_base.col
    rows, cols, base_w = W_base.row[mask], W_base.col[mask], W_base.data[mask]
    m = len(rows)

    if m == 0:
        F = np.zeros((n, n_classes))
        F[train_nodes, labs] = 1.0
        return F.T, np.argmax(F, axis=1)

    edge_idx = np.arange(m)
    B_inc = sparse.coo_matrix(
        (np.concatenate([np.ones(m), -np.ones(m)]),
         (np.concatenate([edge_idx, edge_idx]), np.concatenate([rows, cols]))),
        shape=(m, n)
    ).tocsr()

    F = np.zeros((n, n_classes), dtype=float)
    F[train_nodes, labs] = 1.0
    curr_w = base_w.copy()

    for _ in range(n_outer):
        K = sparse.diags(curr_w) @ B_inc
        deg_w = np.bincount(np.concatenate([rows, cols]),
                            weights=np.concatenate([curr_w, curr_w]), minlength=n)
        L_norm = np.sqrt(2.0 * max(float(np.max(deg_w)), 1e-6))
        tau = 0.9 / L_norm
        sigma = 0.9 / L_norm

        F_bar = F.copy()
        P = np.zeros((m, n_classes), dtype=float)
        for _ in range(n_inner):
            P = np.clip(P + sigma * (K @ F_bar), -1.0, 1.0)
            F_old = F.copy()
            F = np.clip(F - tau * (K.T @ P), 0.0, 1.0)
            F[train_nodes, :] = 0.0
            F[train_nodes, labs] = 1.0
            F_bar = 2.0 * F - F_old

        # Non-convex GTV weight update (Wen et al., ESWA 2024)
        edge_diffs = np.linalg.norm(F[rows] - F[cols], ord=1, axis=1)
        curr_w = base_w / (1.0 + gamma * edge_diffs)

    labels = np.argmax(F, axis=1)
    return F.T, labels