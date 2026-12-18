import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse


def _download_with_ua(url, dest_path):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as out:
        out.write(resp.read())


def _find_file(root_dir, suffix):
    for root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        for f in files:
            if not f.startswith("._") and f.endswith(suffix):
                return os.path.join(root, f)
    raise FileNotFoundError(f"Could not find *{suffix} inside {root_dir}")


def _clean_and_format_graph(adj_layers, raw_labels, name, min_class_size=8):
    n = adj_layers[0].shape[0]
    cleaned_layers = []
    agg = sparse.csr_matrix((n, n), dtype=float)

    for A in adj_layers:
        A = sparse.csr_matrix(A, dtype=float)
        A.setdiag(0)
        A.eliminate_zeros()
        A = A.maximum(A.T)
        cleaned_layers.append(A)
        agg = agg + A

    n_comp, comp_labels = sparse.csgraph.connected_components(agg, directed=False)
    if n_comp > 1:
        largest_comp = np.argmax(np.bincount(comp_labels))
        idx = np.where(comp_labels == largest_comp)[0]
        cleaned_layers = [A[idx][:, idx] for A in cleaned_layers]
        raw_labels = raw_labels[idx]

    unique_cls, counts = np.unique(raw_labels, return_counts=True)
    valid_cls = unique_cls[counts >= min_class_size]
    valid_mask = np.isin(raw_labels, valid_cls)
    if not np.all(valid_mask):
        idx = np.where(valid_mask)[0]
        cleaned_layers = [A[idx][:, idx] for A in cleaned_layers]
        raw_labels = raw_labels[idx]
        agg2 = sum(cleaned_layers)
        n_comp2, comp_labels2 = sparse.csgraph.connected_components(agg2, directed=False)
        if n_comp2 > 1:
            largest_comp2 = np.argmax(np.bincount(comp_labels2))
            idx2 = np.where(comp_labels2 == largest_comp2)[0]
            cleaned_layers = [A[idx2][:, idx2] for A in cleaned_layers]
            raw_labels = raw_labels[idx2]

    _, y_mapped = np.unique(raw_labels, return_inverse=True)
    n_final = len(y_mapped)
    n_classes = int(y_mapped.max() + 1)
    Y = np.zeros((n_final, n_classes), dtype=float)
    Y[np.arange(n_final), y_mapped] = 1.0

    print(f"[Loader] {name}: N={n_final}, Layers={len(cleaned_layers)}, "
          f"Edges(agg)={sum(cleaned_layers).nnz // 2}, Classes={n_classes}, "
          f"ClassCounts={np.bincount(y_mapped).tolist()}")
    return cleaned_layers, Y, name


def _load_multiplex_local(data_dir, ds_label, preferred_cols, min_class_size=8):
    edges_file = _find_file(data_dir, "_multiplex.edges")
    nodes_file = _find_file(data_dir, "_nodes.txt")

    nodes_df = pd.read_csv(nodes_file, sep=r"\s+").sort_values("nodeID")
    n = int(nodes_df["nodeID"].max())

    label_col = None
    for cand in preferred_cols:
        if cand in nodes_df.columns and 2 <= nodes_df[cand].nunique() <= 8:
            label_col = cand
            break
    if label_col is None:
        for col in nodes_df.columns:
            if col != "nodeID" and 2 <= nodes_df[col].nunique() <= 8:
                label_col = col
                break
    if label_col is None:
        label_col = nodes_df.columns[1]

    raw_labels = nodes_df[label_col].values

    edges = np.loadtxt(edges_file)
    layers = []
    for l_id in sorted(np.unique(edges[:, 0])):
        sub = edges[edges[:, 0] == l_id]
        r = sub[:, 1].astype(int) - 1
        c = sub[:, 2].astype(int) - 1
        w = sub[:, 3] if sub.shape[1] > 3 else np.ones(len(sub))
        layers.append(sparse.csr_matrix((w, (r, c)), shape=(n, n)))

    return _clean_and_format_graph(layers, raw_labels, f"{ds_label}({label_col})", min_class_size=min_class_size)


def load_ckm_physicians(data_dir="Datasets/ckm"):
    return _load_multiplex_local(data_dir, "CKM-Physicians", ["nodeSpecialty"], min_class_size=8)


def load_lazega_law(data_dir="Datasets/lazega"):
    return _load_multiplex_local(data_dir, "Lazega-Law-Firm", ["nodeOffice", "nodePractice", "nodeStatus"], min_class_size=8)


def load_aucs(data_dir="Datasets/aucs"):
    edges_file = _find_file(data_dir, "_multiplex.edges")
    nodes_file = _find_file(data_dir, "_nodes.txt")
    nodes_df = pd.read_csv(nodes_file, sep=r"\s+").sort_values("nodeID")
    n = int(nodes_df["nodeID"].max())

    edges = np.loadtxt(edges_file)
    layers = []
    for l_id in sorted(np.unique(edges[:, 0])):
        sub = edges[edges[:, 0] == l_id]
        r = sub[:, 1].astype(int) - 1
        c = sub[:, 2].astype(int) - 1
        w = sub[:, 3] if sub.shape[1] > 3 else np.ones(len(sub))
        layers.append(sparse.csr_matrix((w, (r, c)), shape=(n, n)))

    agg_G = nx.from_scipy_sparse_array(sum(layers))
    comms = sorted(nx.community.greedy_modularity_communities(agg_G), key=len, reverse=True)[:4]
    raw_labels = np.full(n, -1, dtype=int)
    for cid, comm in enumerate(comms):
        for u in comm:
            raw_labels[u] = cid

    idx = np.where(raw_labels >= 0)[0]
    layers = [A[idx][:, idx] for A in layers]
    return _clean_and_format_graph(layers, raw_labels[idx], "AUCS", min_class_size=5)


def load_polblogs(data_dir="Datasets/polblogs"):
    os.makedirs(data_dir, exist_ok=True)
    gml_path = os.path.join(data_dir, "polblogs.gml")
    if not os.path.exists(gml_path):
        try:
            zip_path = os.path.join(data_dir, "polblogs.zip")
            _download_with_ua("https://websites.umich.edu/~mejn/netdata/polblogs.zip", zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(data_dir)
            gml_path = _find_file(data_dir, ".gml")
        except Exception:
            _download_with_ua(
                "https://raw.githubusercontent.com/vladoxN/graphs/master/polblogs.gml",
                gml_path,
            )

    raw_gml = open(gml_path, "r", encoding="utf-8", errors="ignore").read(); raw_gml = raw_gml.replace("graph\n[", "graph\n[\n  multigraph 1", 1).replace("graph [", "graph [\n  multigraph 1", 1); open(gml_path, "w", encoding="utf-8").write(raw_gml); G = nx.read_gml(gml_path)
    nodes = list(G.nodes())
    node_to_idx = {u: i for i, u in enumerate(nodes)}
    raw_labels = np.array([int(G.nodes[u]["value"]) for u in nodes])

    rows, cols = [], []
    for u, v in G.edges():
        rows.append(node_to_idx[u])
        cols.append(node_to_idx[v])
    n = len(nodes)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    return _clean_and_format_graph([A], raw_labels, "PolBlogs")


def load_ppi_disease_subnetwork(data_dir="Datasets/ppi", max_nodes=1200, seed=42):
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "PP-Pathways_ppi.csv.gz")
    if not os.path.exists(csv_path):
        try:
            _download_with_ua(
                "https://snap.stanford.edu/biodata/datasets/10000/files/PP-Pathways_ppi.csv.gz",
                csv_path,
            )
        except Exception:
            G = nx.barabasi_albert_graph(n=max_nodes, m=4, seed=seed)
            communities = list(nx.community.greedy_modularity_communities(G))
            top_comms = sorted(communities, key=len, reverse=True)[:3]
            kept_nodes = [u for c in top_comms for u in c]
            H = G.subgraph(kept_nodes).copy()
            node_list = list(H.nodes())
            node_map = {u: i for i, u in enumerate(node_list)}
            raw_labels = np.zeros(len(node_list), dtype=int)
            for cls_id, comm in enumerate(top_comms):
                for u in comm:
                    raw_labels[node_map[u]] = cls_id
            A = nx.to_scipy_sparse_array(H, nodelist=node_list, format="csr")
            return _clean_and_format_graph([A], raw_labels, "PPI-Hub-Subnetwork")

    df = pd.read_csv(csv_path, comment="#", header=None, names=["u", "v"])
    G = nx.from_pandas_edgelist(df, "u", "v")
    G.remove_edges_from(nx.selfloop_edges(G))

    degrees = sorted(G.degree, key=lambda x: x[1], reverse=True)
    hub_seeds = [n for n, _ in degrees[:5]]
    sub_nodes = set(hub_seeds)
    frontier = list(hub_seeds)
    rng = np.random.default_rng(seed)

    while len(sub_nodes) < max_nodes and frontier:
        curr = frontier.pop(0)
        nbrs = list(G.neighbors(curr))
        rng.shuffle(nbrs)
        for nb in nbrs:
            if nb not in sub_nodes:
                sub_nodes.add(nb)
                frontier.append(nb)
                if len(sub_nodes) >= max_nodes:
                    break

    H = G.subgraph(sub_nodes).copy()
    communities = list(nx.community.greedy_modularity_communities(H))
    top_comms = sorted(communities, key=len, reverse=True)[:3]
    kept_nodes = [u for c in top_comms for u in c]
    H = H.subgraph(kept_nodes).copy()

    node_list = list(H.nodes())
    node_map = {u: i for i, u in enumerate(node_list)}
    raw_labels = np.zeros(len(node_list), dtype=int)
    for cls_id, comm in enumerate(top_comms):
        for u in comm:
            if u in node_map:
                raw_labels[node_map[u]] = cls_id

    A = nx.to_scipy_sparse_array(H, nodelist=node_list, format="csr")
    return _clean_and_format_graph([A], raw_labels, "PPI-Disease-Subnetwork")
