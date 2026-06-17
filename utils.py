import torch
import pandas as pd
import numpy as np
from dhg import Graph, Hypergraph
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

def load_node_type_map(nodetype_csv):
    df = pd.read_csv(nodetype_csv, header=None,
                     names=["type", "min_id", "max_id"])
    ranges = []
    for _, row in df.iterrows():
        ranges.append((row["type"], int(row["min_id"]), int(row["max_id"])))
    def get_node_type(node_id: int):
        for t, lo, hi in ranges:
            if lo <= node_id <= hi:
                return t
        return "unknown"
    return get_node_type

TYPE_POLICY = {
    "miRNA": {
        "prefer": {"mRNA", "lncRNA", "circRNA"},
        "cancer_weight": 0.1
    },
    "cancer": {
        "prefer": {"miRNA", "lncRNA", "circRNA", "mRNA"},
        "cancer_weight": 1.0
    },
    "mRNA": {
        "prefer": {"miRNA", "lncRNA", "circRNA"},
        "cancer_weight": 0.1
    },
    "lncRNA": {
        "prefer": {"miRNA", "mRNA"},
        "cancer_weight": 0.1
    },
    "circRNA": {
        "prefer": {"miRNA", "mRNA"},
        "cancer_weight": 0.1
    }
}


def generate_node_bia_hedrw_features(
    edge_list,
    hg_1hop,
    hg_3hop,
    num_nodes,
    nodetype_csv,
    feature_dim=64,
    num_walks=6,
    walk_length=5,
    seed=42
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    get_node_type = load_node_type_map(nodetype_csv)

    g = Graph(num_nodes, edge_list)
    adj = g.A.to_dense()

    hyperedges_1hop = hg_1hop.e[0]
    hyperedges_3hop = hg_3hop.e[0]

    deg_1hop = torch.zeros(num_nodes)
    deg_3hop = torch.zeros(num_nodes)

    for he in hyperedges_1hop:
        for v in he:
            deg_1hop[v] += 1
    for he in hyperedges_3hop:
        for v in he:
            deg_3hop[v] += 1

    hyper_weight = deg_1hop + deg_3hop
    hyper_weight = hyper_weight / (hyper_weight.max() + 1e-6)

    # ===== random walks =====
    cooc = torch.zeros(num_nodes, num_nodes)

    valid_nodes = torch.where(adj.sum(dim=1) > 0)[0].numpy()

    for _ in range(num_walks):
        current = np.random.choice(valid_nodes, size=len(valid_nodes))

        for _ in range(walk_length):
            probs = torch.zeros(len(current), num_nodes)

            for i, v in enumerate(current):
                neighbors = torch.where(adj[v] > 0)[0]

                if len(neighbors) == 0:
                    probs[i, v] = 1.0
                    continue

                v_type = get_node_type(v)
                weights = []

                for u in neighbors:
                    u_type = get_node_type(u)
                    w = hyper_weight[u].item() + 1e-6

                    policy = TYPE_POLICY.get(v_type, None)
                    if policy is not None:
                        if u_type not in policy["prefer"]:
                            w *= 0.1
                        if u_type == "cancer":
                            w *= policy["cancer_weight"]

                    weights.append(w)

                w = torch.tensor(weights)
                w = w / (w.sum() + 1e-6)
                probs[i, neighbors] = w

            next_nodes = torch.multinomial(probs, 1).squeeze()
            cooc[current, next_nodes] += 1
            cooc[next_nodes, current] += 1
            current = next_nodes.numpy()

    cooc = cooc / (num_walks * walk_length + 1e-6)

    svd = TruncatedSVD(n_components=feature_dim, random_state=seed)
    x = svd.fit_transform(cooc.numpy())

    x = torch.tensor(x, dtype=torch.float32)
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-6)

    return x


def generate_random_node_features(
    num_nodes,
    feature_dim=32,
    seed=56
):

    torch.manual_seed(seed)
    x = torch.randn(num_nodes, feature_dim)
    x = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-6)
    return x


def save_node_features_csv(x, reverse_mapping, out_path):
    x_np = x.detach().cpu().numpy()
    rows = []

    for idx in range(x_np.shape[0]):
        node_id = reverse_mapping[idx]
        rows.append([node_id] + x_np[idx].tolist())

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, header=False)

    print(f"[Feature] Node features saved to: {out_path}")


def load_data_from_csv(csv_file, hops=(1, 2, 3), neg_ratio=1.0):

    df = pd.read_csv(csv_file, header=None, names=['node1', 'node2'])
    edge_list = [(str(r.node1), str(r.node2)) for _, r in df.iterrows()]

    unique_nodes = sorted(set([n for e in edge_list for n in e]))
    num_nodes = len(unique_nodes)

    node_mapping = {nid: i for i, nid in enumerate(unique_nodes)}
    reverse_mapping = {i: nid for nid, i in node_mapping.items()}

    edge_list_new = [(node_mapping[u], node_mapping[v]) for u, v in edge_list]

    train_pos, val_pos = train_test_split(
        edge_list_new,
        test_size=0.1,
        random_state=42
    )

    g_train = Graph(num_nodes, train_pos)
    hg_list = [Hypergraph.from_graph_kHop(g_train, k=h) for h in hops]
    print("[Feature] Generating node features on TRAIN subgraph only")

    x = generate_node_bia_hedrw_features(
        train_pos,
        hg_list[0],         # 1-hop
        hg_list[-1],        # max-hop
        num_nodes,
        nodetype_csv="nodetype.csv",
        feature_dim=64,
        num_walks=6,
        walk_length=5
    )

    save_node_features_csv(
        x,
        reverse_mapping,
        out_path="node_features_RRW.csv"
    )

    train_pos_edges = torch.tensor(train_pos, dtype=torch.long).t()
    val_pos_edges = torch.tensor(val_pos, dtype=torch.long).t()

    train_pos_set = set(tuple(sorted(e)) for e in train_pos)

    num_neg = int(len(train_pos) * neg_ratio)
    neg_edges = set()
    rng = np.random.default_rng(42)

    while len(neg_edges) < num_neg:
        u = rng.integers(0, num_nodes)
        v = rng.integers(0, num_nodes)
        if u == v:
            continue
        e = tuple(sorted((u, v)))
        if e in train_pos_set:
            continue
        neg_edges.add(e)

    neg_edges = torch.tensor(list(neg_edges), dtype=torch.long).t()

    train_edge_indices = torch.cat([train_pos_edges, neg_edges], dim=1)
    train_edge_labels = torch.cat([
        torch.ones(train_pos_edges.size(1)),
        torch.zeros(neg_edges.size(1))
    ], dim=0).long()

    val_neg = set()
    while len(val_neg) < len(val_pos):
        u = rng.integers(0, num_nodes)
        v = rng.integers(0, num_nodes)
        if u == v:
            continue
        e = tuple(sorted((u, v)))
        if e in train_pos_set:
            continue
        val_neg.add(e)

    val_neg_edges = torch.tensor(list(val_neg), dtype=torch.long).t()

    val_edge_indices = torch.cat([val_pos_edges, val_neg_edges], dim=1)
    val_edge_labels = torch.cat([
        torch.ones(val_pos_edges.size(1)),
        torch.zeros(val_neg_edges.size(1))
    ], dim=0).long()

    print("============================================================")
    print("[SAFE DATA SUMMARY]")
    print(f"Nodes                : {num_nodes}")
    print(f"Train pos edges      : {len(train_pos)}")
    print(f"Val pos edges        : {len(val_pos)}")
    print(f"Train neg edges      : {neg_edges.size(1)}")
    print("Node features        : TRAIN-ONLY")
    print("============================================================")

    return (
        hg_list,
        num_nodes,
        node_mapping,
        reverse_mapping,
        train_edge_indices,
        train_edge_labels,
        val_edge_indices,
        val_edge_labels,
        x
    )

