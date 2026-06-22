"""
Step 5 —  Missing Ownership Link Prediction
────────────────────────────────────────────────────────────────────────────────
Loads the pre-trained GraphSAGE encoder and trains
a link prediction head to score whether an Own/Owns edge should exist between
a Person->Company or Company->Company pair that isn't in the graph yet.

Architecture:
  Frozen GraphSAGE encoder  (loaded from model.pt)
  └── MLP decoder: score = sigmoid(MLP([h_u, h_v, h_u * h_v]))

Outputs:
  predicted_ownership_links.csv   top-K missing links with confidence scores
  link_pred_model.pt              trained link prediction head weights

Usage:
    python 05_link_prediction.py
    python 05_link_prediction.py --neg-ratio 5 --epochs 300 --top-k 50
    python 05_link_prediction.py --edge-types person_company
    python 05_link_prediction.py --edge-types company_company
    python 05_link_prediction.py --edge-types all   (default)
    python 05_link_prediction.py --no-dst-filter    (disable min-degree filter)
"""

import argparse
import os
import pickle
import random
import warnings
from collections import Counter
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import roc_auc_score, average_precision_score

# ── File paths (matching 02_graphsage.py conventions) ────────────────────────
IN_EMBEDDINGS  = "embeddings.pt"
IN_INDEX       = "node_index.pkl"
IN_MODEL       = "model.pt"
IN_GRAPH       = "graph.pt"

OUT_LINK_MODEL = "link_pred_model.pt"
OUT_PREDS_CSV  = "predicted_ownership_links.csv"

# ── Hyperparameters ───────────────────────────────────────────────────────────
SAGE_HIDDEN_DIM = 128
SAGE_OUT_DIM    = 64
SAGE_NUM_LAYERS = 2
SAGE_DROPOUT    = 0.3

EPOCHS      = 200
LR          = 1e-3
NEG_RATIO   = 5       # raised from 3 → reduces popularity bias
TRAIN_RATIO = 0.75
VAL_RATIO   = 0.15    # raised from 0.10 → more reliable val AUC
# TEST      = remainder (0.10)
PATIENCE    = 25
TOP_K       = 50
RANDOM_SEED = 42

# Popularity penalty: destinations appearing in more than this fraction
# of top results get their score scaled down
POPULARITY_PENALTY_THRESHOLD = 0.15   # if dst appears in >15% of top results

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Missing ownership link prediction")
    p.add_argument("--epochs",       type=int,   default=EPOCHS)
    p.add_argument("--lr",           type=float, default=LR)
    p.add_argument("--neg-ratio",    type=int,   default=NEG_RATIO,
                   help="Negative samples per positive edge (default: 5)")
    p.add_argument("--top-k",        type=int,   default=TOP_K,
                   help="How many top missing links to output (default: 50)")
    p.add_argument("--patience",     type=int,   default=PATIENCE)
    p.add_argument("--val-ratio",    type=float, default=VAL_RATIO)
    p.add_argument("--edge-types",
                   choices=["all", "person_company", "company_company"],
                   default="all",
                   help="Which ownership edge types to train on (default: all)")
    p.add_argument("--no-dst-filter", action="store_true",
                   help="Disable min incoming-degree filter on dst candidates")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Encoder  
# ─────────────────────────────────────────────────────────────────────────────

class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers, dropout):
        super().__init__()
        self.convs      = nn.ModuleList()
        self.norms      = nn.ModuleList()
        self.dropout    = dropout
        self.num_layers = num_layers

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for i in range(num_layers):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
            self.norms.append(nn.LayerNorm(dims[i + 1]))

    def forward(self, x, edge_index):
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Link prediction head
# ─────────────────────────────────────────────────────────────────────────────

class LinkPredictor(nn.Module):
    """
    MLP decoder on top of frozen encoder embeddings.
    Input  : concatenation of (h_u, h_v, h_u * h_v)  — 3 * emb_dim
    Output : scalar score in (0, 1)
    """
    def __init__(self, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_u, h_v, h_u * h_v], dim=-1)
        return self.mlp(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# FIX 1 — Auto-detect edge type casing from the saved graph
# ─────────────────────────────────────────────────────────────────────────────

def resolve_edge_types(data, edge_type_filter: str):
    """
    Instead of hardcoding ('Company', 'OWNS', 'Company') and hoping the
    casing matches, scan data.edge_types and match by lowercased relation
    name. This handles 'own', 'OWNS', 'Owns' etc. transparently.

    Returns list of actual (src_type, rel, dst_type) tuples present in graph.
    """
    # Relations we consider "ownership" — checked case-insensitively
    OWNERSHIP_RELS = {"owns", "owner_of","own"}

    person_company_edges  = []
    company_company_edges = []

    for (src, rel, dst) in data.edge_types:
        if rel.lower() not in OWNERSHIP_RELS:
            continue
        src_l = src.lower()
        dst_l = dst.lower()
        if src_l == "person" and dst_l == "company":
            person_company_edges.append((src, rel, dst))
        elif src_l == "company" and dst_l == "company":
            company_company_edges.append((src, rel, dst))

    print("\n  Detected ownership edge types in graph:")
    for et in person_company_edges + company_company_edges:
        n = data[et].edge_index.shape[1]
        print(f"    {et}  →  {n} edges")

    if edge_type_filter == "person_company":
        return person_company_edges
    elif edge_type_filter == "company_company":
        return company_company_edges
    else:
        return person_company_edges + company_company_edges


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data(edge_type_filter: str):
    

    emb_dict = torch.load(IN_EMBEDDINGS,weights_only=False)
    with open(IN_INDEX, "rb") as f:
        node_index = pickle.load(f)

    # Build quick lookup: (node_type_lower, idx) -> (qid, name)
    qid_lookup = {}
    for nt, entries in node_index.items():
        for idx, qid, name in entries:
            qid_lookup[(nt.lower(), idx)] = (qid, name)

    data = torch.load(IN_GRAPH,weights_only=False)

    # ── FIX 1: resolve actual edge types present in graph ────────────────────
    selected_edge_types = resolve_edge_types(data, edge_type_filter)


    positive_edges = []
    existing_set   = set()

    # Also track incoming degree per (dst_type, dst_idx) for FIX 3
    dst_incoming = Counter()

    for (src_type, rel, dst_type) in selected_edge_types:
        ei = data[(src_type, rel, dst_type)].edge_index
        n  = ei.shape[1]
        print(f"  ({src_type})-[{rel}]->({dst_type}): {n} edges")

        for j in range(n):
            s = int(ei[0, j])
            d = int(ei[1, j])
            # Store with lowercased types for consistency
            positive_edges.append((src_type.lower(), s, dst_type.lower(), d))
            existing_set.add((src_type.lower(), s, dst_type.lower(), d))
            dst_incoming[(dst_type.lower(), d)] += 1

    print(f"\n  Total positive ownership edges : {len(positive_edges)}")


    return emb_dict, node_index, positive_edges, existing_set, qid_lookup, dst_incoming


# ─────────────────────────────────────────────────────────────────────────────
# Negative sampling
# ─────────────────────────────────────────────────────────────────────────────

def sample_negatives(positive_edges, existing_set, node_index, neg_ratio):
    dst_pools = {}
    for nt, entries in node_index.items():
        dst_pools[nt.lower()] = [idx for idx, _, _ in entries]

    negatives = []
    for (src_type, src_idx, dst_type, dst_idx) in positive_edges:
        pool     = dst_pools.get(dst_type, [])
        sampled  = 0
        attempts = 0
        while sampled < neg_ratio and attempts < neg_ratio * 20:
            neg_dst = random.choice(pool)
            attempts += 1
            if (src_type, src_idx, dst_type, neg_dst) not in existing_set:
                negatives.append((src_type, src_idx, dst_type, neg_dst))
                sampled += 1

    return negatives


# ─────────────────────────────────────────────────────────────────────────────
# Build tensors
# ─────────────────────────────────────────────────────────────────────────────

def edges_to_tensors(edges, labels, emb_dict):
    h_u_list, h_v_list, y_list = [], [], []

    for (src_type, src_idx, dst_type, dst_idx), label in zip(edges, labels):
        # Try lowercase and title-case keys
        src_emb_mat = emb_dict.get(src_type, emb_dict.get(src_type.title()))
        dst_emb_mat = emb_dict.get(dst_type, emb_dict.get(dst_type.title()))

        if src_emb_mat is None or dst_emb_mat is None:
            continue
        if src_idx >= len(src_emb_mat) or dst_idx >= len(dst_emb_mat):
            continue

        h_u_list.append(src_emb_mat[src_idx])
        h_v_list.append(dst_emb_mat[dst_idx])
        y_list.append(float(label))

    if not h_u_list:
        raise ValueError("No valid edges found after embedding lookup.")

    return (
        torch.stack(h_u_list),
        torch.stack(h_v_list),
        torch.tensor(y_list, dtype=torch.float),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args, emb_dict, node_index, positive_edges, existing_set):

    print(f"\nSampling negatives (ratio={args.neg_ratio}) ...")
    negatives = sample_negatives(
        positive_edges, existing_set, node_index, args.neg_ratio
    )
    print(f"  Positives : {len(positive_edges)}")
    print(f"  Negatives : {len(negatives)}")

    all_edges  = positive_edges + negatives
    all_labels = [1] * len(positive_edges) + [0] * len(negatives)

    combined = list(zip(all_edges, all_labels))
    random.shuffle(combined)
    all_edges, all_labels = zip(*combined)
    all_edges  = list(all_edges)
    all_labels = list(all_labels)

    n       = len(all_edges)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * args.val_ratio)

    train_edges  = all_edges[:n_train]
    train_labels = all_labels[:n_train]
    val_edges    = all_edges[n_train:n_train + n_val]
    val_labels   = all_labels[n_train:n_train + n_val]
    test_edges   = all_edges[n_train + n_val:]
    test_labels  = all_labels[n_train + n_val:]

    print(f"\n  Train : {len(train_edges)}  |  Val : {len(val_edges)}  |  Test : {len(test_edges)}")

    train_hu, train_hv, train_y = edges_to_tensors(train_edges, train_labels, emb_dict)
    val_hu,   val_hv,   val_y   = edges_to_tensors(val_edges,   val_labels,   emb_dict)
    test_hu,  test_hv,  test_y  = edges_to_tensors(test_edges,  test_labels,  emb_dict)

    emb_dim   = train_hu.shape[1]
    predictor = LinkPredictor(emb_dim)
    optimiser = torch.optim.Adam(predictor.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=0.5, patience=10)

    best_val_auc = 0.0
    patience_cnt = 0
    best_state   = None

    print(f"\nTraining LinkPredictor for up to {args.epochs} epochs ...")
    print(f"{'Epoch':>6}  {'Train Loss':>11}  {'Val AUC':>9}  {'Val AP':>8}")
    print("─" * 42)

    for epoch in range(1, args.epochs + 1):
        predictor.train()
        optimiser.zero_grad()
        scores = predictor(train_hu, train_hv)
        loss   = F.binary_cross_entropy_with_logits(scores, train_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
        optimiser.step()

        predictor.eval()
        with torch.no_grad():
            val_scores = torch.sigmoid(predictor(val_hu, val_hv)).numpy()

        val_auc = roc_auc_score(val_y.numpy(), val_scores)
        val_ap  = average_precision_score(val_y.numpy(), val_scores)
        scheduler.step(val_auc)

        if epoch % 20 == 0 or epoch == 1:
            print(f"{epoch:>6}  {loss.item():>11.4f}  {val_auc:>9.4f}  {val_ap:>8.4f}")

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_state   = {k: v.clone() for k, v in predictor.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n  Early stop at epoch {epoch}  (best val AUC: {best_val_auc:.4f})")
                break

    if best_state:
        predictor.load_state_dict(best_state)

    predictor.eval()
    with torch.no_grad():
        test_scores = torch.sigmoid(predictor(test_hu, test_hv)).numpy()

    test_auc = roc_auc_score(test_y.numpy(), test_scores)
    test_ap  = average_precision_score(test_y.numpy(), test_scores)

    print(f"\n── Test metrics ─────────────────────────────────────────────────────")
    print(f"  AUC-ROC           : {test_auc:.4f}")
    print(f"  Average Precision : {test_ap:.4f}")
    if test_auc > 0.85:
        print("Strong signal — model is learning real ownership patterns")
    elif test_auc > 0.70:
        print("Moderate signal — predictions are indicative but noisy")
    else:
        print("Weak signal — graph may be too sparse for reliable link prediction")

    torch.save(predictor.state_dict(), OUT_LINK_MODEL)
    print(f"\n✓ Link predictor saved -> {OUT_LINK_MODEL}")

    return predictor, emb_dim


# ─────────────────────────────────────────────────────────────────────────────
# FIX 3 — Build valid dst set (min incoming degree filter)
# ─────────────────────────────────────────────────────────────────────────────

def build_valid_dst_set(dst_incoming, dst_type, use_filter):
    """
    Returns the set of dst indices that are valid scoring candidates.
    With filter ON:  only nodes that already have ≥1 incoming ownership edge.
    With filter OFF: all nodes of that type.
    """
    if not use_filter:
        return None   # None = no filter, accept all

    valid = {idx for (nt, idx), cnt in dst_incoming.items()
             if nt == dst_type and cnt >= 1}
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# Score all candidate missing links
# ─────────────────────────────────────────────────────────────────────────────

def score_missing_links(predictor, emb_dict, node_index,
                        existing_set, qid_lookup, dst_incoming, args):

    print(f"\nScoring all missing ownership candidates (top-K={args.top_k}) ...")

    use_dst_filter = not args.no_dst_filter
    if use_dst_filter:
        print("  Dst filter ON  — only scoring companies with ≥1 existing incoming ownership edge")
    else:
        print("  Dst filter OFF — scoring all companies as candidates")

    BATCH = 2048

    candidate_types = []
    if args.edge_types in ("all", "person_company"):
        candidate_types.append(("person", "company"))
    if args.edge_types in ("all", "company_company"):
        candidate_types.append(("company", "company"))

    all_results = []

    for (src_type, dst_type) in candidate_types:
        src_entries = node_index.get(src_type, node_index.get(src_type.title(), []))
        dst_entries = node_index.get(dst_type, node_index.get(dst_type.title(), []))

        src_emb = emb_dict.get(src_type, emb_dict.get(src_type.title()))
        dst_emb = emb_dict.get(dst_type, emb_dict.get(dst_type.title()))

        if src_emb is None or dst_emb is None:
            print(f"Embeddings not found for {src_type} or {dst_type} — skipping")
            continue

        # FIX 3: build valid destination set
        valid_dst = build_valid_dst_set(dst_incoming, dst_type, use_dst_filter)
        if valid_dst is not None:
            dst_entries = [(i, q, n) for i, q, n in dst_entries if i in valid_dst]
            print(f"  After dst filter: {len(dst_entries)} valid destination companies")

        total_candidates = len(src_entries) * len(dst_entries)
        print(f"  Scoring ({src_type})->({dst_type}): "
              f"{len(src_entries)} × {len(dst_entries)} = {total_candidates:,} candidates ...")

        h_u_buf, h_v_buf, meta_buf = [], [], []
        results = []

        def flush_batch():
            if not h_u_buf:
                return
            hu = torch.stack(h_u_buf)
            hv = torch.stack(h_v_buf)
            predictor.eval()
            with torch.no_grad():
                scores = torch.sigmoid(predictor(hu, hv)).numpy()
            for score, (si, sq, sn, di, dq, dn) in zip(scores, meta_buf):
                results.append({
                    "src_type":   src_type,
                    "src_qid":    sq,
                    "src_name":   sn,
                    "dst_type":   dst_type,
                    "dst_qid":    dq,
                    "dst_name":   dn,
                    "confidence": round(float(score), 4),
                })
            h_u_buf.clear()
            h_v_buf.clear()
            meta_buf.clear()

        for s_idx, s_qid, s_name in src_entries:
            if s_idx >= len(src_emb):
                continue
            for d_idx, d_qid, d_name in dst_entries:
                if d_idx >= len(dst_emb):
                    continue
                if s_idx == d_idx and src_type == dst_type:
                    continue
                if (src_type, s_idx, dst_type, d_idx) in existing_set:
                    continue

                h_u_buf.append(src_emb[s_idx])
                h_v_buf.append(dst_emb[d_idx])
                meta_buf.append((s_idx, s_qid, s_name, d_idx, d_qid, d_name))

                if len(h_u_buf) >= BATCH:
                    flush_batch()

        flush_batch()

        # ── FIX 2: popularity-bias penalty ───────────────────────────────────
        dst_counts  = Counter(r["dst_name"] for r in results)
        total_scored = len(results)

        for r in results:
            freq = dst_counts[r["dst_name"]] / total_scored if total_scored else 0
            if freq > POPULARITY_PENALTY_THRESHOLD:
                # Scale down proportionally — the more dominant, the bigger the cut
                penalty = (freq - POPULARITY_PENALTY_THRESHOLD) / (1 - POPULARITY_PENALTY_THRESHOLD)
                r["confidence_adjusted"] = round(r["confidence"] * (1 - 0.5 * penalty), 4)
            else:
                r["confidence_adjusted"] = r["confidence"]

        top = sorted(results, key=lambda x: x["confidence_adjusted"], reverse=True)[:args.top_k]
        all_results.extend(top)
        print(f"    → {len(results):,} candidates scored, top {len(top)} kept")

    # Final sort across all edge types by adjusted confidence
    all_results.sort(key=lambda x: x["confidence_adjusted"], reverse=True)

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def export(results, top_k):
    df = pd.DataFrame(results).head(top_k)
    df.to_csv(OUT_PREDS_CSV, index=False)
    print(f"\n✓ Predictions saved -> {OUT_PREDS_CSV}")

    print(f"\n── Top 20 predicted missing ownership links ─────────────────────────")
    print(f"{'Score':>7}  {'Adj Score':>9}  {'Owner':<28}  {'Owned':<28}  {'Type'}")
    print("─" * 90)
    for _, row in df.head(20).iterrows():
        edge_type = f"{row['src_type']}→{row['dst_type']}"
        adj = row.get("confidence_adjusted", row["confidence"])
        print(f"  {row['confidence']:.4f}    {adj:.4f}  "
              f"{str(row['src_name']):<28}  {str(row['dst_name']):<28}  {edge_type}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 60)
    print("  Missing Ownership Link Prediction  (v2)")
    print("=" * 60)
    print(f"  Edge types   : {args.edge_types}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  LR           : {args.lr}")
    print(f"  Neg ratio    : {args.neg_ratio}")
    print(f"  Val ratio    : {args.val_ratio}")
    print(f"  Top-K output : {args.top_k}")
    print(f"  Patience     : {args.patience}")
    print(f"  Dst filter   : {'OFF' if args.no_dst_filter else 'ON (≥1 incoming edge)'}")
    print("=" * 60 + "\n")

    emb_dict, node_index, positive_edges, existing_set, qid_lookup, dst_incoming = \
        load_data(args.edge_types)

    predictor, emb_dim = train(
        args, emb_dict, node_index, positive_edges, existing_set
    )

    results = score_missing_links(
        predictor, emb_dict, node_index,
        existing_set, qid_lookup, dst_incoming, args
    )

    export(results, args.top_k)

if __name__ == "__main__":
    main()