"""
02_train_graphsage.py
────────────────────────────────────────────────────────────────────────────────
Step 2 of the GraphSAGE pipeline.

Trains an unsupervised heterogeneous GraphSAGE on the graph produced by
01_extract_graph.py, then saves the learned node embeddings to disk.

Architecture
  ┌──────────────────────────────────────────────────────────────┐
  │  Per-type linear projection  →  hidden_dim                   │
  │  HeteroConv(SAGEConv) × 2 layers                             │
  │  L2-normalised output embeddings  (hidden_dim)               │
  └──────────────────────────────────────────────────────────────┘

Unsupervised loss  (standard GraphSAGE neighbour-prediction)
  For each node u, sample a positive v ∈ N(u) and Q negatives vₙ.
  L = -log σ(zᵤ·zᵥ) - Q·E[log σ(-zᵤ·zₙ)]

Since the graph is heterogeneous we sample positive pairs per edge type
and use all node types' embeddings together in the negative sampling pool.

Output
  embeddings.pt       — dict { node_type: (N, hidden_dim) float32 tensor }
  embeddings.csv      — flat table: node_type, internal_idx, qid, name, emb_0 … emb_{d-1}
  model.pt            — trained model weights (for inference / fine-tuning)

Usage
  python 02_train_graphsage.py
"""

import pickle, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv, LayerNorm
from torch_geometric.data import HeteroData

# ── Hyperparameters ───────────────────────────────────────────────────────────
HIDDEN_DIM    = 256    # embedding dimension
NUM_LAYERS    = 2      # GraphSAGE depth
EPOCHS        = 300
LR            = 1e-3
NEG_SAMPLES   = 20      # Q negative samples per positive pair
POS_PER_EPOCH = 2000   # positive pairs sampled per epoch (small graph → all fit)
WEIGHT_DECAY  = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IN_GRAPH    = "graph.pt"
IN_INDEX    = "node_index.pkl"
OUT_EMBEDDINGS    = "embeddings.pt"
OUT_EMBEDDINGS_CSV = "embeddings.csv"
OUT_MODEL   = "model.pt"


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class HeteroSAGE(nn.Module):
    """
    Two-layer heterogeneous GraphSAGE.

    Robustness fixes vs. naive implementation:
      1. Edge types are filtered at __init__ to only those whose src AND dst
         node type both appear in node_types. This prevents SAGEConv receiving
         a None tensor for a missing node type.
      2. After each HeteroConv call the output is *merged* back into h rather
         than replacing it — node types not touched by a given conv layer
         (because no edge ends at them in this pass) keep their previous
         embedding instead of disappearing from the dict.
    """

    def __init__(self, in_dim, hidden_dim, edge_types, node_types):
        super().__init__()
        self.node_types = node_types
        self.hidden_dim = hidden_dim

        # Per-type input projection
        self.proj = nn.ModuleDict({
            nt: nn.Linear(in_dim, hidden_dim)
            for nt in node_types
        })

        # Only keep edge types where BOTH endpoints have features
        valid = [(s, r, d) for (s, r, d) in edge_types
                 if s in node_types and d in node_types]
        self.valid_edge_types = valid
        print(f"  Valid edge types for conv: {len(valid)} / {len(edge_types)}")

        self.conv1 = HeteroConv(
            {et: SAGEConv(hidden_dim, hidden_dim, normalize=True) for et in valid},
            aggr="sum"
        )
        self.conv2 = HeteroConv(
            {et: SAGEConv(hidden_dim, hidden_dim, normalize=True) for et in valid},
            aggr="sum"
        )

        self.norm1 = nn.ModuleDict({nt: LayerNorm(hidden_dim) for nt in node_types})
        self.norm2 = nn.ModuleDict({nt: LayerNorm(hidden_dim) for nt in node_types})

    def _filtered(self, edge_index_dict):
        return {k: v for k, v in edge_index_dict.items()
                if k in self.valid_edge_types}

    @staticmethod
    def _merge(h_old, h_new):
        """Merge conv output into h, skipping None values."""
        h = dict(h_old)
        for nt, feat in h_new.items():
            if feat is not None:
                h[nt] = feat
        return h

    def forward(self, x_dict, edge_index_dict):
        # Input projection — only for node types present in x_dict
        h = {nt: F.relu(self.proj[nt](x))
             for nt, x in x_dict.items() if nt in self.proj}

        filt = self._filtered(edge_index_dict)

        # Conv layer 1 — merge so untouched node types survive
        h = self._merge(h, self.conv1(h, filt))
        h = {nt: F.relu(self.norm1[nt](feat)) for nt, feat in h.items()}

        # Conv layer 2
        h = self._merge(h, self.conv2(h, filt))
        h = {nt: self.norm2[nt](feat) for nt, feat in h.items()}

        # L2 normalise (cosine-similarity loss works on unit vectors)
        h = {nt: F.normalize(feat, p=2, dim=-1) for nt, feat in h.items()}
        return h



# ─────────────────────────────────────────────────────────────────────────────
# Unsupervised loss helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_pos_pairs(data):
    """
    Collect all (src_type, src_idx, dst_type, dst_idx) positive neighbour pairs
    from forward edges only (skip rev_ edges to avoid double-counting).
    """
    pairs = []
    for (src_t, rel, dst_t), store in data.edge_items():
        if rel.startswith("rev_"):
            continue
        ei = store.edge_index  # shape (2, E)
        for i in range(ei.shape[1]):
            pairs.append((src_t, int(ei[0, i]), dst_t, int(ei[1, i])))
    return pairs


def unsupervised_loss(emb_dict, pos_pairs, node_sizes, neg_samples=10):
    if not pos_pairs:
        return torch.tensor(0.0, device=next(iter(emb_dict.values())).device)

    device = next(iter(emb_dict.values())).device

    sample = random.sample(pos_pairs, min(POS_PER_EPOCH, len(pos_pairs)))

    src_types = [p[0] for p in sample]
    src_idxs  = [p[1] for p in sample]
    dst_types = [p[2] for p in sample]
    dst_idxs  = [p[3] for p in sample]

    z_src = torch.stack([emb_dict[t][i] for t, i in zip(src_types, src_idxs)])
    z_dst = torch.stack([emb_dict[t][i] for t, i in zip(dst_types, dst_idxs)])

    # normalize (important for stability )
    z_src = F.normalize(z_src, dim=-1)
    z_dst = F.normalize(z_dst, dim=-1)

    pos_score = (z_src * z_dst).sum(dim=-1)

    neg_scores = []

    all_types = list(node_sizes.keys())

    for k in range(len(sample)):
        t = src_types[k]

        # mix: 70% same-type, 30% random-type
        same_n = int(neg_samples * 0.7)
        rand_n = neg_samples - same_n

        neg_same_idx = torch.randint(0, node_sizes[t], (same_n,), device=device)
        neg_same = emb_dict[t][neg_same_idx]

        rand_t = random.choice(all_types)
        neg_rand_idx = torch.randint(0, node_sizes[rand_t], (rand_n,), device=device)
        neg_rand = emb_dict[rand_t][neg_rand_idx]

        z_neg = torch.cat([neg_same, neg_rand], dim=0)

        score = (z_src[k].unsqueeze(0) * z_neg).sum(dim=-1)
        neg_scores.append(score)

    neg_scores = torch.stack(neg_scores)  # (B, Q)

    # -------------------------
    # stabilized sigmoid loss (BEST-performing family)
    # -------------------------
    pos_loss = -F.logsigmoid(pos_score).mean()
    neg_loss = -F.logsigmoid(-neg_scores).mean()

    loss = pos_loss + 0.5 * neg_loss  # <-scaling fix

    return loss


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")

    # ── Load graph ────────────────────────────────────────────────────────────
    data: HeteroData = torch.load(IN_GRAPH,weights_only=False)
    with open(IN_INDEX, "rb") as f:
        node_index = pickle.load(f)

    node_types = data.node_types
    edge_types = data.edge_types

    in_dim = data[node_types[0]].x.shape[1]

    print(f"Node types : {node_types}")
    print(f"Edge types : {len(edge_types)}")
    print(f"Feature dim: {in_dim}")

    
    data = data.to(DEVICE)

    x_dict         = {nt: data[nt].x for nt in node_types}
    edge_index_dict = {et: data[et].edge_index for et in edge_types}
    node_sizes      = {nt: data[nt].num_nodes for nt in node_types}

    # ── Pre-collect positive pairs (on CPU for random.sample) ────────────────
    data_cpu = torch.load(IN_GRAPH,weights_only=False)  # reload on CPU for indexing
    pos_pairs = build_pos_pairs(data_cpu)
    print(f"Positive pairs: {len(pos_pairs):,}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = HeteroSAGE(
        in_dim=in_dim,
        hidden_dim=HIDDEN_DIM,
        edge_types=edge_types,
        node_types=node_types,
    ).to(DEVICE)

    optimiser = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=EPOCHS, eta_min=1e-5
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\nTraining for {EPOCHS} epochs ...")
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimiser.zero_grad()

        emb_dict = model(x_dict, edge_index_dict)
        loss     = unsupervised_loss(emb_dict, pos_pairs, node_sizes)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        scheduler.step()

        loss_val = loss.item()
        if loss_val < best_loss:
            best_loss  = loss_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>4}  loss={loss_val:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

    print(f"\nBest loss: {best_loss:.4f}")

    # ── Extract final embeddings using best weights ────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        emb_dict = model(x_dict, edge_index_dict)

    emb_dict_cpu = {nt: emb.cpu() for nt, emb in emb_dict.items()}

    # ── Save embeddings.pt ───────────────────────────────────────────────────
    torch.save(emb_dict_cpu, OUT_EMBEDDINGS)

    # ── Save embeddings.csv (flat, human-readable) ───────────────────────────
    import csv
    cols = ["node_type", "internal_idx", "qid", "name"] + \
           [f"emb_{i}" for i in range(HIDDEN_DIM)]

    with open(OUT_EMBEDDINGS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for nt in node_types:
            emb  = emb_dict_cpu[nt].numpy()
            rows = node_index.get(nt, [])
            for idx, qid, name in rows:
                if idx < len(emb):
                    row = [nt, idx, qid, name] + emb[idx].tolist()
                    w.writerow(row)

    # ── Save model ────────────────────────────────────────────────────────────
    torch.save({"model_state": best_state,
                "hyperparams": {"hidden_dim": HIDDEN_DIM,
                                "in_dim": in_dim,
                                "num_layers": NUM_LAYERS}}, OUT_MODEL)

    print(f"\nSaved:")
    print(f"  {OUT_EMBEDDINGS}")
    print(f"  {OUT_EMBEDDINGS_CSV}")
    print(f"  {OUT_MODEL}")
    print("→ Run 03_cluster.py next")


if __name__ == "__main__":
    main()