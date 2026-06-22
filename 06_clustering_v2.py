"""
Step 3 GraphSAGE Clustering + Visualization
────────────────────────────────────────────────────────────────────────────────
Usage examples:

  # All node types together (default)
  python 03_cluster.py

  # Only persons and companies together
  python 03_cluster.py --types person company

  # Each node type clustered independently
  python 03_cluster.py --mode separate

  # Specific types, separately, fix K=6
  python 03_cluster.py --mode separate --types person company --k 6

  # All types together, skip HDBSCAN (faster)
  python 03_cluster.py --no-hdbscan

Modes
  all      : all selected node types in one joint embedding space (default)
  separate : each node type gets its own KMeans + UMAP + chart
"""

import argparse, pickle, warnings, textwrap
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

IN_EMBEDDINGS = "embeddings.pt"
IN_INDEX      = "node_index.pkl"

AVAILABLE_TYPES = ["person", "company", "organization", "university", "entity"]

KMEANS_K_RANGE      = range(3, 16)
UMAP_NEIGHBORS      = 15
UMAP_MIN_DIST       = 0.1
UMAP_METRIC         = "cosine"
RANDOM_SEED         = 42
HDBSCAN_MIN_CLUSTER = 5
HDBSCAN_MIN_SAMPLES = 3

NODE_TYPE_SYMBOLS = {
    "person":       "circle",
    "company":      "square",
    "organization": "diamond",
    "university":   "cross",
    "entity":       "triangle-up",
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""
            Cluster GraphSAGE embeddings from your Billionaires KG.

            Modes:
              all      — all selected types in one joint space  (default)
              separate — each type gets its own independent clustering

            Examples:
              python 03_cluster.py
              python 03_cluster.py --types person company
              python 03_cluster.py --mode separate
              python 03_cluster.py --mode separate --types person company --k 6
        """)
    )
    p.add_argument(
        "--mode", choices=["all", "separate"], default="all",
        help="Cluster all selected types together or each independently (default: all)"
    )
    p.add_argument(
        "--types", nargs="+",
        choices=AVAILABLE_TYPES, default=AVAILABLE_TYPES,
        metavar="TYPE",
        help=f"Node types to include. Choose from: {AVAILABLE_TYPES}. Default: all"
    )
    p.add_argument(
        "--k", type=int, default=None,
        help="Fix KMeans K instead of searching automatically"
    )
    p.add_argument(
        "--no-hdbscan", action="store_true",
        help="Skip HDBSCAN (faster, KMeans only)"
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_embeddings(selected_types):
    emb_dict = torch.load(IN_EMBEDDINGS)
    with open(IN_INDEX, "rb") as f:
        node_index = pickle.load(f)

    rows, embs = [], []
    for node_type in selected_types:
        if node_type not in emb_dict:
            print(f"  ⚠ '{node_type}' not in embeddings — skipping")
            continue
        if node_type not in node_index:
            print(f"  ⚠ '{node_type}' not in node_index — skipping")
            continue
        emb_matrix = emb_dict[node_type].numpy()
        for (idx, qid, name) in node_index[node_type]:
            if idx >= len(emb_matrix):
                continue
            rows.append({"node_type": node_type, "internal_idx": idx,
                         "qid": qid, "name": name})
            embs.append(emb_matrix[idx])

    if not rows:
        raise ValueError(f"No nodes found for types: {selected_types}")

    df  = pd.DataFrame(rows)
    mat = np.array(embs, dtype=np.float32)
    return df, mat


# ─────────────────────────────────────────────────────────────────────────────
# Clustering
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_k(mat, label=""):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    tag = f" [{label}]" if label else ""
    print(f"\n  Searching K in {list(KMEANS_K_RANGE)}{tag} ...")

    best_k, best_sil = list(KMEANS_K_RANGE)[0], -1
    for k in KMEANS_K_RANGE:
        if k >= len(mat):          # can't have more clusters than points
            break
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(mat)
        if len(set(labels)) < 2:
            continue
        sil = silhouette_score(mat, labels, metric="cosine",
                               sample_size=min(1000, len(mat)))
        print(f"    K={k:>2}  silhouette={sil:.4f}")
        if sil > best_sil:
            best_sil, best_k = sil, k

    print(f"  → Best K: {best_k}  (silhouette={best_sil:.4f})")
    return best_k


def run_kmeans(mat, k, label=""):
    from sklearn.cluster import KMeans
    tag = f" [{label}]" if label else ""
    print(f"  KMeans K={k}{tag} ...")
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=20)
    labels = km.fit_predict(mat)
    sizes = {i: int((labels==i).sum()) for i in range(k)}
    print(f"    Cluster sizes: {sizes}")
    return labels


def run_hdbscan(mat, label=""):
    import hdbscan
    tag = f" [{label}]" if label else ""
    print(f"  HDBSCAN{tag} ...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=max(3, HDBSCAN_MIN_CLUSTER),
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(mat)
    n_cl   = len(set(labels)) - (1 if -1 in labels else 0)
    noise  = int((labels == -1).sum())
    print(f"    Clusters: {n_cl}  |  Noise: {noise} ({100*noise/len(labels):.1f}%)")
    return labels, n_cl


def run_umap(mat, label=""):
    import umap
    tag = f" [{label}]" if label else ""
    print(f"  UMAP{tag} ...")
    reducer = umap.UMAP(
        n_neighbors=min(UMAP_NEIGHBORS, len(mat) - 1),
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_SEED,
        n_components=2,
        verbose=False,
    )
    return reducer.fit_transform(mat)


# ─────────────────────────────────────────────────────────────────────────────
# Plotly chart builder
# ─────────────────────────────────────────────────────────────────────────────

def build_chart(df, color_col, title, shape_by_type=True):
    """
    Returns a plotly Figure.
    color_col : column name holding cluster label (int)
    shape_by_type : use different marker shapes per node_type
    """
    import plotly.graph_objects as go

    fig = go.Figure()

    # Colour palette — one per cluster
    palette = [
        "#4C9BE8","#E8834C","#6DBE6D","#C084D4","#E8D44C",
        "#E86B6B","#4CE8C9","#E84CB5","#9BE84C","#8C8CE8",
        "#E8B44C","#4CE87A","#E84C4C","#4CB5E8","#D4C084",
    ]

    for grp in sorted(df[color_col].unique()):
        grp_label = "Noise" if grp == -1 else f"Cluster {grp}"
        color     = "#555555" if grp == -1 else palette[grp % len(palette)]
        sub       = df[df[color_col] == grp]

        if shape_by_type:
            for nt in sub["node_type"].unique():
                nt_sub = sub[sub["node_type"] == nt]
                fig.add_trace(go.Scatter(
                    x=nt_sub["x"], y=nt_sub["y"],
                    mode="markers",
                    name=f"{grp_label} · {nt}",
                    legendgroup=str(grp),
                    marker=dict(
                        symbol=NODE_TYPE_SYMBOLS.get(nt, "circle"),
                        color=color, size=7, opacity=0.8,
                        line=dict(width=0.5, color="rgba(255,255,255,0.3)"),
                    ),
                    text=nt_sub.apply(
                        lambda r: (f"<b>{r['name'] or r['qid']}</b><br>"
                                   f"Type: {r['node_type']}<br>"
                                   f"QID: {r['qid']}<br>"
                                   f"Cluster: {r[color_col]}"),
                        axis=1),
                    hoverinfo="text",
                ))
        else:
            fig.add_trace(go.Scatter(
                x=sub["x"], y=sub["y"],
                mode="markers",
                name=grp_label,
                marker=dict(
                    symbol=NODE_TYPE_SYMBOLS.get(sub["node_type"].iloc[0], "circle"),
                    color=color, size=7, opacity=0.8,
                    line=dict(width=0.5, color="rgba(255,255,255,0.3)"),
                ),
                text=sub.apply(
                    lambda r: (f"<b>{r['name'] or r['qid']}</b><br>"
                               f"QID: {r['qid']}<br>"
                               f"Cluster: {r[color_col]}"),
                    axis=1),
                hoverinfo="text",
            ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#0F1117", paper_bgcolor="#0F1117",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(255,255,255,0.05)",
                    bordercolor="rgba(255,255,255,0.1)", borderwidth=1,
                    font=dict(size=9), itemsizing="constant"),
        width=1300, height=750,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# HTML assembly (tabs for multiple charts)
# ─────────────────────────────────────────────────────────────────────────────

LEGEND_NOTE = (
    "Shapes: ● Person &nbsp;■ Company &nbsp;◆ Organization "
    "&nbsp;✕ University &nbsp;▲ Entity &nbsp;|&nbsp; Hover for details"
)

def make_html(tabs):
    """
    tabs : list of (tab_label, plotly_figure)
    First tab is active by default.
    """
    tab_buttons = "\n".join(
        f'<div class="tab{" active" if i==0 else ""}" '
        f'onclick="show(\'p{i}\',this)">{label}</div>'
        for i, (label, _) in enumerate(tabs)
    )
    panels = "\n".join(
        f'<div id="p{i}" class="panel{" active" if i==0 else ""}">'
        f'{fig.to_html(full_html=False, include_plotlyjs="cdn" if i==0 else False)}'
        f'</div>'
        for i, (_, fig) in enumerate(tabs)
    )
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>GraphSAGE Clusters — Billionaires KG</title>
  <style>
    body  {{ background:#0F1117; color:white; font-family:sans-serif;
             margin:0; padding:16px; }}
    h1    {{ font-size:1.3em; margin-bottom:6px; }}
    .note {{ font-size:0.8em; color:#888; margin-bottom:10px; }}
    .tabs {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:14px; }}
    .tab  {{ padding:7px 16px; background:#1E222D; border:1px solid #333;
             border-radius:6px; cursor:pointer; font-size:0.85em; }}
    .tab.active  {{ background:#4C9BE8; border-color:#4C9BE8; }}
    .panel       {{ display:none; }}
    .panel.active{{ display:block; }}
  </style>
</head>
<body>
  <h1>🌐 GraphSAGE Clusters — Billionaires Knowledge Graph</h1>
  <p class="note">{LEGEND_NOTE}</p>
  <div class="tabs">{tab_buttons}</div>
  {panels}
  <script>
    function show(id,el){{
      document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
      document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      el.classList.add('active');
    }}
  </script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def cluster_report(df, cluster_col, label="KMeans"):
    lines = [f"\n{'═'*65}", f"  {label} — CLUSTER COMPOSITION", f"{'═'*65}"]
    clusters = sorted(df[cluster_col].unique())
    for c in clusters:
        sub   = df[df[cluster_col] == c]
        tag   = "Noise" if c == -1 else f"Cluster {c}"
        lines.append(f"\n┌─ {tag}  ({len(sub)} nodes)")
        for nt, cnt in sub["node_type"].value_counts().items():
            pct = 100 * cnt / len(sub)
            bar = "█" * int(pct / 5)
            lines.append(f"│  {nt:<16} {cnt:>4}  {pct:>5.1f}%  {bar}")
        persons = sub[sub["node_type"]=="person"]["name"].dropna().head(6).tolist()
        if persons:
            lines.append(f"│  Persons  : {', '.join(persons)}")
        cos = sub[sub["node_type"]=="company"]["name"].dropna().head(4).tolist()
        if cos:
            lines.append(f"│  Companies: {', '.join(cos)}")
        lines.append(f"└{'─'*55}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CSV export
# ─────────────────────────────────────────────────────────────────────────────

def export_csv(df, filename):
    cols = ["qid","node_type","name"]
    extra = [c for c in df.columns if c not in cols
             and c not in ("internal_idx","x","y")]
    umap  = [c for c in df.columns if c in ("x","y")]

    out = df[cols + extra + umap].copy()
    rename = {"x":"umap_x","y":"umap_y"}
    out.rename(columns=rename, inplace=True)
    out.to_csv(filename, index=False)
    print(f"  Saved -> {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# Run modes
# ─────────────────────────────────────────────────────────────────────────────

def run_all(args, df, mat):
    """All selected types clustered in one joint space."""
    print(f"\n[ MODE: ALL TOGETHER — types: {df['node_type'].unique().tolist()} ]")

    k = args.k or find_optimal_k(mat)
    km_labels = run_kmeans(mat, k)
    coords    = run_umap(mat)

    df["x"] = coords[:,0]; df["y"] = coords[:,1]
    df["kmeans_cluster"] = km_labels

    tabs = []
    tabs.append((f"KMeans (K={k})",
                 build_chart(df, "kmeans_cluster",
                             f"All types — KMeans K={k}",
                             shape_by_type=True)))

    if not args.no_hdbscan:
        hdb_labels, _ = run_hdbscan(mat)
        df["hdbscan_cluster"] = hdb_labels
        tabs.append(("HDBSCAN",
                     build_chart(df, "hdbscan_cluster",
                                 "All types — HDBSCAN",
                                 shape_by_type=True)))

    out_html = "clusters_all.html"
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(make_html(tabs))
    print(f"\n  Chart -> {out_html}")

    print(cluster_report(df, "kmeans_cluster", f"KMeans K={k}"))
    if "hdbscan_cluster" in df:
        print(cluster_report(df, "hdbscan_cluster", "HDBSCAN"))

    export_csv(df, "cluster_assignments_all.csv")


def run_separate(args, selected_types, emb_dict, node_index):
    """Each node type clustered independently, one tab per type in the HTML."""
    print(f"\n[ MODE: SEPARATE — types: {selected_types} ]")

    all_dfs = []
    tabs = []

    for nt in selected_types:
        if nt not in emb_dict or nt not in node_index:
            print(f"  Skipping {nt} — not in embeddings/index")
            continue

        print(f"\n── {nt.upper()} ─────────────────────────────")
        emb_matrix = emb_dict[nt].numpy()

        rows, embs = [], []
        for (idx, qid, name) in node_index[nt]:
            if idx >= len(emb_matrix): continue
            rows.append({"node_type":nt,"internal_idx":idx,"qid":qid,"name":name})
            embs.append(emb_matrix[idx])

        if len(rows) < 4:
            print(f"  Only {len(rows)} nodes — skipping (need ≥ 4)")
            continue

        df_nt  = pd.DataFrame(rows)
        mat_nt = np.array(embs, dtype=np.float32)
        print(f"  {len(df_nt)} nodes, embedding dim {mat_nt.shape[1]}")

        k = args.k or find_optimal_k(mat_nt, label=nt)
        km_labels = run_kmeans(mat_nt, k, label=nt)
        coords    = run_umap(mat_nt, label=nt)

        df_nt["x"] = coords[:,0]; df_nt["y"] = coords[:,1]
        df_nt["kmeans_cluster"] = km_labels

        if not args.no_hdbscan:
            hdb_labels, _ = run_hdbscan(mat_nt, label=nt)
            df_nt["hdbscan_cluster"] = hdb_labels

        # Two tabs per type: KMeans and HDBSCAN
        tabs.append((f"{nt} KMeans K={k}",
                     build_chart(df_nt, "kmeans_cluster",
                                 f"{nt.title()} — KMeans K={k}",
                                 shape_by_type=False)))
        if "hdbscan_cluster" in df_nt:
            tabs.append((f"{nt} HDBSCAN",
                         build_chart(df_nt, "hdbscan_cluster",
                                     f"{nt.title()} — HDBSCAN",
                                     shape_by_type=False)))

        print(cluster_report(df_nt, "kmeans_cluster", f"{nt} KMeans"))
        export_csv(df_nt, f"cluster_assignments_{nt}.csv")
        all_dfs.append(df_nt)

    out_html = "clusters_separate.html"
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(make_html(tabs))
    print(f"\n  Chart -> {out_html}")

    # Also write a combined CSV with all types
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        export_csv(combined, "cluster_assignments_separate_combined.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 60)
    print(f"  Mode   : {args.mode}")
    print(f"  Types  : {args.types}")
    print(f"  K      : {args.k or 'auto'}")
    print(f"  HDBSCAN: {'no' if args.no_hdbscan else 'yes'}")
    print("=" * 60)

    emb_dict = torch.load(IN_EMBEDDINGS)
    with open(IN_INDEX, "rb") as f:
        node_index = pickle.load(f)

    if args.mode == "all":
        df, mat = load_embeddings(args.types)
        run_all(args, df, mat)
    else:
        run_separate(args, args.types, emb_dict, node_index)

    print("\nDone! → Next: python 04_wealth_prediction.py")


if __name__ == "__main__":
    main()