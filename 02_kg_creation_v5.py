"""
Billionaire Knowledge Graph — KG Construction v3
=================================================
Builds a weighted MultiDiGraph from the three CSVs produced by
01_data_collection_v5.py, runs a full analysis suite, and produces
Gephi-optimised exports.

What's new in v3
----------------
  ★ v5 schema — picks up all new columns:
      persons : sourcecompany, self_made, philanthropy_score, title,
                organization, rank, state, city
      entities: stock_exchange, parent_company, data_source
  ★ Position-node filter — QIDs that represent roles/positions
    (chairperson, CEO, etc.) are dropped before graph construction
  ★ Entity reclassifier — keyword-based re-typing of nodes that
    Wikidata returned as generic "entity" but are clearly universities,
    schools, companies, etc.
  ★ Gephi-ready GraphML  — node size, color, community pre-baked
  ★ Person projection    — billionaires only, edges = shared entities
  ★ Temporal edges       — start_time / end_time on edges

Graph model
-----------
  Full graph  : persons + entities, directed person ──relation──▶ entity
                MultiDiGraph (multiple edge types per pair)
  Projection  : persons only, undirected, weighted by shared-entity count

Usage
-----
  pip install networkx pandas python-louvain
  python 02_kg_creation_v3.py --data data/
  python 02_kg_creation_v3.py --data data/ --path-from "Elon Musk" --path-to "Bill Gates"
"""

import argparse
import pickle
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import networkx as nx

try:
    import community as community_louvain
    HAS_LOUVAIN = True
except ImportError:
    HAS_LOUVAIN = False
    warnings.warn("python-louvain not installed — community detection skipped.\n"
                  "  pip install python-louvain")


# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────

RELATION_PRIORITY = {
    "founded":          10,
    "owner_of":          9,
    "board_chair_of":    8,
    "board_member_of":   7,
    "position_held":     6,
    "employer":          5,
    "invested_in":       5,
    "represents":        4,
    "member_of_org":     3,
    "educated_at":       3,
    "participated_in":   2,
    "spouse":            2,
    "child":             1, "father": 1, "mother": 1, "sibling": 1,
}

NODE_COLORS_HEX = {
    "person":          "#4E79A7",
    "company":         "#F28E2B",
    "university":      "#59A14F",
    "org":             "#E15759",
    "nonprofit":       "#B07AA1",
    "political_party": "#FF9DA7",
    "school":          "#9C755F",
    "entity":          "#BAB0AC",
}

# Keywords used to reclassify generic "entity" nodes
ENTITY_RECLASSIFY = {
    "university":      ["university", "college", "institute of technology",
                        "école polytechnique", "grande école", "higher education",
                        "research institute", "academia"],
    "school":          ["school", "lycée", "gymnasium", "academy", "high school",
                        "preparatory"],
    "company":         ["company", "corporation", "inc.", "ltd", "llc", "group",
                        "holdings", "enterprise", "bank", "fund", "investment",
                        "ventures", "capital"],
    "nonprofit":       ["foundation", "charity", "non-profit", "nonprofit",
                        "trust", "association", "society"],
    "org":             ["organization", "organisation", "committee", "council",
                        "institute", "club", "league", "union", "alliance",
                        "consortium"],
    "political_party": ["party", "political"],
}

# Position/role QIDs to drop entirely (they are Wikidata abstract roles,
# not real entities worth connecting in the graph)
POSITION_KEYWORDS = [
    "chairperson", "chief executive", "ceo", "president", "director",
    "officer", "member of", "secretary", "treasurer", "commissioner",
    "representative", "senator", "governor", "minister", "chancellor",
    "rector", "dean", "professor", "judge",
]


# ──────────────────────────────────────────────────────────────
# UTILS
# ──────────────────────────────────────────────────────────────

def _safe_float(val) -> float:
    try:    return float(val)
    except: return 0.0


def _reclassify_entity(node_type: str, label: str, description: str,
                       industry: str) -> str:
    """
    If node_type is already specific, keep it.
    If it's 'entity', try to infer a better type from label/description/industry.
    """
    if node_type and node_type != "entity":
        return node_type
    text = " ".join([label, description, industry]).lower()
    for new_type, keywords in ENTITY_RECLASSIFY.items():
        if any(kw in text for kw in keywords):
            return new_type
    return "entity"


def _is_position_node(label: str, description: str) -> bool:
    """Return True if this node looks like an abstract role/position."""
    text = (label + " " + description).lower()
    return any(kw in text for kw in POSITION_KEYWORDS)


# ──────────────────────────────────────────────────────────────
# 1. LOAD
# ──────────────────────────────────────────────────────────────

def load_data(data_dir: Path):
    persons_df  = pd.read_csv(data_dir / "nodes_persons.csv",  dtype=str).fillna("")
    entities_df = pd.read_csv(data_dir / "nodes_entities.csv", dtype=str).fillna("")
    edges_df    = pd.read_csv(data_dir / "edges.csv",          dtype=str).fillna("")
    print(f"[✓] Loaded  persons={len(persons_df)}  "
          f"entities={len(entities_df)}  edges={len(edges_df)}")
    return persons_df, entities_df, edges_df


# ──────────────────────────────────────────────────────────────
# 2. FILTER & RECLASSIFY ENTITIES
# ──────────────────────────────────────────────────────────────

def clean_entities(entities_df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Drop position/role nodes (chairperson, CEO titles, etc.)
    2. Reclassify generic 'entity' nodes by label/description keywords.
    """
    before = len(entities_df)

    # Drop position nodes
    mask_pos = entities_df.apply(
        lambda r: _is_position_node(
            r.get("label", ""), r.get("description", "")
        ), axis=1
    )
    entities_df = entities_df[~mask_pos].copy()
    dropped_pos = before - len(entities_df)

    # Reclassify entity types
    entities_df["node_type"] = entities_df.apply(
        lambda r: _reclassify_entity(
            r.get("node_type", "entity"),
            r.get("label", ""),
            r.get("description", ""),
            r.get("industry", ""),
        ), axis=1
    )

    reclassified = (entities_df["node_type"] != "entity").sum()
    print(f"[✓] Entity cleanup: dropped {dropped_pos} position nodes, "
          f"reclassified {reclassified} generic → typed")
    return entities_df


# ──────────────────────────────────────────────────────────────
# 3. HUB SCORES
# ──────────────────────────────────────────────────────────────

def compute_hub_scores(edges_df: pd.DataFrame) -> dict:
    hub: dict[str, set] = defaultdict(set)
    for _, row in edges_df.iterrows():
        hub[row["target"]].add(row["source"])
    return {qid: len(persons) for qid, persons in hub.items()}


# ──────────────────────────────────────────────────────────────
# 4. BUILD FULL MULTIDIGRAPH
# ──────────────────────────────────────────────────────────────

def build_graph(persons_df, entities_df, edges_df):
    G = nx.MultiDiGraph()
    hub_scores = compute_hub_scores(edges_df)

    # ── person nodes ──────────────────────────────────────────
    for _, row in persons_df.iterrows():
        nw = _safe_float(row.get("net_worth_usd_m", ""))
        G.add_node(
            row["id"],
            node_type          = "person",
            label              = row.get("label", row["id"]),
            qid                = row.get("qid", ""),
            net_worth          = nw,
            country            = row.get("country", ""),
            citizenship        = row.get("citizenship", ""),
            industry           = row.get("industry", ""),
            sourcecompany      = row.get("sourcecompany", ""),
            organization       = row.get("organization", ""),
            title              = row.get("title", ""),
            birth_date         = row.get("birth_date", ""),
            gender             = row.get("gender", ""),
            age                = row.get("age", ""),
            self_made          = row.get("self_made", ""),
            philanthropy_score = row.get("philanthropy_score", ""),
            rank               = row.get("rank", ""),
            state              = row.get("state", ""),
            city               = row.get("city", ""),
            hub_score          = 0,
            viz_size           = max(10.0, min(60.0, (nw ** 0.35) if nw > 0 else 10.0)),
            viz_color          = NODE_COLORS_HEX["person"],
            community          = -1,
        )

    # ── entity nodes ──────────────────────────────────────────
    for _, row in entities_df.iterrows():
        qid   = row["qid"]
        ntype = row.get("node_type", "entity")
        hs    = hub_scores.get(qid, 0)
        G.add_node(
            qid,
            node_type      = ntype,
            label          = row.get("label", qid),
            qid            = qid,
            description    = row.get("description", ""),
            country        = row.get("country", ""),
            industry       = row.get("industry", ""),
            founded_date   = row.get("founded_date", ""),
            founder        = row.get("founder", ""),
            headquarters   = row.get("headquarters", ""),
            location       = row.get("location", ""),
            employee_count = row.get("employee_count", ""),
            stock_exchange = row.get("stock_exchange", ""),
            parent_company = row.get("parent_company", ""),
            data_source    = row.get("data_source", "wikidata"),
            hub_score      = hs,
            viz_size       = max(8.0, min(80.0, 8.0 + hs * 3.5)),
            viz_color      = NODE_COLORS_HEX.get(ntype, NODE_COLORS_HEX["entity"]),
            community      = -1,
        )

    # ── edges ─────────────────────────────────────────────────
    skipped = 0
    for _, row in edges_df.iterrows():
        src = row["source"]
        tgt = row["target"]
        if src not in G or tgt not in G:
            skipped += 1
            continue
        G.add_edge(
            src, tgt,
            relation          = row.get("relation", ""),
            relation_priority = RELATION_PRIORITY.get(row.get("relation", ""), 1),
            weight            = float(hub_scores.get(tgt, 1)),
            target_label      = row.get("target_label", ""),
            target_type       = row.get("target_type", ""),
            data_source       = row.get("data_source", "wikidata"),
            start_time        = row.get("start_time", ""),
            end_time          = row.get("end_time", ""),
        )

    if skipped:
        print(f"  [!] Skipped {skipped} edges — endpoints not in node set "
              f"(likely filtered position nodes)")
    print(f"[✓] Graph   nodes={G.number_of_nodes()}  "
          f"edges={G.number_of_edges()}  (MultiDiGraph)")
    return G, hub_scores


# ──────────────────────────────────────────────────────────────
# 5. ANALYSIS
# ──────────────────────────────────────────────────────────────

def analysis_basic(G: nx.MultiDiGraph, hub_scores: dict):
    print("\n" + "═"*60)
    print("  A. BASIC STATISTICS")
    print("═"*60)
    print(f"  Nodes   : {G.number_of_nodes():,}")
    print(f"  Edges   : {G.number_of_edges():,}")

    persons = [n for n, d in G.nodes(data=True) if d.get("node_type") == "person"]
    print(f"  Persons : {len(persons):,}")

    type_counts = Counter(
        d.get("node_type") for _, d in G.nodes(data=True)
        if d.get("node_type") != "person"
    )
    print("\n  Entity type breakdown:")
    for t, c in type_counts.most_common():
        print(f"    {t:<20} {c:>5}")

    rel_counts = Counter(d.get("relation") for _, _, d in G.edges(data=True))
    print("\n  Relation breakdown:")
    for r, c in rel_counts.most_common():
        print(f"    {r:<25} {c:>5}")

    top_hubs = sorted(hub_scores.items(), key=lambda x: x[1], reverse=True)[:20]
    print("\n  Top-20 entity hubs:")
    print(f"  {'QID':<12} {'Label':<35} {'Type':<15} {'Billionaires':>12}")
    print("  " + "─"*76)
    for qid, score in top_hubs:
        nd    = G.nodes.get(qid, {})
        label = nd.get("label", qid)[:33]
        ntype = nd.get("node_type", "?")
        print(f"  {qid:<12} {label:<35} {ntype:<15} {score:>12}")


def analysis_centrality(G: nx.MultiDiGraph) -> pd.DataFrame:
    print("\n" + "═"*60)
    print("  B. CENTRALITY")
    print("═"*60)

    SG = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1)
        if SG.has_edge(u, v):
            SG[u][v]["weight"] = max(SG[u][v]["weight"], w)
        else:
            SG.add_edge(u, v, weight=w)
    for n, data in G.nodes(data=True):
        SG.add_node(n, **data)

    deg_cen = nx.degree_centrality(SG)
    pr      = nx.pagerank(SG, weight="weight", alpha=0.85)
    UG      = SG.to_undirected()
    k       = min(500, UG.number_of_nodes())
    bet_cen = nx.betweenness_centrality(UG, k=k, normalized=True, weight="weight")

    nx.set_node_attributes(G, deg_cen,  "degree_centrality")
    nx.set_node_attributes(G, pr,       "pagerank")
    nx.set_node_attributes(G, bet_cen,  "betweenness")

    rows = []
    for node in G.nodes():
        nd = G.nodes[node]
        rows.append({
            "id":               node,
            "label":            nd.get("label", node),
            "node_type":        nd.get("node_type", ""),
            "hub_score":        nd.get("hub_score", 0),
            "degree_centrality":round(deg_cen.get(node, 0), 6),
            "pagerank":         round(pr.get(node, 0), 8),
            "betweenness":      round(bet_cen.get(node, 0), 6),
        })
    df = pd.DataFrame(rows).sort_values("pagerank", ascending=False)

    print("\n  Top-15 by PageRank:")
    print(f"  {'Label':<35} {'Type':<15} {'PageRank':>10} {'Deg.Cen':>10} {'Hub':>6}")
    print("  " + "─"*80)
    for _, r in df.head(15).iterrows():
        print(f"  {str(r['label'])[:33]:<35} {r['node_type']:<15} "
              f"{r['pagerank']:>10.6f} {r['degree_centrality']:>10.4f} "
              f"{int(r['hub_score']):>6}")

    print("\n  Top-15 Betweenness (bridges):")
    for _, r in df.nlargest(15, "betweenness").iterrows():
        print(f"  {str(r['label'])[:33]:<35} {r['node_type']:<15} "
              f"{r['betweenness']:>10.6f}")

    return df


def analysis_communities(G: nx.MultiDiGraph) -> dict:
    print("\n" + "═"*60)
    print("  C. COMMUNITY DETECTION  (Louvain)")
    print("═"*60)

    if not HAS_LOUVAIN:
        print("  [skip] Install python-louvain to enable.")
        return {}

    UG = nx.Graph()
    for u, v, data in G.edges(data=True):
        w = data.get("weight", 1)
        if UG.has_edge(u, v):
            UG[u][v]["weight"] += w
        else:
            UG.add_edge(u, v, weight=w)
    for n, data in G.nodes(data=True):
        UG.add_node(n, **data)

    partition  = community_louvain.best_partition(UG, weight="weight", random_state=42)
    modularity = community_louvain.modularity(partition, UG, weight="weight")
    nx.set_node_attributes(G, partition, "community")

    comm_members: dict = defaultdict(list)
    for node, cid in partition.items():
        comm_members[cid].append(node)

    print(f"\n  Communities : {len(comm_members)}")
    print(f"  Modularity  : {modularity:.4f}  (>0.3 = meaningful structure)")

    sorted_comms = sorted(comm_members.items(), key=lambda x: len(x[1]), reverse=True)
    print("\n  Top-10 communities:")
    for rank, (cid, members) in enumerate(sorted_comms[:10], 1):
        persons  = [m for m in members if G.nodes[m].get("node_type") == "person"]
        entities = [m for m in members if G.nodes[m].get("node_type") != "person"]
        etypes   = Counter(G.nodes[e].get("node_type") for e in entities)
        top_p    = sorted(persons, key=lambda n: G.degree(n), reverse=True)[:4]
        names    = [G.nodes[p].get("label", p) for p in top_p]
        print(f"\n  #{rank} (id={cid})  size={len(members)}  "
              f"persons={len(persons)}  entities={len(entities)}")
        print(f"     types  : {dict(etypes)}")
        print(f"     top    : {', '.join(names)}")

    return partition


def analysis_paths(G: nx.MultiDiGraph, source_name: str, target_name: str):
    print("\n" + "═"*60)
    print("  D. PATH FINDING")
    print("═"*60)

    def find_node(name: str):
        if name in G: return name
        nl = name.lower()
        for n, d in G.nodes(data=True):
            if d.get("label", "").lower() == nl: return n
        for n, d in G.nodes(data=True):
            if nl in d.get("label", "").lower(): return n
        return None

    src = find_node(source_name)
    tgt = find_node(target_name)
    if not src:
        print(f"  [!] Not found: '{source_name}'"); return
    if not tgt:
        print(f"  [!] Not found: '{target_name}'"); return

    UG = G.to_undirected(as_view=False)
    try:
        path = nx.shortest_path(UG, source=src, target=tgt)
        print(f"\n  '{source_name}'  →  '{target_name}'   ({len(path)-1} hops)\n")
        for i, node in enumerate(path):
            nd    = G.nodes[node]
            label = nd.get("label", node)
            ntype = nd.get("node_type", "?")
            pad   = "    " * i
            if i < len(path) - 1:
                nxt  = path[i + 1]
                rels = set()
                for direction in [(node, nxt), (nxt, node)]:
                    if G.has_edge(*direction):
                        for k in G[direction[0]][direction[1]]:
                            rels.add(G[direction[0]][direction[1]][k].get("relation", ""))
                rel_str = " / ".join(filter(None, rels))
                print(f"  {pad}[{ntype}] {label}  ──({rel_str})──▶")
            else:
                print(f"  {pad}[{ntype}] {label}")
    except nx.NetworkXNoPath:
        print(f"  No path between '{source_name}' and '{target_name}'.")


# ──────────────────────────────────────────────────────────────
# 6. PERSON-ONLY PROJECTION
# ──────────────────────────────────────────────────────────────

def build_person_projection(G: nx.MultiDiGraph) -> nx.Graph:
    person_entities: dict = defaultdict(set)
    for u, v, _ in G.edges(data=True):
        if G.nodes[u].get("node_type") == "person":
            person_entities[u].add(v)

    persons = [n for n, d in G.nodes(data=True) if d.get("node_type") == "person"]
    P = nx.Graph()

    for p in persons:
        d = G.nodes[p]
        P.add_node(
            p,
            label              = d.get("label", p),
            node_type          = "person",
            net_worth          = d.get("net_worth", 0),
            country            = d.get("country", ""),
            citizenship        = d.get("citizenship", ""),
            industry           = d.get("industry", ""),
            sourcecompany      = d.get("sourcecompany", ""),
            self_made          = d.get("self_made", ""),
            philanthropy_score = d.get("philanthropy_score", ""),
            rank               = d.get("rank", ""),
            hub_score          = d.get("hub_score", 0),
            community          = d.get("community", -1),
            pagerank           = d.get("pagerank", 0.0),
            betweenness        = d.get("betweenness", 0.0),
            viz_size           = d.get("viz_size", 10.0),
            viz_color          = d.get("viz_color", NODE_COLORS_HEX["person"]),
        )

    person_list = list(person_entities.keys())
    for i in range(len(person_list)):
        for j in range(i + 1, len(person_list)):
            p1, p2 = person_list[i], person_list[j]
            shared = person_entities[p1] & person_entities[p2]
            if shared:
                shared_labels = [G.nodes[e].get("label", e) for e in shared]
                P.add_edge(
                    p1, p2,
                    weight          = float(len(shared)),
                    shared_count    = len(shared),
                    shared_entities = "; ".join(shared_labels[:10]),
                )

    print(f"[✓] Person projection  nodes={P.number_of_nodes()}  "
          f"edges={P.number_of_edges()}")
    return P


# ──────────────────────────────────────────────────────────────
# 7. GEPHI EXPORTS
# ──────────────────────────────────────────────────────────────

def _sanitise_for_graphml(H):
    def _prim(v):
        return v if isinstance(v, (str, int, float, bool)) else str(v)

    if isinstance(H, (nx.MultiDiGraph, nx.MultiGraph)):
        is_directed = isinstance(H, nx.MultiDiGraph)
        G2 = nx.DiGraph() if is_directed else nx.Graph()
        for n, data in H.nodes(data=True):
            G2.add_node(n, **{k: _prim(v) for k, v in data.items()})
        edge_id = 0
        merged: dict = {}
        for u, v, data in H.edges(data=True):
            key = (u, v)
            if key not in merged:
                merged[key] = {k: _prim(v2) for k, v2 in data.items()}
                merged[key]["edge_id"] = edge_id
                edge_id += 1
            else:
                existing_rel = merged[key].get("relation", "")
                new_rel      = _prim(data.get("relation", ""))
                if new_rel and new_rel not in existing_rel:
                    merged[key]["relation"] = (existing_rel + "|" + new_rel).strip("|")
                merged[key]["weight"] = max(
                    float(merged[key].get("weight", 1)),
                    float(_prim(data.get("weight", 1)))
                )
        for (u, v), attrs in merged.items():
            G2.add_edge(u, v, **attrs)
    else:
        G2 = H.__class__()
        for n, data in H.nodes(data=True):
            G2.add_node(n, **{k: _prim(v) for k, v in data.items()})
        for u, v, data in H.edges(data=True):
            G2.add_edge(u, v, **{k: _prim(v2) for k, v2 in data.items()})

    return G2


def export_full_graphml(G: nx.MultiDiGraph, out: Path):
    path = out / "kg_gephi.graphml"
    nx.write_graphml(_sanitise_for_graphml(G), path)
    print(f"  [✓] Full graph GraphML   → {path}")
    print(f"       nodes={G.number_of_nodes()}  edges={G.number_of_edges()}")


def export_projection_graphml(P: nx.Graph, out: Path):
    path = out / "kg_person_projection.graphml"
    nx.write_graphml(_sanitise_for_graphml(P), path)
    print(f"  [✓] Person projection    → {path}")
    print(f"       nodes={P.number_of_nodes()}  edges={P.number_of_edges()}")


def export_summary_csv(G: nx.MultiDiGraph, centrality_df: pd.DataFrame,
                       partition: dict, out: Path):
    centrality_df["community"]  = centrality_df["id"].map(partition).fillna(-1).astype(int)
    centrality_df["out_degree"] = centrality_df["id"].map(dict(G.out_degree()))
    centrality_df["in_degree"]  = centrality_df["id"].map(dict(G.in_degree()))
    path = out / "kg_summary.csv"
    centrality_df.head(50).to_csv(path, index=False)
    print(f"  [✓] Summary CSV          → {path}  (top-50 by PageRank)")


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",      default="data/")
    ap.add_argument("--output",    default=None)
    ap.add_argument("--path-from", default=None)
    ap.add_argument("--path-to",   default=None)
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir  = Path(args.output) if args.output else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/6] Loading data …")
    persons_df, entities_df, edges_df = load_data(data_dir)

    print("\n[2/6] Cleaning & reclassifying entities …")
    entities_df = clean_entities(entities_df)

    print("\n[3/6] Building MultiDiGraph …")
    G, hub_scores = build_graph(persons_df, entities_df, edges_df)

    print("\n[4/6] Running analysis …")
    analysis_basic(G, hub_scores)
    centrality_df = analysis_centrality(G)
    partition     = analysis_communities(G)

    if args.path_from and args.path_to:
        analysis_paths(G, args.path_from, args.path_to)
    else:
        persons_sorted = sorted(
            [(n, d) for n, d in G.nodes(data=True) if d.get("node_type") == "person"],
            key=lambda x: _safe_float(x[1].get("net_worth", "0")), reverse=True
        )
        if len(persons_sorted) >= 2:
            analysis_paths(G,
                           persons_sorted[0][1].get("label", persons_sorted[0][0]),
                           persons_sorted[1][1].get("label", persons_sorted[1][0]))

    print("\n[5/6] Building person-only projection …")
    P = build_person_projection(G)

    print("\n[6/6] Exporting …")
    export_full_graphml(G, out_dir)
    export_projection_graphml(P, out_dir)
    export_summary_csv(G, centrality_df, partition, out_dir)

    with open(out_dir / "kg.pkl", "wb") as f:
        pickle.dump({"G": G, "P": P, "partition": partition}, f)
    print(f"  [✓] kg.pkl saved")

    print("✅  Done.")


if __name__ == "__main__":
    main()