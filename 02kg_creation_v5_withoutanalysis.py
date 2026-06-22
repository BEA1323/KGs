import argparse
from pathlib import Path

import pandas as pd
import networkx as nx

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

NODE_COLORS_HEX = {
    "person": "#4E79A7",
    "company": "#F28E2B",
    "university": "#59A14F",
    "org": "#E15759",
    "nonprofit": "#B07AA1",
    "political_party": "#FF9DA7",
    "school": "#9C755F",
    "entity": "#BAB0AC",
}

ENTITY_RECLASSIFY = {
    "university": ["university", "college", "institute", "academia"],
    "school": ["school", "lycée", "gymnasium", "academy"],
    "company": ["company", "corp", "inc", "ltd", "llc", "bank", "capital"],
    "nonprofit": ["foundation", "charity", "non-profit", "trust"],
    "org": ["organization", "committee", "council", "institute"],
}

POSITION_KEYWORDS = [
    "chairperson", "ceo", "president", "director", "officer",
    "member of", "secretary", "minister", "dean", "professor",
]

RELATION_PRIORITY = {
    "founded": 10,
    "owner_of": 9,
    "board_chair_of": 8,
    "board_member_of": 7,
    "position_held": 6,
    "employer": 5,
    "invested_in": 5,
    "member_of_org": 3,
    "educated_at": 3,
}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def safe_float(v):
    try:
        return float(v)
    except:
        return 0.0


def is_position(label, desc):
    text = (label + " " + desc).lower()
    return any(k in text for k in POSITION_KEYWORDS)


def reclassify(node_type, label, desc):
    if node_type and node_type != "entity":
        return node_type
    text = (label + " " + desc).lower()
    for t, kws in ENTITY_RECLASSIFY.items():
        if any(k in text for k in kws):
            return t
    return "entity"


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

def load_data(data_dir):
    persons = pd.read_csv(Path(data_dir) / "nodes_persons.csv").fillna("")
    entities = pd.read_csv(Path(data_dir) / "nodes_entities.csv").fillna("")
    edges = pd.read_csv(Path(data_dir) / "edges.csv").fillna("")
    return persons, entities, edges


# ─────────────────────────────────────────────
# CLEAN ENTITIES
# ─────────────────────────────────────────────

def clean_entities(df):
    df = df[~df.apply(lambda r: is_position(r.get("label",""), r.get("description","")), axis=1)]
    df["node_type"] = df.apply(
        lambda r: reclassify(
            r.get("node_type","entity"),
            r.get("label",""),
            r.get("description","")
        ),
        axis=1
    )
    return df


# ─────────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────────

def build_graph(persons, entities, edges):
    G = nx.MultiDiGraph()

    # persons
    for _, r in persons.iterrows():
        nw = safe_float(r.get("net_worth_usd_m", 0))
        G.add_node(r["id"],
            node_type="person",
            label=r.get("label", r["id"]),
            net_worth=nw,
            country=r.get("country", ""),
            industry=r.get("industry", ""),
            viz_size=max(10, min(60, nw ** 0.35 if nw > 0 else 10)),
            viz_color=NODE_COLORS_HEX["person"],
        )

    # entities
    for _, r in entities.iterrows():
        qid = r["qid"]
        G.add_node(qid,
            node_type=r.get("node_type", "entity"),
            label=r.get("label", qid),
            description=r.get("description", ""),
            viz_color=NODE_COLORS_HEX.get(r.get("node_type","entity"), "#ccc"),
        )

    # edges
    skipped = 0
    for _, r in edges.iterrows():
        s, t = r["source"], r["target"]
        if s not in G or t not in G:
            skipped += 1
            continue
        G.add_edge(s, t,
            relation=r.get("relation", ""),
            relation_priority=RELATION_PRIORITY.get(r.get("relation",""), 1)
        )

    print(f"Graph: nodes={G.number_of_nodes()} edges={G.number_of_edges()} skipped={skipped}")
    return G


# ─────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────

def export_graph(G, out_dir):
    def prim(v):
        return v if isinstance(v, (str, int, float, bool)) else str(v)

    H = nx.DiGraph()
    for n, d in G.nodes(data=True):
        H.add_node(n, **{k: prim(v) for k, v in d.items()})
    for u, v, d in G.edges(data=True):
        H.add_edge(u, v, **{k: prim(val) for k, val in d.items()})

    path = Path(out_dir) / "kg_gephi.graphml"
    nx.write_graphml(H, path)
    print(f"Saved GraphML → {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/")
    ap.add_argument("--output", default="data/")
    args = ap.parse_args()

    persons, entities, edges = load_data(args.data)

    entities = clean_entities(entities)
    G = build_graph(persons, entities, edges)

    export_graph(G, args.output)


if __name__ == "__main__":
    main()