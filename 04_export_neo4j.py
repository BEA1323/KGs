"""

────────────────────────────────────────────────────────────────────────────────
Step 1 

Node types: Person · Company · Organization · University · Entity
Edge types: see EDGE_TYPES below

Output
  graph.pt        — HeteroData object (torch_geometric)
  node_index.pkl  — dict { node_type -> [(internal_idx, qid, name), ...] }
  encoders.pkl    — fitted LabelEncoders + StandardScalers
"""

import pickle, warnings
from collections import defaultdict

import numpy as np
import torch
from neo4j import GraphDatabase
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import HeteroData

warnings.filterwarnings("ignore")

# ── Neo4j connection ──────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "135B246a"

OUT_GRAPH    = "graph.pt"
OUT_INDEX    = "node_index.pkl"
OUT_ENCODERS = "encoders.pkl"

EDGE_TYPES = [
    ("Founded",         "Person",  "Company"),
    ("Educated_At",     "Person",  "University"),
    ("Employer",        "Person",  "Company"),
    ("Owner_Of",        "Person",  "Company"),
    ("Own",             "Company", "Company"),
    ("Owns",            "Person",  "Company"),
    ("Board_Member_Of", "Person",  "Company"),
    ("Board_Member_Of", "Person",  "Organization"),
    ("Board_Chair_Of",  "Person",  "Company"),
    ("Board_Chair_Of",  "Person",  "Organization"),
    ("Position_Held",   "Person",  "Company"),
    ("Position_Held",   "Person",  "Organization"),
    ("Position_Held",   "Person",  "Entity"),
    ("Member_Of",       "Person",  "Organization"),
    ("Participated_In", "Person",  "Entity"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Neo4j helpers
# ─────────────────────────────────────────────────────────────────────────────

def run(driver, cypher, **params):
    with driver.session() as s:
        return [r.data() for r in s.run(cypher, **params)]

def fetch_persons(driver):
    return run(driver, """
        MATCH (p:Person)
        RETURN p.qid AS qid, p.name AS name,
               p.net_worth_usd_m AS net_worth, p.age AS age,
               p.gender AS gender, p.self_made AS self_made,
               p.rank AS rank, p.country AS country, p.industry AS industry
    """)

def fetch_companies(driver):
    return run(driver, """
        MATCH (c:Company)
        RETURN c.qid AS qid, c.name AS name,
               c.employee_count AS employee_count,
               c.founded_date AS founded_date,
               c.country AS country, c.industry AS industry,
               c.stock_exchange AS stock_exchange
    """)

def fetch_organizations(driver):
    return run(driver, """
        MATCH (o:Organization) WHERE NOT o:Company
        RETURN o.qid AS qid, o.name AS name, o.country AS country
    """)

def fetch_universities(driver):
    return run(driver, """
        MATCH (u:University)
        RETURN u.qid AS qid, u.name AS name, u.country AS country
    """)

def fetch_entities(driver):
    return run(driver, """
        MATCH (e:Entity)
        RETURN e.qid AS qid, e.name AS name, e.country AS country
    """)

def fetch_edges(driver, rel_type, src_label, dst_label):
    return run(driver, f"""
        MATCH (a:{src_label})-[r:{rel_type}]->(b:{dst_label})
        RETURN a.qid AS src_qid, b.qid AS dst_qid, r.percentage AS percentage
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Feature builders
# ─────────────────────────────────────────────────────────────────────────────

class CatEncoder:
    """LabelEncoder that handles unseen/None values gracefully."""
    def __init__(self):
        self.le = LabelEncoder()

    def fit(self, values):
        self.le.fit([str(v) if v else "__MISSING__" for v in values])
        return self

    def transform(self, values):
        clean = [str(v) if v else "__MISSING__" for v in values]
        known = set(self.le.classes_)
        clean = [v if v in known else "__MISSING__" for v in clean]
        if "__MISSING__" not in known:
            self.le.classes_ = np.append(self.le.classes_, "__MISSING__")
        return self.le.transform(clean)


def log1p_or_nan(v):
    try:
        f = float(v); return np.log1p(f) if f >= 0 else np.nan
    except (TypeError, ValueError): return np.nan

def year_or_nan(v):
    if not v: return np.nan
    try: return float(str(v)[:4])
    except ValueError: return np.nan

def bool_or_nan(v):
    if v is None: return np.nan
    if isinstance(v, bool): return float(v)
    if str(v).lower() in ("true","1","yes"): return 1.0
    if str(v).lower() in ("false","0","no"): return 0.0
    return np.nan

def float_or_nan(v):
    try: return float(v)
    except (TypeError, ValueError): return np.nan


def impute_and_scale(mat, scaler=None):
    mat = np.array(mat, dtype=np.float32)
    col_means = np.nanmean(mat, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nans = np.where(np.isnan(mat))
    mat[nans] = np.take(col_means, nans[1])
    if scaler is None:
        scaler = StandardScaler()
        mat = scaler.fit_transform(mat)
    else:
        mat = scaler.transform(mat)
    return mat.astype(np.float32), scaler


def build_person_features(rows, encoders=None):
    fit = encoders is None
    enc_country  = CatEncoder() if fit else encoders["person_country"]
    enc_industry = CatEncoder() if fit else encoders["person_industry"]
    if fit:
        enc_country.fit([r["country"]  for r in rows])
        enc_industry.fit([r["industry"] for r in rows])
    mat = []
    for r in rows:
        nw       = log1p_or_nan(r["net_worth"])
        mat.append([
            nw,
            0.0 if np.isnan(nw) else 1.0,       # is_net_worth_known
            float_or_nan(r["age"]),
            1.0 if str(r.get("gender","")).upper()=="M" else
            (0.0 if str(r.get("gender","")).upper()=="F" else np.nan),
            bool_or_nan(r["self_made"]),
            float_or_nan(r["rank"]),
            float(enc_country.transform([r["country"]])[0]),
            float(enc_industry.transform([r["industry"]])[0]),
        ])
    mat_s, scaler = impute_and_scale(mat, None if fit else encoders["person_scaler"])
    new_enc = {"person_country": enc_country, "person_industry": enc_industry,
               "person_scaler": scaler} if fit else {}
    return mat_s, new_enc


def build_company_features(rows, encoders=None):
    fit = encoders is None
    enc_country  = CatEncoder() if fit else encoders["company_country"]
    enc_industry = CatEncoder() if fit else encoders["company_industry"]
    if fit:
        enc_country.fit([r["country"]  for r in rows])
        enc_industry.fit([r["industry"] for r in rows])
    mat = []
    for r in rows:
        mat.append([
            log1p_or_nan(r["employee_count"]),
            year_or_nan(r["founded_date"]),
            1.0 if r.get("stock_exchange") else 0.0,
            float(enc_country.transform([r["country"]])[0]),
            float(enc_industry.transform([r["industry"]])[0]),
        ])
    mat_s, scaler = impute_and_scale(mat, None if fit else encoders["company_scaler"])
    new_enc = {"company_country": enc_country, "company_industry": enc_industry,
               "company_scaler": scaler} if fit else {}
    return mat_s, new_enc


def build_generic_features(rows, prefix, encoders=None):
    """For Organization, University, Entity — country + bias term."""
    fit = encoders is None
    ckey = f"{prefix}_country"
    enc_country = CatEncoder() if fit else encoders[ckey]
    if fit:
        enc_country.fit([r["country"] for r in rows])
    mat = [[float(enc_country.transform([r["country"]])[0]), 1.0] for r in rows]
    mat_s, scaler = impute_and_scale(mat, None if fit else encoders[f"{prefix}_scaler"])
    new_enc = {ckey: enc_country, f"{prefix}_scaler": scaler} if fit else {}
    return mat_s, new_enc


def pad(mat, width):
    if mat.shape[1] >= width:
        return mat
    return np.hstack([mat, np.zeros((mat.shape[0], width - mat.shape[1]),
                                     dtype=np.float32)])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # ── 1. Fetch all nodes ───────────────────────────────────────────────────
    
    persons   = fetch_persons(driver)
    companies = fetch_companies(driver)
    orgs      = fetch_organizations(driver)
    unis      = fetch_universities(driver)
    entities  = fetch_entities(driver)

    print(f"  Persons      : {len(persons):,}")
    print(f"  Companies    : {len(companies):,}")
    print(f"  Organizations: {len(orgs):,}")
    print(f"  Universities : {len(unis):,}")
    print(f"  Entities     : {len(entities):,}")

    # ── 2. QID -> internal index maps ───────────────────────────────────────
    def build_index(rows):
        return {r["qid"]: i for i, r in enumerate(rows) if r.get("qid")}

    p_idx = build_index(persons)
    c_idx = build_index(companies)
    o_idx = build_index(orgs)
    u_idx = build_index(unis)
    e_idx = build_index(entities)

    # KEY: all keys use singular lowercase to match pyg_type below
    node_index = {
        "person":       [(i, r["qid"], r.get("name","")) for i, r in enumerate(persons)],
        "company":      [(i, r["qid"], r.get("name","")) for i, r in enumerate(companies)],
        "organization": [(i, r["qid"], r.get("name","")) for i, r in enumerate(orgs)],
        "university":   [(i, r["qid"], r.get("name","")) for i, r in enumerate(unis)],
        "entity":       [(i, r["qid"], r.get("name","")) for i, r in enumerate(entities)],
    }

    # ── 3. Build features ────────────────────────────────────────────────────
    
    encoders = {}

    p_feat, enc_p = build_person_features(persons)
    c_feat, enc_c = build_company_features(companies)
    o_feat, enc_o = build_generic_features(orgs,      "org")
    u_feat, enc_u = build_generic_features(unis,      "uni")
    e_feat, enc_e = build_generic_features(entities,  "entity")   # FIX 3: was "ents"

    # FIX 3: save ALL encoders including entity
    encoders.update(enc_p); encoders.update(enc_c)
    encoders.update(enc_o); encoders.update(enc_u)
    encoders.update(enc_e)

    # FIX 4: include e_feat in max_dim calculation
    max_dim = max(
        p_feat.shape[1],
        c_feat.shape[1],
        o_feat.shape[1] if len(o_feat) else 0,
        u_feat.shape[1] if len(u_feat) else 0,
        e_feat.shape[1] if len(e_feat) else 0,   # ← was missing
    )
    

    # FIX 5: pad ALL matrices including e_feat
    p_feat = pad(p_feat, max_dim)
    c_feat = pad(c_feat, max_dim)
    if len(o_feat): o_feat = pad(o_feat, max_dim)
    if len(u_feat): u_feat = pad(u_feat, max_dim)
    if len(e_feat): e_feat = pad(e_feat, max_dim)   # ← was missing

    # ── 4. Build HeteroData ──────────────────────────────────────────────────
    
    data = HeteroData()

    data["person"].x        = torch.from_numpy(p_feat)
    data["person"].num_nodes = len(persons)

    data["company"].x       = torch.from_numpy(c_feat)
    data["company"].num_nodes = len(companies)

    if len(orgs):
        data["organization"].x        = torch.from_numpy(o_feat)
        data["organization"].num_nodes = len(orgs)

    if len(unis):
        data["university"].x        = torch.from_numpy(u_feat)
        data["university"].num_nodes = len(unis)

    # FIX 2: entity features now actually added to the graph
    if len(entities):
        data["entity"].x        = torch.from_numpy(e_feat)
        data["entity"].num_nodes = len(entities)

    # ── 5. Build edges ───────────────────────────────────────────────────────
    # FIX 1: pyg_type "Entity" -> "entity" (matches node_index key above)
    type_to_idx = {
        "Person": p_idx, "Company": c_idx,
        "Organization": o_idx, "University": u_idx,
        "Entity": e_idx,
    }
    pyg_type = {
        "Person": "person", "Company": "company",
        "Organization": "organization", "University": "university",
        "Entity": "entity",
    }

    edge_counts   = defaultdict(int)
    seen_triples  = defaultdict(lambda: ([], []))

    for rel, src_label, dst_label in EDGE_TYPES:
        rows    = fetch_edges(driver, rel, src_label, dst_label)
        src_map = type_to_idx[src_label]
        dst_map = type_to_idx[dst_label]

        srcs, dsts = [], []
        for r in rows:
            s = src_map.get(r["src_qid"])
            d = dst_map.get(r["dst_qid"])
            if s is not None and d is not None:
                srcs.append(s); dsts.append(d)

        if not srcs:
            continue

        key  = (pyg_type[src_label], rel, pyg_type[dst_label])
        rkey = (pyg_type[dst_label], f"rev_{rel}", pyg_type[src_label])

        seen_triples[key][0].extend(srcs);  seen_triples[key][1].extend(dsts)
        seen_triples[rkey][0].extend(dsts); seen_triples[rkey][1].extend(srcs)
        edge_counts[f"{src_label}-{rel}->{dst_label}"] += len(srcs)

    for (src_t, rel, dst_t), (srcs, dsts) in seen_triples.items():
        ei = torch.tensor([srcs, dsts], dtype=torch.long)
        data[src_t, rel, dst_t].edge_index = torch.unique(ei, dim=1)

    driver.close()

    # ── 6. Summary ───────────────────────────────────────────────────────────
    
    for k, v in sorted(edge_counts.items()):
        print(f"  {k:<50} {v:>6,}")

    total_nodes = sum(data[t].num_nodes for t in data.node_types)
    total_edges = sum(data[t].edge_index.shape[1] for t in data.edge_types) // 2
    print(f"\n  Node types  : {data.node_types}")
    print(f"  Total nodes : {total_nodes:,}")
    print(f"  Total edges : {total_edges:,} (+ {total_edges:,} reverse)")

    # ── 7. Save ──────────────────────────────────────────────────────────────
    torch.save(data, OUT_GRAPH)
    with open(OUT_INDEX, "wb") as f: pickle.dump(node_index, f)
    with open(OUT_ENCODERS, "wb") as f: pickle.dump(encoders, f)

    print(f"\nSaved: {OUT_GRAPH}  |  {OUT_INDEX}  |  {OUT_ENCODERS}")


if __name__ == "__main__":
    main()