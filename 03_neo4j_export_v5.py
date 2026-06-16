"""
Billionaire Knowledge Graph — Neo4j Export v3
==============================================
Produces one CSV per node label and one CSV per relationship type,
ready for Neo4j Desktop's visual import tool OR neo4j-admin bulk import.

What's new in v3
----------------
  ★ v5 schema — all new person columns (sourcecompany, self_made,
    philanthropy_score, title, organization, rank, state, city)
    and entity columns (stock_exchange, parent_company, data_source)
  ★ Position-node filter — role/title nodes are dropped before export
  ★ Entity reclassifier — keyword-based re-typing of generic 'entity' nodes
  ★ neo4j-admin bulk import headers — optional --bulk flag produces
    headers in neo4j-admin format for large datasets (>1M nodes)
  ★ Cypher constraint script — auto-generated constraints.cypher

Output layout
-------------
    neo4j/
        nodes/
            node_Person.csv
            node_Company.csv
            node_University.csv
            node_School.csv
            node_Organization.csv
            node_Nonprofit.csv
            node_PoliticalParty.csv
            node_Entity.csv
        relationships/
            rel_FOUNDED.csv
            rel_EDUCATED_AT.csv
            … (one file per relation present in the data)
        constraints.cypher
        import_summary.txt

Usage
-----
    pip install pandas
    python 03_neo4j_export_v3.py --data data/ --output neo4j/
    python 03_neo4j_export_v3.py --data data/ --output neo4j/ --bulk
"""

import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd


# ──────────────────────────────────────────────────────────────
# SCHEMA
# ──────────────────────────────────────────────────────────────

TYPE_TO_LABEL = {
    "company":         "Company",
    "university":      "University",
    "school":          "School",
    "org":             "Organization",
    "nonprofit":       "Nonprofit",
    "political_party": "PoliticalParty",
    "person":          "Person",
    "entity":          "Entity",
}

LABEL_SCHEMA = {
    "Person": [
        "id", "name", "qid",
        "net_worth_usd_m", "country", "citizenship", "industry",
        "sourcecompany", "organization", "title",
        "birth_date", "gender", "age",
        "self_made", "philanthropy_score",
        "rank", "state", "city",
    ],
    "Company": [
        "id", "name", "qid", "description",
        "country", "industry",
        "founded_date", "founder", "headquarters", "employee_count",
        "stock_exchange", "parent_company", "data_source",
    ],
    "University": [
        "id", "name", "qid", "description",
        "country", "founded_date", "founder", "location", "data_source",
    ],
    "School": [
        "id", "name", "qid", "description",
        "country", "location", "data_source",
    ],
    "Organization": [
        "id", "name", "qid", "description",
        "country", "founded_date", "location", "data_source",
    ],
    "Nonprofit": [
        "id", "name", "qid", "description",
        "country", "founded_date", "location", "data_source",
    ],
    "PoliticalParty": [
        "id", "name", "qid", "description",
        "country", "founded_date", "location", "data_source",
    ],
    "Entity": [
        "id", "name", "qid", "description",
        "country", "data_source",
    ],
}

RELATION_TO_TYPE = {
    "founded":          "FOUNDED",
    "educated_at":      "EDUCATED_AT",
    "employer":         "EMPLOYER",
    "owner_of":         "OWNER_OF",
    "board_member_of":  "BOARD_MEMBER_OF",
    "board_chair_of":   "BOARD_CHAIR_OF",
    "position_held":    "POSITION_HELD",
    "member_of_org":    "MEMBER_OF_ORG",
    "invested_in":      "INVESTED_IN",
    "represents":       "REPRESENTS",
    "participated_in":  "PARTICIPATED_IN",
    "spouse":           "SPOUSE",
    "child":            "CHILD",
    "sibling":          "SIBLING",
    "father":           "FATHER",
    "mother":           "MOTHER",
}

REL_COLUMNS = ["source_id", "target_id", "weight", "data_source", "start_time", "end_time"]

# Keywords for entity reclassification (same logic as KG script)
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

POSITION_KEYWORDS = [
    "chairperson", "chief executive", "ceo", "president", "director",
    "officer", "member of", "secretary", "treasurer", "commissioner",
    "representative", "senator", "governor", "minister", "chancellor",
    "rector", "dean", "professor", "judge",
]


# ──────────────────────────────────────────────────────────────
# UTILS
# ──────────────────────────────────────────────────────────────

def _clean_numeric(val) -> str:
    if not val:
        return ""
    cleaned = "".join(c for c in str(val).strip() if c.isdigit() or c == ".")
    return cleaned if cleaned else ""


def _enforce_schema(df: pd.DataFrame, label: str) -> pd.DataFrame:
    schema = LABEL_SCHEMA[label]
    for col in schema:
        if col not in df.columns:
            df[col] = ""
    return df[schema].copy()


def _reclassify_entity(node_type: str, label: str, description: str, industry: str) -> str:
    if node_type and node_type != "entity":
        return node_type
    text = " ".join([label, description, industry]).lower()
    for new_type, keywords in ENTITY_RECLASSIFY.items():
        if any(kw in text for kw in keywords):
            return new_type
    return "entity"


def _is_position_node(label: str, description: str) -> bool:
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
# 2. CLEAN ENTITIES
# ──────────────────────────────────────────────────────────────

def clean_entities(entities_df: pd.DataFrame) -> pd.DataFrame:
    before = len(entities_df)
    mask_pos = entities_df.apply(
        lambda r: _is_position_node(r.get("label", ""), r.get("description", "")),
        axis=1
    )
    entities_df = entities_df[~mask_pos].copy()
    dropped = before - len(entities_df)

    entities_df["node_type"] = entities_df.apply(
        lambda r: _reclassify_entity(
            r.get("node_type", "entity"),
            r.get("label", ""),
            r.get("description", ""),
            r.get("industry", ""),
        ), axis=1
    )
    reclassified = (entities_df["node_type"] != "entity").sum()
    print(f"[✓] Entity cleanup: dropped {dropped} position nodes, "
          f"reclassified {reclassified} generic → typed")
    return entities_df


# ──────────────────────────────────────────────────────────────
# 3. BUILD NODE CSVs
# ──────────────────────────────────────────────────────────────

def build_node_csvs(persons_df: pd.DataFrame,
                    entities_df: pd.DataFrame,
                    nodes_dir: Path) -> dict:

    counts = {}
    valid_ids: set[str] = set()

    # ── Person nodes (seed billionaires from Forbes/Bloomberg) ─
    df = persons_df.copy()
    # normalise column names
    if "label" in df.columns and "name" not in df.columns:
        df = df.rename(columns={"label": "name"})
    elif "label" in df.columns:
        df["name"] = df["label"]
    df["id"] = df["name"]
    df["net_worth_usd_m"] = df.get("net_worth_usd_m", pd.Series(dtype=str)).apply(_clean_numeric)
    df["age"]             = df.get("age",             pd.Series(dtype=str)).apply(_clean_numeric)
    df["philanthropy_score"] = df.get("philanthropy_score", pd.Series(dtype=str)).apply(_clean_numeric)
    df["rank"]            = df.get("rank",            pd.Series(dtype=str)).apply(_clean_numeric)
    df = _enforce_schema(df, "Person")
    df = df[df["id"].str.strip() != ""].drop_duplicates(subset=["id"])
    df.to_csv(nodes_dir / "node_Person.csv", index=False)
    counts["Person"] = len(df)
    valid_ids.update(df["id"].tolist())
    print(f"  node_Person.csv          → {len(df):>5} rows")

    # ── Entity nodes split by Neo4j label ──────────────────────
    ent = entities_df.copy()
    if "label" in ent.columns and "name" not in ent.columns:
        ent = ent.rename(columns={"label": "name"})
    elif "label" in ent.columns:
        ent["name"] = ent["label"]
    ent["id"]          = ent["qid"]
    ent["neo4j_label"] = ent["node_type"].map(TYPE_TO_LABEL).fillna("Entity")

    # Entity-side persons (non-seed: spouses, children, etc.)
    entity_persons = ent[ent["neo4j_label"] == "Person"].copy()
    if len(entity_persons) > 0:
        ep = _enforce_schema(entity_persons, "Person")
        ep = ep[ep["id"].str.strip() != ""].drop_duplicates(subset=["id"])
        existing = pd.read_csv(nodes_dir / "node_Person.csv", dtype=str).fillna("")
        combined = pd.concat([existing, ep], ignore_index=True).drop_duplicates(subset=["id"])
        combined.to_csv(nodes_dir / "node_Person.csv", index=False)
        counts["Person"] = len(combined)
        valid_ids.update(ep["id"].tolist())
        print(f"  node_Person.csv (merged) → {len(combined):>5} rows  "
              f"(+{len(ep)} entity-side persons)")

    # All non-Person entity labels
    for label in sorted(LABEL_SCHEMA.keys()):
        if label == "Person":
            continue
        subset = ent[ent["neo4j_label"] == label].copy()
        if subset.empty:
            continue
        subset = _enforce_schema(subset, label)
        if "employee_count" in subset.columns:
            subset["employee_count"] = subset["employee_count"].apply(_clean_numeric)
        subset = subset[subset["id"].str.strip() != ""].drop_duplicates(subset=["id"])
        fname  = f"node_{label}.csv"
        subset.to_csv(nodes_dir / fname, index=False)
        counts[label] = len(subset)
        valid_ids.update(subset["id"].tolist())
        print(f"  {fname:<30} → {len(subset):>5} rows")

    return counts, valid_ids


# ──────────────────────────────────────────────────────────────
# 4. BUILD RELATIONSHIP CSVs
# ──────────────────────────────────────────────────────────────

def build_rel_csvs(edges_df: pd.DataFrame,
                   valid_ids: set,
                   rels_dir: Path) -> dict:

    df = edges_df.copy()

    for col in ["start_time", "end_time"]:
        if col not in df.columns:
            df[col] = ""
    if "weight" not in df.columns:
        df["weight"] = "1.0"
    else:
        df["weight"] = df["weight"].apply(lambda v: _clean_numeric(v) or "1.0")
    if "data_source" not in df.columns:
        df["data_source"] = "wikidata"

    # Drop edges whose endpoints were filtered out
    before = len(df)
    df = df[df["source"].isin(valid_ids) & df["target"].isin(valid_ids)]
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} edges with filtered/missing endpoints")

    df = df.rename(columns={"source": "source_id", "target": "target_id"})

    counts = {}
    for rel_str, rel_type in sorted(RELATION_TO_TYPE.items()):
        subset = df[df["relation"] == rel_str][REL_COLUMNS].copy()
        if subset.empty:
            continue
        subset = subset.drop_duplicates()
        fname  = f"rel_{rel_type}.csv"
        subset.to_csv(rels_dir / fname, index=False)
        counts[rel_type] = len(subset)
        print(f"  {fname:<35} → {len(subset):>5} rows")

    # Unknown relations (future-proof)
    known = set(RELATION_TO_TYPE.keys())
    unknown = df[~df["relation"].isin(known)]
    if not unknown.empty:
        for rel_str in unknown["relation"].unique():
            subset   = unknown[unknown["relation"] == rel_str][REL_COLUMNS].copy()
            rel_type = rel_str.upper().replace(" ", "_")
            fname    = f"rel_{rel_type}.csv"
            subset.to_csv(rels_dir / fname, index=False)
            counts[rel_type] = len(subset)
            print(f"  {fname:<35} → {len(subset):>5} rows  [unmapped]")

    return counts

'''
# ──────────────────────────────────────────────────────────────
# 5. CYPHER CONSTRAINTS FILE
# ──────────────────────────────────────────────────────────────

def write_constraints(node_counts: dict, out_dir: Path):
    lines = [
        "// Run these in Neo4j Browser BEFORE importing data",
        "// Creates uniqueness constraints used as node IDs during import",
        "",
    ]
    for label in sorted(node_counts.keys()):
        lines.append(
            f"CREATE CONSTRAINT constraint_{label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE;"
        )
    lines += [
        "",
        "// Optional: indexes for common query patterns",
        "CREATE INDEX idx_person_country    IF NOT EXISTS FOR (n:Person)  ON (n.country);",
        "CREATE INDEX idx_person_industry   IF NOT EXISTS FOR (n:Person)  ON (n.industry);",
        "CREATE INDEX idx_person_self_made  IF NOT EXISTS FOR (n:Person)  ON (n.self_made);",
        "CREATE INDEX idx_company_country   IF NOT EXISTS FOR (n:Company) ON (n.country);",
        "CREATE INDEX idx_entity_data_src   IF NOT EXISTS FOR (n:Entity)  ON (n.data_source);",
    ]
    path = out_dir / "constraints.cypher"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  constraints.cypher       → {path}")
'''


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",   default="data/",  help="Folder containing source CSVs")
    ap.add_argument("--output", default="neo4j/", help="Root output folder")
    ap.add_argument("--bulk",   action="store_true",
                    help="Include neo4j-admin bulk import instructions")
    args = ap.parse_args()

    data_dir  = Path(args.data)
    out_dir   = Path(args.output)
    nodes_dir = out_dir / "nodes"
    rels_dir  = out_dir / "relationships"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    rels_dir.mkdir(parents=True, exist_ok=True)

    print("\n Loading source CSVs …")
    persons_df, entities_df, edges_df = load_data(data_dir)

    print("\n Cleaning & reclassifying entities …")
    entities_df = clean_entities(entities_df)

    print("\n Writing node CSVs …")
    node_counts, valid_ids = build_node_csvs(persons_df, entities_df, nodes_dir)

    print("\n Writing relationship CSVs …")
    rel_counts = build_rel_csvs(edges_df, valid_ids, rels_dir)


    node_tree = "\n  │   ".join(f"├── node_{l}.csv  ({c} rows)"
                                 for l, c in sorted(node_counts.items()))
    rel_tree  = "\n      ".join(f"├── rel_{r}.csv  ({c} rows)"
                                 for r, c in sorted(rel_counts.items()))

if __name__ == "__main__":
    main()