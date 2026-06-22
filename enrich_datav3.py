"""
fetch_ownership_relations.py

Enriches your billionaires KG with ownership edges + percentages from Wikidata.

Properties queried:
  - P1830  "owner of"           (owner -> company, optional P1107 %)
  - P127   "owned by"           (company -> owner, optional P1107 %)
  - P3342  "significant person" (company -> person with role + P1107 %)
            ↑ this is where Wikidata stores major shareholder % stakes

Classification of new entities:
  - P31/P279* chain to Q5 (human)  -> new_persons.csv  (same schema as person.csv)
  - everything else                 -> new_companies.csv (same schema as company.csv)

Key fix vs previous version:
  - Pre-classification of ALL unknown QIDs in edges BEFORE routing them into
    person_owns_company / company_owns_company buckets.
  - Previously, new companies appearing as edge endpoints were typed "Unknown"
    at routing time and silently dropped, producing far too few C->C edges.

Outputs:
  - person_owns_company.csv     Person  -> OWNS -> Company edges
  - company_owns_company.csv    Company -> OWNS -> Company edges
  - new_persons.csv             newly discovered humans
  - new_companies.csv           newly discovered orgs
  - import_nodes.cypher         MERGE new Person/Company nodes
  - import_edges.cypher         MERGE new OWNS edges
  - update_owner_of.cypher      SET percentage on existing OWNER_OF edges

Neo4j import order:
  1. import_nodes.cypher        — create new nodes
  2. import_edges.cypher        — create new OWNS edges
  3. update_owner_of.cypher     — patch % onto existing OWNER_OF edges

Usage:
    pip install requests
    python fetch_ownership_relations.py
"""

import csv
import time
import requests

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
USER_AGENT          = "BillionairesKG-research/1.0 (contact: you@example.com)"
HEADERS             = {"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"}

PERSON_CSV   = "neo4j/nodes/node_Person.csv"
COMPANY_CSV  = "neo4j/nodes/node_Company.csv"
OWNER_OF_CSV = "neo4j/relationships/rel_OWNER_OF.csv"  # source_id=person name, target_id=company QID

PERSON_OWNS_COMPANY_OUT  = "person_owns_companyv5.csv"
COMPANY_OWNS_COMPANY_OUT = "company_owns_companyv5.csv"
NEW_PERSONS_OUT          = "new_personsv5.csv"
NEW_COMPANIES_OUT        = "new_companiesv5.csv"
'''
NODES_CYPHER_OUT         = "import_nodesv5.cypher"
EDGES_CYPHER_OUT         = "import_edgesv5.cypher"
UPDATE_CYPHER_OUT        = "update_owner_ofv5.cypher"
'''
BATCH_SIZE    = 40
SLEEP_SECONDS = 2.0

EDGE_FIELDNAMES = [
    "owner_qid", "owner_label", "owner_type",
    "owned_qid", "owned_label", "owned_type",
    "percentage", "percentage_raw", "wikidata_source",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_qids(path):
    return [r["qid"].strip() for r in load_csv(path)
            if r.get("qid", "").strip().startswith("Q")]


def load_name_to_qid(path):
    """Returns {person_name: qid} from person.csv."""
    result = {}
    for r in load_csv(path):
        name = (r.get("name") or r.get("id") or "").strip()
        qid  = r.get("qid", "").strip()
        if name and qid.startswith("Q"):
            result[name] = qid
    return result


def load_owner_of_pairs(path, name_to_qid):
    """
    Reads owner_of.csv (source_id=person name, target_id=company QID).
    Returns list of (person_name, person_qid, company_qid) tuples.
    Skips rows where the person name isn't in name_to_qid.
    """
    pairs   = []
    missing = []
    for r in load_csv(path):
        name      = (r.get("source_id") or "").strip()
        company_q = (r.get("target_id") or "").strip()
        person_q  = name_to_qid.get(name, "")
        if not person_q:
            missing.append(name)
            continue
        if company_q.startswith("Q"):
            pairs.append((name, person_q, company_q))

    if missing:
        unique_missing = sorted(set(missing))
        print(f"  ⚠  {len(unique_missing)} names in owner_of.csv not found in person.csv "
              f"(will be skipped in update Cypher):")
        for m in unique_missing[:10]:
            print(f"       {m}")
        if len(unique_missing) > 10:
            print(f"       ... and {len(unique_missing) - 10} more")
    return pairs


def chunked(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def run_query(query):
    resp = requests.get(
        WIKIDATA_SPARQL_URL,
        params={"query": query, "format": "json"},
        headers=HEADERS,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["results"]["bindings"]


def qid_from_uri(uri):
    return uri.rsplit("/", 1)[-1]


def normalize_pct(raw):
    """Decimal fraction (0–1) → percentage (0–100). Returns '' if missing."""
    if not raw:
        return ""
    try:
        v = float(raw)
    except ValueError:
        return ""
    return round(v * 100, 4) if v <= 1 else round(v, 4)


def _cypher_str(v):
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_csv(rows, path, fieldnames=None):
    if not rows:
        print(f"  (nothing to write for {path})")
        return
    fn = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  {len(rows):,} rows  ->  {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Ownership queries  (three complementary angles)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_owner_of(qids):
    """P1830: ?owner directly states what it owns, + optional P1107 %."""
    edges = []
    for batch in chunked(qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT ?owner (SAMPLE(?ol) AS ?ownerLabel)
               ?owned  (SAMPLE(?cl) AS ?ownedLabel)
               (SAMPLE(?prop) AS ?proportion) WHERE {{
          VALUES ?owner {{ {vals} }}
          ?owner p:P1830 ?stmt .
          ?stmt  ps:P1830 ?owned .
          OPTIONAL {{ ?stmt pq:P1107 ?prop . }}
          OPTIONAL {{ ?owner rdfs:label ?ol . FILTER(LANG(?ol)="en") }}
          OPTIONAL {{ ?owned rdfs:label ?cl . FILTER(LANG(?cl)="en") }}
        }} GROUP BY ?owner ?owned
        """
        for b in run_query(q):
            edges.append((
                qid_from_uri(b["owner"]["value"]),
                b.get("ownerLabel", {}).get("value", ""),
                qid_from_uri(b["owned"]["value"]),
                b.get("ownedLabel", {}).get("value", ""),
                b.get("proportion", {}).get("value", ""),
                "P1830",
            ))
        time.sleep(SLEEP_SECONDS)
    return edges


def fetch_owned_by(qids):
    """P127: company states its owners, + optional P1107 %."""
    edges = []
    for batch in chunked(qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT ?owned  (SAMPLE(?cl) AS ?ownedLabel)
               ?owner  (SAMPLE(?ol) AS ?ownerLabel)
               (SAMPLE(?prop) AS ?proportion) WHERE {{
          VALUES ?owned {{ {vals} }}
          ?owned p:P127 ?stmt .
          ?stmt  ps:P127 ?owner .
          OPTIONAL {{ ?stmt pq:P1107 ?prop . }}
          OPTIONAL {{ ?owner rdfs:label ?ol . FILTER(LANG(?ol)="en") }}
          OPTIONAL {{ ?owned rdfs:label ?cl . FILTER(LANG(?cl)="en") }}
        }} GROUP BY ?owned ?owner
        """
        for b in run_query(q):
            edges.append((
                qid_from_uri(b["owner"]["value"]),
                b.get("ownerLabel", {}).get("value", ""),
                qid_from_uri(b["owned"]["value"]),
                b.get("ownedLabel", {}).get("value", ""),
                b.get("proportion", {}).get("value", ""),
                "P127",
            ))
        time.sleep(SLEEP_SECONDS)
    return edges


def fetch_significant_person_stakes(company_qids):
    """
    P3342 (significant person) is how Wikidata most commonly records
    named-shareholder % stakes, e.g. 'Warren Buffett holds 9% of Berkshire'.
    The company item carries:
        P3342  -> person
        P3342 qualifier P1107 -> proportion
        P3342 qualifier P2868 -> role (shareholder, board member, etc.)
    """
    edges = []
    for batch in chunked(company_qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT ?company (SAMPLE(?cl) AS ?companyLabel)
               ?person  (SAMPLE(?pl) AS ?personLabel)
               (SAMPLE(?prop) AS ?proportion)
               (SAMPLE(?roleLabel) AS ?role) WHERE {{
          VALUES ?company {{ {vals} }}
          ?company p:P3342 ?stmt .
          ?stmt    ps:P3342 ?person .
          OPTIONAL {{ ?stmt pq:P1107 ?prop . }}
          OPTIONAL {{ ?stmt pq:P2868 ?role . ?role rdfs:label ?roleLabel . FILTER(LANG(?roleLabel)="en") }}
          OPTIONAL {{ ?company rdfs:label ?cl . FILTER(LANG(?cl)="en") }}
          OPTIONAL {{ ?person  rdfs:label ?pl . FILTER(LANG(?pl)="en") }}
        }} GROUP BY ?company ?person
        """
        for b in run_query(q):
            edges.append((
                qid_from_uri(b["person"]["value"]),
                b.get("personLabel", {}).get("value", ""),
                qid_from_uri(b["company"]["value"]),
                b.get("companyLabel", {}).get("value", ""),
                b.get("proportion", {}).get("value", ""),
                "P3342",
            ))
        time.sleep(SLEEP_SECONDS)
    return edges


# ─────────────────────────────────────────────────────────────────────────────
# Classification
# ─────────────────────────────────────────────────────────────────────────────

def classify_entities(qids):
    """
    Returns (human_qids_set, org_qids_set) via P31/P279* -> Q5.
    Humans are anything that chains to Q5 (human); everything else is an org.
    """
    human_qids = set()
    for batch in chunked(qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT DISTINCT ?item WHERE {{
          VALUES ?item {{ {vals} }}
          ?item wdt:P31/wdt:P279* wd:Q5 .
        }}
        """
        for b in run_query(q):
            human_qids.add(qid_from_uri(b["item"]["value"]))
        time.sleep(SLEEP_SECONDS)
    return human_qids, set(qids) - human_qids


# ─────────────────────────────────────────────────────────────────────────────
# Detail fetchers
# ─────────────────────────────────────────────────────────────────────────────

def fetch_person_details(qids):
    rows = []
    for batch in chunked(qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT ?item
               (SAMPLE(?il)  AS ?name)
               (SAMPLE(?cil) AS ?citizenship)
               (SAMPLE(?col) AS ?country)
               (SAMPLE(?bd)  AS ?birth_date)
               (SAMPLE(?gr)  AS ?gender_raw)
               (SAMPLE(?el)  AS ?sourcecompany)
               (SAMPLE(?orl) AS ?organization)
               (SAMPLE(?pol) AS ?title)
        WHERE {{
          VALUES ?item {{ {vals} }}
          OPTIONAL {{ ?item rdfs:label ?il   . FILTER(LANG(?il)="en")  }}
          OPTIONAL {{ ?item wdt:P27  ?ci . ?ci  rdfs:label ?cil . FILTER(LANG(?cil)="en") }}
          OPTIONAL {{ ?item wdt:P17  ?co . ?co  rdfs:label ?col . FILTER(LANG(?col)="en") }}
          OPTIONAL {{ ?item wdt:P569 ?bd . }}
          OPTIONAL {{ ?item wdt:P21  ?g  .
            BIND(IF(?g=wd:Q6581097,"M",IF(?g=wd:Q6581072,"F","")) AS ?gr) }}
          OPTIONAL {{ ?item wdt:P108  ?em . ?em  rdfs:label ?el  . FILTER(LANG(?el)="en")  }}
          OPTIONAL {{ ?item wdt:P1416 ?or . ?or  rdfs:label ?orl . FILTER(LANG(?orl)="en") }}
          OPTIONAL {{ ?item wdt:P39   ?po . ?po  rdfs:label ?pol . FILTER(LANG(?pol)="en") }}
        }} GROUP BY ?item
        """
        for b in run_query(q):
            qid  = qid_from_uri(b["item"]["value"])
            name = b.get("name", {}).get("value", qid)
            rows.append({
                "id":                 name,
                "name":               name,
                "qid":                qid,
                "net_worth_usd_m":    "",
                "country":            b.get("country",      {}).get("value", ""),
                "citizenship":        b.get("citizenship",  {}).get("value", ""),
                "industry":           "",
                "sourcecompany":      b.get("sourcecompany",{}).get("value", ""),
                "organization":       b.get("organization", {}).get("value", ""),
                "title":              b.get("title",        {}).get("value", ""),
                "birth_date":         b.get("birth_date",   {}).get("value", "")[:10],
                "gender":             b.get("gender_raw",   {}).get("value", ""),
                "age":                "",
                "self_made":          "",
                "philanthropy_score": "",
                "rank":               "",
                "state":              "",
                "city":               "",
                "data_source":        "wikidata_ownership_discovery",
            })
        time.sleep(SLEEP_SECONDS)
    return rows


def fetch_company_details(qids):
    rows = []
    for batch in chunked(qids, BATCH_SIZE):
        vals = " ".join(f"wd:{q}" for q in batch)
        q = f"""
        SELECT ?item
               (SAMPLE(?il)   AS ?name)
               (SAMPLE(?desc) AS ?description)
               (SAMPLE(?col)  AS ?country)
               (SAMPLE(?indl) AS ?industry)
               (SAMPLE(?inc)  AS ?founded_date)
               (SAMPLE(?fol)  AS ?founder)
               (SAMPLE(?hql)  AS ?headquarters)
               (SAMPLE(?emp)  AS ?employee_count)
               (SAMPLE(?exl)  AS ?stock_exchange)
               (SAMPLE(?parl) AS ?parent_company)
        WHERE {{
          VALUES ?item {{ {vals} }}
          OPTIONAL {{ ?item rdfs:label ?il          . FILTER(LANG(?il)="en")   }}
          OPTIONAL {{ ?item schema:description ?desc . FILTER(LANG(?desc)="en") }}
          OPTIONAL {{ ?item wdt:P17   ?co  . ?co  rdfs:label ?col  . FILTER(LANG(?col)="en")  }}
          OPTIONAL {{ ?item wdt:P452  ?ind . ?ind rdfs:label ?indl . FILTER(LANG(?indl)="en") }}
          OPTIONAL {{ ?item wdt:P571  ?inc . }}
          OPTIONAL {{ ?item wdt:P112  ?fo  . ?fo  rdfs:label ?fol  . FILTER(LANG(?fol)="en")  }}
          OPTIONAL {{ ?item wdt:P159  ?hq  . ?hq  rdfs:label ?hql  . FILTER(LANG(?hql)="en")  }}
          OPTIONAL {{ ?item wdt:P1128 ?emp . }}
          OPTIONAL {{ ?item wdt:P414  ?ex  . ?ex  rdfs:label ?exl  . FILTER(LANG(?exl)="en")  }}
          OPTIONAL {{ ?item wdt:P749  ?par . ?par rdfs:label ?parl . FILTER(LANG(?parl)="en") }}
        }} GROUP BY ?item
        """
        for b in run_query(q):
            qid  = qid_from_uri(b["item"]["value"])
            name = b.get("name", {}).get("value", qid)
            rows.append({
                "id":             qid,
                "name":           name,
                "qid":            qid,
                "description":    b.get("description",   {}).get("value", ""),
                "country":        b.get("country",        {}).get("value", ""),
                "industry":       b.get("industry",       {}).get("value", ""),
                "founded_date":   b.get("founded_date",   {}).get("value", "")[:10],
                "founder":        b.get("founder",        {}).get("value", ""),
                "headquarters":   b.get("headquarters",   {}).get("value", ""),
                "employee_count": b.get("employee_count", {}).get("value", ""),
                "stock_exchange": b.get("stock_exchange", {}).get("value", ""),
                "parent_company": b.get("parent_company", {}).get("value", ""),
                "data_source":    "wikidata_ownership_discovery",
            })
        time.sleep(SLEEP_SECONDS)
    return rows

'''
# ─────────────────────────────────────────────────────────────────────────────
# Cypher writers
# ─────────────────────────────────────────────────────────────────────────────

def write_nodes_cypher(person_rows, company_rows, path):
    lines = [
        "// NEW PERSON + COMPANY NODES — generated by fetch_ownership_relations.py",
        "// MERGE on qid is idempotent (safe to re-run).",
        "",
        "// ── PERSONS ──────────────────────────────────────────────────────",
        "",
    ]
    for p in person_rows:
        props = {k: v for k, v in p.items() if v not in ("", None) and k != "id"}
        sets  = ", ".join(f"n.{k} = {_cypher_str(v)}" for k, v in props.items())
        lines.append(f'MERGE (n:Person {{qid: "{p["qid"]}"}}) SET {sets};')

    lines += ["", "// ── COMPANIES ────────────────────────────────────────────────────", ""]
    for c in company_rows:
        props = {k: v for k, v in c.items() if v not in ("", None) and k != "id"}
        sets  = ", ".join(f"n.{k} = {_cypher_str(v)}" for k, v in props.items())
        lines.append(f'MERGE (n:Company {{qid: "{c["qid"]}"}}) SET {sets};')

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_edges_cypher(edges_data, qid_to_type, path):
    """MERGE new OWNS edges — run AFTER import_nodes.cypher."""
    lines = [
        "// NEW OWNS EDGES — generated by fetch_ownership_relations.py",
        "// Run AFTER import_nodes.cypher.",
        "// Matches nodes by qid across Person and Company labels.",
        "",
    ]
    for owner_q, owned_q, pct, pct_raw, owner_l, owned_l, source in edges_data:
        pct_set = f", r.percentage = {pct}" if pct != "" else ""
        lines.append(
            f"// {owner_l or owner_q} --[{pct or '?'}%]--> {owned_l or owned_q}  (via {source})"
        )
        lines.append(
            f'MATCH (a {{qid: "{owner_q}"}}) MATCH (b {{qid: "{owned_q}"}}) '
            f'MERGE (a)-[r:OWNS]->(b) '
            f'SET r.source = "{source}", r.percentage_raw = "{pct_raw}"{pct_set};'
        )
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_update_owner_of_cypher(owner_of_pairs, pct_lookup, path):
    """
    Generates Cypher to enrich existing OWNER_OF edges with percentage data.

    owner_of_pairs : list of (person_name, person_qid, company_qid)
    pct_lookup     : dict {(owner_qid, owned_qid): (pct, pct_raw, source)}

    For each pair:
      ① SET r.percentage on the existing OWNER_OF edge (matched by name + qid)
      ② MERGE an OWNS edge with the same percentage
    Pairs with no Wikidata percentage are logged as comments.
    """
    lines = [
        "// ── UPDATE EXISTING OWNER_OF EDGES WITH PERCENTAGE ──────────────────",
        "// Generated by fetch_ownership_relations.py",
        "//",
        "// Matches Person by name  (as stored in your source_id / name property)",
        "// Matches Company by qid  (as stored in your target_id / qid property)",
        "//",
        "// Each block:",
        "//   ① SET percentage on existing OWNER_OF relationship",
        "//   ② MERGE an OWNS relationship with the same percentage",
        "",
    ]

    with_pct    = 0
    without_pct = 0

    for person_name, person_q, company_q in owner_of_pairs:
        lookup  = pct_lookup.get((person_q, company_q))
        pct     = lookup[0] if lookup else ""
        pct_raw = lookup[1] if lookup else ""
        source  = lookup[2] if lookup else ""

        if pct == "":
            lines.append(
                f"// ⚠  No Wikidata % for: {person_name} -> {company_q}"
                + (f"  (source tried: {source})" if source else "")
            )
            without_pct += 1
            continue

        lines.append(f"// {person_name}  owns {pct}%  of {company_q}  (via {source})")

        # ① Patch the existing OWNER_OF edge — person matched by name
        lines.append(
            f'MATCH (a:Person {{name: {_cypher_str(person_name)}}})'
            f'-[r:OWNER_OF]->'
            f'(b:Company {{qid: "{company_q}"}}) '
            f'SET r.percentage = {pct}, '
            f'r.percentage_raw = "{pct_raw}", '
            f'r.wikidata_source = "{source}";'
        )

        # ② MERGE an OWNS edge (qid-based, works for both Person and Company owners)
        lines.append(
            f'MATCH (a:Person {{qid: "{person_q}"}}) '
            f'MATCH (b:Company {{qid: "{company_q}"}}) '
            f'MERGE (a)-[r2:OWNS]->(b) '
            f'SET r2.percentage = {pct}, '
            f'r2.percentage_raw = "{pct_raw}", '
            f'r2.source = "{source}";'
        )
        lines.append("")
        with_pct += 1

    lines += [
        "// ── Summary ──────────────────────────────────────────────────────────",
        f"// Pairs with percentage       : {with_pct}",
        f"// Pairs without % in Wikidata : {without_pct}",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return with_pct, without_pct
'''

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    person_qids  = load_qids(PERSON_CSV)
    company_qids = load_qids(COMPANY_CSV)

    # ── Load owner_of.csv ────────────────────────────────────────────────────
    print("Loading owner_of.csv ...")
    name_to_qid    = load_name_to_qid(PERSON_CSV)
    owner_of_pairs = load_owner_of_pairs(OWNER_OF_CSV, name_to_qid)
    print(f"  {len(owner_of_pairs):,} existing OWNER_OF pairs loaded")

    # Company QIDs referenced in owner_of.csv but not yet in company.csv
    owner_of_company_qids = {company_q for _, _, company_q in owner_of_pairs}
    extra_company_qids    = owner_of_company_qids - set(company_qids)
    if extra_company_qids:
        print(f"  {len(extra_company_qids):,} company QIDs from owner_of.csv "
              f"not in company.csv — will be queried too")

    # Full query pools
    all_company_qids = list(set(company_qids) | owner_of_company_qids)
    known_qids       = set(person_qids) | set(all_company_qids)

    # Pre-populate type map from original CSVs
    # (extra_company_qids are already included via all_company_qids)
    qid_to_type = {q: "Person"  for q in person_qids}
    qid_to_type.update({q: "Company" for q in all_company_qids})

    print(f"\nLoaded {len(person_qids):,} persons, "
          f"{len(all_company_qids):,} companies "
          f"({len(known_qids):,} unique QIDs to query)\n")

    # ── 1. Three-angle ownership fetch ───────────────────────────────────────
    print("① Querying P1830  (owner of) ...")
    edges_a = fetch_owner_of(list(known_qids))
    print(f"   {len(edges_a):,} statements")

    print("② Querying P127   (owned by) ...")
    edges_b = fetch_owned_by(list(known_qids))
    print(f"   {len(edges_b):,} statements")

    print("③ Querying P3342  (significant person / shareholder %) ...")
    edges_c = fetch_significant_person_stakes(all_company_qids)
    print(f"   {len(edges_c):,} statements\n")

    # Dedupe: (owner, owned) -> best row (prefer one with a non-empty proportion)
    merged = {}
    for owner_q, owner_l, owned_q, owned_l, prop, src in edges_a + edges_b + edges_c:
        if owner_q == owned_q:
            continue
        key      = (owner_q, owned_q)
        existing = merged.get(key)
        if existing is None or (prop and not existing[2]):
            merged[key] = (owner_l, owned_l, prop, src)

    # ── 2. Pre-classify ALL unknown QIDs before routing edges ─────────────────
    # This is the critical fix: previously unknown endpoints were typed "Unknown"
    # at routing time and silently dropped, causing far too few C->C edges.
    all_edge_qids = set()
    for owner_q, owned_q in merged.keys():
        all_edge_qids.add(owner_q)
        all_edge_qids.add(owned_q)

    pre_unknown = all_edge_qids - known_qids
    pre_human   = set()
    pre_org     = set()

    if pre_unknown:
        print(f"Pre-classifying {len(pre_unknown):,} unknown QIDs found in edges ...")
        pre_human, pre_org = classify_entities(list(pre_unknown))
        for q in pre_human: qid_to_type[q] = "Person"
        for q in pre_org:   qid_to_type[q] = "Company"
        known_qids.update(pre_unknown)   # prevent re-fetch downstream
        print(f"  → {len(pre_human):,} new persons, {len(pre_org):,} new companies resolved\n")
    else:
        print("Pre-classification: no unknown QIDs — all edge endpoints already typed\n")

    # ── 3. Route edges into two CSVs ─────────────────────────────────────────
    person_owns_rows  = []
    company_owns_rows = []
    edges_for_cypher  = []
    pct_lookup        = {}
    discovered_qids   = set()   # QIDs that weren't in the original known_qids

    original_known = set(person_qids) | set(all_company_qids)  # snapshot before pre-classification

    for (owner_q, owned_q), (owner_l, owned_l, prop, src) in merged.items():
        pct        = normalize_pct(prop)
        owner_type = qid_to_type.get(owner_q, "Unknown")
        owned_type = qid_to_type.get(owned_q, "Unknown")

        row = {
            "owner_qid":       owner_q,
            "owner_label":     owner_l,
            "owner_type":      owner_type,
            "owned_qid":       owned_q,
            "owned_label":     owned_l,
            "owned_type":      owned_type,
            "percentage":      pct,
            "percentage_raw":  prop,
            "wikidata_source": src,
        }

        if owner_type == "Person" and owned_type == "Company":
            person_owns_rows.append(row)
        elif owner_type == "Company" and owned_type == "Company":
            company_owns_rows.append(row)
        # Unknown or Person->Person edges are intentionally dropped.
        # Add elif branches here if you want to capture those too.

        edges_for_cypher.append((owner_q, owned_q, pct, prop, owner_l, owned_l, src))
        pct_lookup[(owner_q, owned_q)] = (pct, prop, src)

        if owner_q not in original_known: discovered_qids.add(owner_q)
        if owned_q not in original_known: discovered_qids.add(owned_q)

    write_csv(person_owns_rows,  PERSON_OWNS_COMPANY_OUT,  EDGE_FIELDNAMES)
    write_csv(company_owns_rows, COMPANY_OWNS_COMPANY_OUT, EDGE_FIELDNAMES)

    total    = len(person_owns_rows) + len(company_owns_rows)
    with_pct = sum(1 for r in person_owns_rows + company_owns_rows if r["percentage"] != "")
    print(f"\nPerson  -> Company : {len(person_owns_rows):,}  ->  {PERSON_OWNS_COMPANY_OUT}")
    print(f"Company -> Company : {len(company_owns_rows):,}  ->  {COMPANY_OWNS_COMPANY_OUT}")
    print(f"  With % data      : {with_pct:,}")
    print(f"  Missing %        : {total - with_pct:,}  (not in Wikidata)")
    print(f"New QIDs found     : {len(discovered_qids):,}\n")

    # ── 4. Fetch details for all new entities ─────────────────────────────────
    # Use pre-classification results + extra_company_qids from owner_of.csv.
    # We don't re-run classify_entities here because pre-classification already
    # covered every unknown QID that appeared in any edge.
    person_rows  = []
    company_rows = []

    new_person_qids  = pre_human                          # humans discovered in edges
    all_new_company_qids = pre_org | extra_company_qids   # orgs from edges + owner_of.csv

    if new_person_qids:
        print(f"Fetching person details for {len(new_person_qids):,} new persons ...")
        person_rows = fetch_person_details(list(new_person_qids))
        write_csv(person_rows, NEW_PERSONS_OUT)

    if all_new_company_qids:
        print(f"Fetching company details for {len(all_new_company_qids):,} new companies ...")
        company_rows = fetch_company_details(list(all_new_company_qids))
        write_csv(company_rows, NEW_COMPANIES_OUT)

    # ── 5. Write Cypher ───────────────────────────────────────────────────────
    #write_nodes_cypher(person_rows, company_rows, NODES_CYPHER_OUT)
    #print(f"  Node definitions      ->  {NODES_CYPHER_OUT}")

    #write_edges_cypher(edges_for_cypher, qid_to_type, EDGES_CYPHER_OUT)
    #print(f"  New OWNS edges        ->  {EDGES_CYPHER_OUT}")

    #with_pct_u, without_pct_u = write_update_owner_of_cypher(
    #    owner_of_pairs, pct_lookup, UPDATE_CYPHER_OUT
    #)
    #print(f"  Update OWNER_OF edges ->  {UPDATE_CYPHER_OUT}")
    #print(f"    ✓ {with_pct_u} pairs will get a percentage")
    #print(f"    ✗ {without_pct_u} pairs have no % in Wikidata\n")
'''
    print(f"""
─────────────────────────────────────────────────────────
 Neo4j import order
─────────────────────────────────────────────────────────
 Step 1 — create new Person + Company nodes:
   cypher-shell < {NODES_CYPHER_OUT}

 Step 2 — create new OWNS edges (incl. new nodes):
   cypher-shell < {EDGES_CYPHER_OUT}

 Step 3 — patch % onto existing OWNER_OF edges:
   cypher-shell < {UPDATE_CYPHER_OUT}

 Or paste each .cypher file into Neo4j Browser.
─────────────────────────────────────────────────────────
 Verify in Neo4j:
   MATCH (p)-[r:OWNER_OF|OWNS]->(c:Company)
   WHERE r.percentage IS NOT NULL
   RETURN p.name, r.percentage, c.name
   ORDER BY r.percentage DESC
─────────────────────────────────────────────────────────
 Load CSVs directly (alternative to .cypher files):

   // 1. New company nodes
   LOAD CSV WITH HEADERS FROM 'file:///{NEW_COMPANIES_OUT}' AS row
   MERGE (c:Company {{qid: row.qid}})
   SET c.name = row.name, c.country = row.country,
       c.industry = row.industry, c.founded_date = row.founded_date,
       c.headquarters = row.headquarters, c.description = row.description,
       c.data_source = row.data_source;

   // 2. New person nodes
   LOAD CSV WITH HEADERS FROM 'file:///{NEW_PERSONS_OUT}' AS row
   MERGE (p:Person {{qid: row.qid}})
   SET p.name = row.name, p.country = row.country,
       p.birth_date = row.birth_date, p.gender = row.gender,
       p.data_source = row.data_source;

   // 3. Person -> Company edges
   LOAD CSV WITH HEADERS FROM 'file:///{PERSON_OWNS_COMPANY_OUT}' AS row
   MATCH (a:Person  {{qid: row.owner_qid}})
   MATCH (b:Company {{qid: row.owned_qid}})
   MERGE (a)-[r:OWNS]->(b)
   SET r.percentage = toFloat(row.percentage),
       r.percentage_raw = row.percentage_raw,
       r.source = row.wikidata_source;

   // 4. Company -> Company edges
   LOAD CSV WITH HEADERS FROM 'file:///{COMPANY_OWNS_COMPANY_OUT}' AS row
   MATCH (a:Company {{qid: row.owner_qid}})
   MATCH (b:Company {{qid: row.owned_qid}})
   MERGE (a)-[r:OWNS]->(b)
   SET r.percentage = toFloat(row.percentage),
       r.percentage_raw = row.percentage_raw,
       r.source = row.wikidata_source;
─────────────────────────────────────────────────────────
""")
'''

if __name__ == "__main__":
    main()