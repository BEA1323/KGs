"""
Billionaire Knowledge Graph — Data Collection v5
=================================================
Built around the actual Forbes 2023 Kaggle CSV with columns:
    rank, personName, age, finalWorth, year, month, category,
    source, country, state, city, countryOfCitizenship,
    organization, selfMade, gender, birthDate, title,
    philanthropyScore, numberOfSiblings, bio, about

Key changes over v4:
  1. SEED-FIRST ATTRIBUTES — birthDate, gender, country, organization,
     title, selfMade, philanthropyScore pulled directly from CSV.
     No separate Wikidata personal-attributes call needed.
  2. SMARTER QID SEARCH    — uses organization + name together for
     disambiguation; handles "& family" cleanup.
  3. WIKIDATA FOCUS        — only fetches *relations* from Wikidata,
     not personal attributes (already in seed).
  4. CLEAN INDUSTRY        — uses 'category' column, plain string.
  5. COMPANY OWNERSHIP     — owned_by, has_subsidiary, listed_on (v4).
  6. data_source column    — wikidata / wikipedia on every edge.

Usage:
    pip install requests pandas
    python 01_data_collection_v5.py --input forbes2023.csv --limit 300 --output data/
    python 01_data_collection_v5.py --input forbes2023.csv --limit 300 --output data/ --resume
"""

import json, re, time, argparse
import requests
import pandas as pd
from pathlib import Path

WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "BillionaireKG/1.0 (student research project)"}
SLEEP = 1.5

# ── Relation map ─────────────────────────────────────────────────────────────
RELATIONS = {
    "P108":  "employer",
    "P463":  "member_of_org",
    "P1830": "owner_of",
    "P69":   "educated_at",
    "P26":   "spouse",
    "P3373": "sibling",
    "P40":   "child",
    "P22":   "father",
    "P25":   "mother",
    "P112":  "founded",
    "P1344": "participated_in",
    "P2715": "board_member_of",
    "P488":  "board_chair_of",
    "P39":   "position_held",
    "P1268": "represents",
    "P127":  "owned_by",
    "P355":  "has_subsidiary",
    "P199":  "business_division",
    "P414":  "listed_on",
}

INVERSE_RELATIONS = {
    "P112":  "founded",
    "P108":  "employer",
    "P488":  "board_chair_of",
    "P169":  "position_held",
    "P1037": "position_held",
}

TYPE_MAP = {
    "Q4830453": "company",  "Q6881511":  "company",
    "Q783794":  "company",  "Q891723":   "company",
    "Q18388277":"company",  "Q1616075":  "company",
    "Q270791":  "company",  "Q2154759":  "company",
    "Q2361758": "company",  "Q11032":    "company",
    "Q1110794": "company",  "Q3947":     "company",
    "Q219577":  "company",
    "Q2659904": "org",      "Q43229":    "org",
    "Q7210356": "org",      "Q484652":   "org",
    "Q167037":  "org",
    "Q3918":    "university","Q38723":   "university",
    "Q9842":    "university","Q875538":  "university",
    "Q902104":  "university","Q3914":    "school",
    "Q11691":   "exchange", "Q82059":    "exchange",
    "Q174990":  "exchange", "Q1468288":  "exchange",
    "Q5":       "person",
    "Q7278":    "political_party",
    "Q163740":  "nonprofit","Q48204":    "nonprofit",
}

NAME_CLEAN_PATTERNS = [
    r"\s*&\s*family\b",
    r"\s*&\s*spouse\b",
    r"\s*et\s+al\.?",
    r"\s*\(.*?\)",
]


# ─────────────────────────────────────────────
# WIKIDATA HELPERS
# ─────────────────────────────────────────────

def sparql(query: str) -> list[dict]:
    try:
        r = requests.get(WIKIDATA_ENDPOINT,
                         params={"query": query, "format": "json"},
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        return [{k: v["value"] for k, v in row.items()}
                for row in r.json()["results"]["bindings"]]
    except Exception as e:
        print(f"    [!] SPARQL: {e}")
        return []


def _is_human(qid: str) -> bool:
    try:
        r = requests.get(WIKIDATA_ENDPOINT,
                         params={"query": f"ASK {{ wd:{qid} wdt:P31 wd:Q5 . }}",
                                 "format": "json"},
                         headers=HEADERS, timeout=10)
        return r.json().get("boolean", False)
    except Exception:
        return True


def clean_name_for_search(name: str) -> str:
    cleaned = name
    for pattern in NAME_CLEAN_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def search_qid(name: str, organization: str = "") -> str | None:
    """
    Search with name first; if result doesn't validate as human,
    try 'name organization' as a more specific query.
    """
    search_name = clean_name_for_search(name)
    for query_str in [search_name, f"{search_name} {organization}".strip()]:
        if not query_str:
            continue
        try:
            r = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={"action": "wbsearchentities", "search": query_str,
                        "language": "en", "type": "item",
                        "limit": 5, "format": "json"},
                headers=HEADERS, timeout=15)
            hits = r.json().get("search", [])
            for hit in hits:
                qid = hit["id"]
                time.sleep(0.3)
                if _is_human(qid):
                    return qid
        except Exception as e:
            print(f"    [!] Search API: {e}")
    return None


# ─────────────────────────────────────────────
# RELATION FETCHER  (3 strategies — no personal attrs)
# ─────────────────────────────────────────────

def _parse_relation_rows(rows: list[dict]) -> list[dict]:
    results = []
    for r in rows:
        entity_qid   = r.get("entity", "").split("/")[-1]
        instance_qid = r.get("instanceOf", "").split("/")[-1]
        entity_type  = TYPE_MAP.get(instance_qid, "entity")
        results.append({
            "relation":           r.get("relation", ""),
            "entity_qid":         entity_qid,
            "entity_label":       r.get("entityLabel", entity_qid),
            "entity_description": r.get("entityDescription", ""),
            "entity_type":        entity_type,
            "entity_country":     r.get("countryLabel", ""),
            "entity_industry":    r.get("industryLabel", ""),
        })
    return results


def fetch_all_relations(person_qid: str) -> list[dict]:
    results = []

    # Strategy 1 — forward
    props_values = "\n".join(
        f'(wdt:{pid} "{label}")' for pid, label in RELATIONS.items())
    results += _parse_relation_rows(sparql(f"""
    SELECT DISTINCT ?relation ?entity ?entityLabel ?entityDescription
                    ?instanceOf ?countryLabel ?industryLabel
    WHERE {{
      VALUES (?prop ?relation) {{ {props_values} }}
      wd:{person_qid} ?prop ?entity .
      OPTIONAL {{ ?entity wdt:P31  ?instanceOf . }}
      OPTIONAL {{ ?entity wdt:P17  ?country . }}
      OPTIONAL {{ ?entity wdt:P452 ?industry . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
    }}"""))

    # Strategy 2 — inverse
    inv_props = "\n".join(
        f'(wdt:{pid} "{label}")' for pid, label in INVERSE_RELATIONS.items())
    results += _parse_relation_rows(sparql(f"""
    SELECT DISTINCT ?relation ?entity ?entityLabel ?entityDescription
                    ?instanceOf ?countryLabel ?industryLabel
    WHERE {{
      VALUES (?prop ?relation) {{ {inv_props} }}
      ?entity ?prop wd:{person_qid} .
      OPTIONAL {{ ?entity wdt:P31  ?instanceOf . }}
      OPTIONAL {{ ?entity wdt:P17  ?country . }}
      OPTIONAL {{ ?entity wdt:P452 ?industry . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
    }}"""))

    # Strategy 3 — qualifier-based positions
    results += _parse_relation_rows(sparql(f"""
    SELECT DISTINCT ?relation ?entity ?entityLabel ?entityDescription
                    ?instanceOf ?countryLabel ?industryLabel
    WHERE {{
      wd:{person_qid} p:P39 ?stmt .
      ?stmt ps:P39 ?positionItem .
      OPTIONAL {{ ?stmt pq:P1027 ?entity . }}
      OPTIONAL {{ ?stmt pq:P108  ?entity . }}
      BIND("position_held" AS ?relation)
      OPTIONAL {{ ?entity wdt:P31  ?instanceOf . }}
      OPTIONAL {{ ?entity wdt:P17  ?country . }}
      OPTIONAL {{ ?entity wdt:P452 ?industry . }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
    }}"""))

    seen: dict[tuple, dict] = {}
    for row in results:
        if not row["entity_qid"]:
            continue
        key = (row["relation"], row["entity_qid"])
        if key not in seen or seen[key]["entity_type"] == "entity":
            seen[key] = row
    return list(seen.values())


# ─────────────────────────────────────────────
# WIKIPEDIA INFOBOX FALLBACK
# ─────────────────────────────────────────────

WIKI_FALLBACK_THRESHOLD = 3

def _parse_wikitext_infobox(wikitext: str) -> dict[str, str]:
    start = wikitext.find("{{Infobox")
    if start == -1:
        start = wikitext.find("{{infobox")
    if start == -1:
        return {}
    depth, end = 0, start
    for i, _ in enumerate(wikitext[start:], start):
        if wikitext[i:i+2] == "{{":  depth += 1
        elif wikitext[i:i+2] == "}}":
            depth -= 1
            if depth == 0:
                end = i + 2; break
    result = {}
    for line in wikitext[start:end].split("\n"):
        line = line.strip()
        if line.startswith("|") and "=" in line:
            key, _, val = line[1:].partition("=")
            result[key.strip().lower()] = val.strip()
    return result


def _extract_names_from_wikitext(text: str) -> list[str]:
    text = re.sub(r'\[\[([^|\]]+)\|([^\]]+)\]\]', r'\2', text)
    text = re.sub(r'\[\[([^\]]+)\]\]',             r'\1', text)
    text = re.sub(r'\{\{[^}]+\}\}', '', text)
    text = re.sub(r'<[^>]+>', ', ', text)
    cleaned = []
    for p in re.split(r'[,;\n*•]+', text):
        p = re.sub(r'\(.*?\)', '', p).strip(" '\"[](){}")
        if p and len(p) > 1:
            cleaned.append(p)
    return cleaned


def _slugify(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')[:60]


def fetch_wikipedia_infobox(name: str, person_qid: str) -> list[dict]:
    results = []
    try:
        r = requests.get("https://www.wikidata.org/w/api.php",
            params={"action": "wbgetentities", "ids": person_qid,
                    "props": "sitelinks", "sitefilter": "enwiki", "format": "json"},
            headers=HEADERS, timeout=15)
        page_title = (r.json()["entities"][person_qid]
                       .get("sitelinks", {}).get("enwiki", {}).get("title", "")
                      or clean_name_for_search(name))
    except Exception:
        page_title = clean_name_for_search(name)

    try:
        r = requests.get("https://en.wikipedia.org/w/api.php",
            params={"action": "query", "titles": page_title,
                    "prop": "revisions", "rvprop": "content",
                    "rvslots": "main", "rvsection": "0",
                    "format": "json", "formatversion": "2"},
            headers=HEADERS, timeout=20)
        wikitext = (r.json()["query"]["pages"][0]
                     ["revisions"][0]["slots"]["main"]["content"])
    except Exception as e:
        print(f"      [wiki] fetch failed: {e}"); return []

    infobox = _parse_wikitext_infobox(wikitext)
    if not infobox:
        print(f"      [wiki] no infobox"); return []

    FIELD_MAP = {
        "employer":     ("employer",        "company"),
        "alma_mater":   ("educated_at",     "university"),
        "education":    ("educated_at",     "university"),
        "alma mater":   ("educated_at",     "university"),
        "spouse":       ("spouse",          "person"),
        "spouses":      ("spouse",          "person"),
        "children":     ("child",           "person"),
        "boards":       ("board_member_of", "company"),
        "organization": ("member_of_org",   "org"),
        "organisation": ("member_of_org",   "org"),
        "foundation":   ("founded",         "nonprofit"),
        "party":        ("member_of_org",   "political_party"),
    }
    for field, (relation, etype) in FIELD_MAP.items():
        raw = infobox.get(field, "")
        if not raw:
            continue
        for entity_name in _extract_names_from_wikitext(raw):
            if len(entity_name) < 2:
                continue
            results.append({
                "relation":           relation,
                "entity_qid":         f"wiki_{_slugify(entity_name)}",
                "entity_label":       entity_name,
                "entity_description": "(from Wikipedia infobox)",
                "entity_type":        etype,
                "entity_country":     "",
                "entity_industry":    "",
                "source":             "wikipedia",
            })
    print(f"      [wiki] infobox → {len(results)} relations")
    return results


# ─────────────────────────────────────────────
# PERSON ENRICHMENT
# ─────────────────────────────────────────────

def enrich_person(name: str, organization: str = "") -> dict:
    print(f"  → {name}")
    qid = search_qid(name, organization)
    if not qid:
        print(f"    [!] QID not found")
        return {"name": name, "qid": None, "relations": []}
    time.sleep(SLEEP)

    rels = fetch_all_relations(qid)
    print(f"    QID={qid}  wikidata_relations={len(rels)}", end="")

    if len(rels) < WIKI_FALLBACK_THRESHOLD:
        print(f"  → sparse, trying Wikipedia …")
        time.sleep(SLEEP)
        wiki_rels = fetch_wikipedia_infobox(name, qid)
        existing  = {(r["relation"], r["entity_label"]) for r in rels}
        for wr in wiki_rels:
            if (wr["relation"], wr["entity_label"]) not in existing:
                rels.append(wr)
        print(f"    total after merge: {len(rels)}")
    else:
        print()

    return {"name": name, "qid": qid, "relations": rels}


# ─────────────────────────────────────────────
# ENTITY ENRICHMENT
# ─────────────────────────────────────────────

ENTITY_BATCH_SIZE = 50

def enrich_entities(entity_qids: list[str]) -> dict[str, dict]:
    real_qids = [q for q in entity_qids if not q.startswith("wiki_")]
    print(f"  Enriching {len(real_qids)} real-QID entities "
          f"(+{len(entity_qids)-len(real_qids)} wiki_ skipped) "
          f"in batches of {ENTITY_BATCH_SIZE} …")
    all_attrs: dict[str, dict] = {}
    for i in range(0, len(real_qids), ENTITY_BATCH_SIZE):
        batch = real_qids[i: i + ENTITY_BATCH_SIZE]
        values_block = " ".join(f"wd:{q}" for q in batch)
        rows = sparql(f"""
        SELECT DISTINCT ?entity ?inceptionDate ?founderLabel ?hqLabel
                        ?locationLabel ?employees ?exchangeLabel ?parentLabel
        WHERE {{
          VALUES ?entity {{ {values_block} }}
          OPTIONAL {{ ?entity wdt:P571  ?inceptionDate . }}
          OPTIONAL {{ ?entity wdt:P112  ?founder . }}
          OPTIONAL {{ ?entity wdt:P159  ?hq . }}
          OPTIONAL {{ ?entity wdt:P131  ?location . }}
          OPTIONAL {{ ?entity wdt:P1128 ?employees . }}
          OPTIONAL {{ ?entity wdt:P414  ?exchange . }}
          OPTIONAL {{ ?entity wdt:P127  ?parent . }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en" . }}
        }}""")
        for r in rows:
            qid = r.get("entity", "").split("/")[-1]
            if not qid:
                continue
            raw_inc  = r.get("inceptionDate", "")
            existing = all_attrs.get(qid, {})
            all_attrs[qid] = {
                "founded_date":   (raw_inc[:10] if raw_inc else "") or existing.get("founded_date", ""),
                "founder":        r.get("founderLabel", "")  or existing.get("founder", ""),
                "headquarters":   r.get("hqLabel", "")       or existing.get("headquarters", ""),
                "location":       r.get("locationLabel", "") or existing.get("location", ""),
                "employee_count": r.get("employees", "")     or existing.get("employee_count", ""),
                "stock_exchange": r.get("exchangeLabel", "") or existing.get("stock_exchange", ""),
                "parent_company": r.get("parentLabel", "")   or existing.get("parent_company", ""),
            }
        print(f"    batch {i//ENTITY_BATCH_SIZE+1}: {len(rows)} results")
        time.sleep(SLEEP)
    return all_attrs


# ─────────────────────────────────────────────
# SEED LIST LOADER
# ─────────────────────────────────────────────

def load_seed(path: str, limit: int) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Deduplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    # Normalise column names
    rename = {}
    for col in df.columns:
        lc = col.lower().strip()
        if   lc in ["personname", "name", "full_name", "fullname"]:
            rename[col] = "name"
        elif lc in ["finalworth", "networth", "net_worth", "wealth", "worth"]:
            rename[col] = "net_worth_usd_m"
        elif lc in ["country", "nationality"]:          # residence / operating country
            rename[col] = "country"
        elif lc == "countryofcitizenship":              # kept separate from country
            rename[col] = "citizenship"
        elif lc in ["industries", "industry", "sector", "category"]:
            rename[col] = "industry"
        elif lc == "source":                            # "Tesla, SpaceX" wealth source
            rename[col] = "sourcecompany"
        elif lc in ["rank", "ranking", "forbes_rank"]:
            rename[col] = "rank"
        elif lc == "organization":
            rename[col] = "organization"
        elif lc in ["selfmade", "self_made"]:
            rename[col] = "self_made"
        elif lc == "gender":
            rename[col] = "gender"
        elif lc in ["birthdate", "birth_date"]:
            rename[col] = "birth_date"
        elif lc == "title":
            rename[col] = "title"
        elif lc in ["philanthropyscore", "philanthropy_score"]:
            rename[col] = "philanthropy_score"
        elif lc == "age":
            rename[col] = "age"
        elif lc in ["state", "city"]:
            rename[col] = lc
    df = df.rename(columns=rename)

    # Ensure all expected columns exist
    for col in ["name","net_worth_usd_m","country","citizenship","industry",
                "sourcecompany","organization","self_made","gender","birth_date",
                "title","philanthropy_score","age","state","city","rank"]:
        if col not in df.columns:
            df[col] = ""

    # Clean net_worth
    def clean_worth(v):
        if pd.isna(v) or str(v).strip() == "": return ""
        v = str(v).replace(",", "").replace("$", "").strip()
        if v.upper().endswith("B"):
            try: return str(float(v[:-1]) * 1000)
            except: pass
        if v.upper().endswith("M"):
            try: return str(float(v[:-1]))
            except: pass
        try: return str(float(v))
        except: return ""

    df["net_worth_usd_m"] = df["net_worth_usd_m"].apply(clean_worth)

    # Clean birth_date: keep YYYY-MM-DD only
    def clean_date(v):
        if pd.isna(v) or str(v).strip() == "": return ""
        return str(v).strip()[:10]

    df["birth_date"] = df["birth_date"].apply(clean_date)

    # Clean self_made: normalise to True/False string
    df["self_made"] = df["self_made"].astype(str).str.strip().str.title()

    # Clean industry: plain string
    df["industry"] = df["industry"].fillna("").astype(str).str.strip()

    # Sort and limit
    df = df.dropna(subset=["name"])
    df["name"] = df["name"].astype(str).str.strip()
    df = df[df["name"] != ""]
    try:
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
        df = df.sort_values("rank").head(limit)
    except Exception:
        df = df.head(limit)

    keep = [c for c in ["rank","name","net_worth_usd_m","country","citizenship",
                         "industry","sourcecompany","organization","self_made",
                         "gender","birth_date","title","philanthropy_score",
                         "age","state","city"]
            if c in df.columns]
    df = df[keep]

    print(f"[✓] Loaded {len(df)} billionaires")
    filled_worth = df["net_worth_usd_m"].ne("").sum()
    print(f"    net_worth filled     : {filled_worth}/{len(df)}")
    print(f"    birth_date filled    : {df['birth_date'].ne('').sum()}/{len(df)}")
    print(f"    citizenship filled   : {df['citizenship'].ne('').sum()}/{len(df)}")
    print(f"    organization filled  : {df['organization'].ne('').sum()}/{len(df)}")
    print(f"    sample              : {df['name'].head(3).tolist()}")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# BUILD OUTPUT TABLES
# ─────────────────────────────────────────────

def build_tables(seed_df: pd.DataFrame,
                 enriched: list[dict],
                 entity_attrs: dict[str, dict]):

    qid_map = {e["name"]: e["qid"] for e in enriched}

    # ── Person nodes — attributes come FROM SEED, not Wikidata ───────────
    persons = []
    for _, row in seed_df.iterrows():
        name = row["name"]
        persons.append({
            "id":                name,
            "node_type":         "person",
            "label":             name,
            "qid":               qid_map.get(name, ""),
            "net_worth_usd_m":   row.get("net_worth_usd_m", ""),
            "country":           row.get("country", ""),
            "citizenship":       row.get("citizenship", ""),      # ★ separate field
            "industry":          row.get("industry", ""),
            "sourcecompany":     row.get("sourcecompany", ""),    # ★ e.g. "Tesla, SpaceX"
            "birth_date":        row.get("birth_date", ""),
            "gender":            row.get("gender", ""),
            "age":               row.get("age", ""),
            "organization":      row.get("organization", ""),
            "title":             row.get("title", ""),
            "self_made":         row.get("self_made", ""),
            "philanthropy_score":row.get("philanthropy_score", ""),
            "state":             row.get("state", ""),
            "city":              row.get("city", ""),
        })
    persons_df = pd.DataFrame(persons)

    # ── Edges + entity registry ───────────────────────────────
    entity_registry: dict[str, dict] = {}
    edges = []
    for person in enriched:
        if not person["qid"]:
            continue
        for rel in person["relations"]:
            eq = rel["entity_qid"]
            if not eq:
                continue
            edges.append({
                "source":             person["name"],
                "source_qid":         person["qid"],
                "relation":           rel["relation"],
                "target":             eq,
                "target_label":       rel["entity_label"],
                "target_description": rel["entity_description"],
                "target_type":        rel["entity_type"],
                "target_country":     rel["entity_country"],
                "target_industry":    rel["entity_industry"],
                "data_source":        rel.get("source", "wikidata"),
            })
            if eq not in entity_registry or \
               not entity_registry[eq].get("entity_description"):
                entity_registry[eq] = rel

    edges_df = pd.DataFrame(edges) if edges else pd.DataFrame()

    # ── Entity nodes ──────────────────────────────────────────
    entity_nodes = []
    for qid, rel in entity_registry.items():
        inst = entity_attrs.get(qid, {})
        entity_nodes.append({
            "id":             qid,
            "node_type":      rel["entity_type"],
            "label":          rel["entity_label"],
            "qid":            qid,
            "description":    rel["entity_description"],
            "country":        rel["entity_country"],
            "industry":       rel["entity_industry"],
            "founded_date":   inst.get("founded_date", ""),
            "founder":        inst.get("founder", ""),
            "headquarters":   inst.get("headquarters", ""),
            "location":       inst.get("location", ""),
            "employee_count": inst.get("employee_count", ""),
            "stock_exchange": inst.get("stock_exchange", ""),
            "parent_company": inst.get("parent_company", ""),
            "data_source":    rel.get("source", "wikidata"),
        })
    entities_df = pd.DataFrame(entity_nodes) if entity_nodes else pd.DataFrame()

    return persons_df, entities_df, edges_df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True)
    ap.add_argument("--limit",  type=int, default=300)
    ap.add_argument("--output", default="data/")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # 1 — seed
    print("\n[1/4] Loading seed list …")
    seed_df = load_seed(args.input, args.limit)
    seed_df.to_csv(out / "persons_seed.csv", index=False)

    # Build org lookup for smarter QID search
    org_lookup = dict(zip(seed_df["name"], seed_df.get("organization", "")))

    # 2 — enrich persons (relations only — no personal attr SPARQL)
    raw_path = out / "enriched_raw.json"
    if args.resume and raw_path.exists():
        print("\n[2/4] Resuming enrichment …")
        enriched = json.loads(raw_path.read_text(encoding="utf-8"))
        done = {e["name"] for e in enriched}
        todo = [n for n in seed_df["name"] if n not in done]
        print(f"  done={len(done)}  remaining={len(todo)}")
        for name in todo:
            enriched.append(enrich_person(name, org_lookup.get(name, "")))
            time.sleep(SLEEP)
    else:
        print(f"\n[2/4] Enriching {len(seed_df)} people …")
        enriched = []
        for name in seed_df["name"]:
            enriched.append(enrich_person(name, org_lookup.get(name, "")))
            time.sleep(SLEEP)

    raw_path.write_text(
        json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [✓] Saved → {raw_path}")

    # 3 — enrich entities
    print("\n[3/4] Enriching entity nodes …")
    all_entity_qids = list({
        rel["entity_qid"]
        for person in enriched
        for rel in person.get("relations", [])
        if rel.get("entity_qid")
    })
    entity_attrs = enrich_entities(all_entity_qids)
    entity_raw = out / "entity_attrs_raw.json"
    entity_raw.write_text(
        json.dumps(entity_attrs, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4 — build tables
    print("\n[4/4] Building tables …")
    persons_df, entities_df, edges_df = build_tables(seed_df, enriched, entity_attrs)

    persons_df.to_csv(out / "nodes_persons.csv",   index=False)
    entities_df.to_csv(out / "nodes_entities.csv", index=False)
    edges_df.to_csv(out / "edges.csv",             index=False)

    print(f"\n  nodes_persons.csv   → {len(persons_df):>5} rows")
    print(f"  nodes_entities.csv  → {len(entities_df):>5} rows")
    print(f"  edges.csv           → {len(edges_df):>5} rows")

    if not edges_df.empty:
        print(f"\n  Relation breakdown:")
        for rel, cnt in edges_df["relation"].value_counts().items():
            print(f"    {rel:<25} {cnt}")

    if not entities_df.empty:
        print(f"\n  Entity type breakdown:")
        for etype, cnt in entities_df["node_type"].value_counts().items():
            print(f"    {etype:<20} {cnt}")

    if not edges_df.empty and "data_source" in edges_df.columns:
        src_counts = edges_df["data_source"].value_counts()
        print(f"\n  Edge sources:")
        for src, cnt in src_counts.items():
            print(f"    {src:<15} {cnt}")

    filled_worth = persons_df["net_worth_usd_m"].ne("").sum()
    print(f"\n  Persons with net worth  : {filled_worth}/{len(persons_df)}")
    print(f"  Persons with birth_date : "
          f"{persons_df['birth_date'].ne('').sum()}/{len(persons_df)}")

    print("\n✅ Done.")

if __name__ == "__main__":
    main()