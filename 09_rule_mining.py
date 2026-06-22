"""
Last Step
────────────────────────────────────────────────────────────────────────────────
Rule mining over the Billionaires KG: ownership chains + board interlocks.

Three outputs:

  1. indirect_ownership.csv
     Multi-hop OWNS/OWNER_OF chains (depth 2–4), with effective ownership %
     computed by multiplying stake percentages along the chain where known.
     e.g. Person A owns 30% of B, B owns 40% of C → A's effective stake in C ≈ 12%

  2. board_interlocks.csv
     Person pairs that sit on ≥2 boards/positions together — i.e. share
     BOARD_MEMBER_OF / BOARD_CHAIR_OF / POSITION_HELD at 2+ different companies.
     Classic corporate-network "interlocking directorate" signal.

  3. association_rules.csv(this no applies in this project)
     For every pair of relation types (r1, r2), tests the rule
         r1(X, Y)  =>  r2(X, Y)
     over all (X,Y) pairs connected by r1, and reports:
       support    = count(r1 ∧ r2)
       confidence = count(r1 ∧ r2) / count(r1)
       lift       = confidence / P(r2)
     High lift + high confidence = a real structural pattern in your KG
     (e.g. "if you Founded a company, you very likely also Own it").
"""

import csv
import itertools
from collections import defaultdict

import pandas as pd
from neo4j import GraphDatabase

# ── Neo4j connection ──────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "135B246a"     

OUT_CHAINS     = "indirect_ownership.csv"
OUT_INTERLOCKS = "board_interlocks.csv"
#OUT_RULES      = "association_rules.csv"
OUT_REPORT     = "rule_mining_report.txt"

MAX_CHAIN_DEPTH   = 4     # how many OWNS hops to follow
MIN_RULE_SUPPORT  = 5     # ignore rule candidates seen fewer than this many times
MIN_INTERLOCK_SHARED = 2  # min shared boards/positions to count as an interlock

RELATION_TYPES = [
    "Founded", "Educated_At", "Employer", "Owner_Of", "Own",
    "Board_Member_Of", "Board_Chair_Of", "Position_Held", "Member_Of",
    "Participated_In",
]


# ─────────────────────────────────────────────────────────────────────────────
# Neo4j helpers
# ─────────────────────────────────────────────────────────────────────────────

def run(driver, cypher, **params):
    with driver.session() as s:
        return [r.data() for r in s.run(cypher, **params)]


def fetch_ownership_edges(driver):
    """
    Pull all person->company and company->company ownership edges with %.
    Both OWNER_OF (person->company) and OWN (company->company) are unioned
    into a single directed "owns" relation for chain-walking.
    """
    rows = run(driver, """
        MATCH (a)-[r:Owner_Of|Own]->(b)
        RETURN a.qid AS src, labels(a)[0] AS src_label, coalesce(a.name,a.qid) AS src_name,
               b.qid AS dst, labels(b)[0] AS dst_label, coalesce(b.name,b.qid) AS dst_name,
               r.percentage AS percentage, type(r) AS rel_type
    """)
    return rows


def fetch_board_edges(driver):
    """
    All person->company/organization board-type relations, used to find
    interlocking directorates (two people sharing 2+ boards).
    """
    rows = run(driver, """
        MATCH (p:Person)-[r:Board_Member_Of|Board_Chair_Of|Position_Held]->(c)
        WHERE c:Company OR c:Organization
        RETURN p.qid AS person_qid, coalesce(p.name,p.qid) AS person_name,
               c.qid AS company_qid, coalesce(c.name,c.qid) AS company_name,
               type(r) AS rel_type
    """)
    return rows


def fetch_relation_pairs(driver, rel_type):
    """All (src_qid, dst_qid) pairs for a given relation type, across labels."""
    rows = run(driver, f"""
        MATCH (a)-[r:{rel_type}]->(b)
        RETURN a.qid AS src, b.qid AS dst
    """)
    return {(r["src"], r["dst"]) for r in rows if r["src"] and r["dst"]}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Ownership chain closure
# ─────────────────────────────────────────────────────────────────────────────

def build_ownership_graph(edges):
    
    adj = defaultdict(list)
    node_info = {}
    for e in edges:
        adj[e["src"]].append(e)
        node_info[e["src"]] = (e["src_label"], e["src_name"])
        node_info[e["dst"]] = (e["dst_label"], e["dst_name"])
    return adj, node_info


def walk_chains(adj, node_info, max_depth):
    """
    DFS from every node, following ownership edges up to max_depth hops.
    Yields chains as lists of edge dicts. Effective % = product of known
    percentages along the path (None if any hop is missing %).
    Cycles are avoided by tracking visited nodes per path.
    """
    chains = []

    def dfs(path_edges, visited):
        if len(path_edges) >= 2:
            chains.append(list(path_edges))
        if len(path_edges) >= max_depth:
            return
        last_dst = path_edges[-1]["dst"] if path_edges else None
        for e in adj.get(last_dst, []):
            if e["dst"] in visited:
                continue   # avoid cycles
            visited.add(e["dst"])
            path_edges.append(e)
            dfs(path_edges, visited)
            path_edges.pop()
            visited.discard(e["dst"])

    for start in list(adj.keys()):
        for e in adj.get(start, []):
            visited = {start, e["dst"]}
            dfs([e], visited)

    return chains


def effective_percentage(chain):
    
    pct = 1.0
    for e in chain:
        p = e.get("percentage")
        if p is None:
            return None
        try:
            pct *= float(p) / 100.0 if float(p) > 1 else float(p)
        except (TypeError, ValueError):
            return None
    return round(pct * 100, 4)


def mine_ownership_chains(driver):
    
    edges = fetch_ownership_edges(driver)
    print(f"   {len(edges):,} direct ownership edges")

    adj, node_info = build_ownership_graph(edges)

    print(f"   Walking chains up to depth {MAX_CHAIN_DEPTH} ...")
    chains = walk_chains(adj, node_info, MAX_CHAIN_DEPTH)
    print(f"   {len(chains):,} multi-hop chains found (depth ≥ 2)")

    rows = []
    for chain in chains:
        start = chain[0]["src"]
        end   = chain[-1]["dst"]
        if start == end:
            continue   # skip ownership cycles back to self
        eff_pct = effective_percentage(chain)
        path_str = " → ".join(
            [chain[0]["src_name"]] + [e["dst_name"] for e in chain]
        )
        pct_chain_str = " × ".join(
            f"{e['percentage']}%" if e.get("percentage") is not None else "?"
            for e in chain
        )
        rows.append({
            "start_qid": start,
            "start_name": chain[0]["src_name"],
            "end_qid": end,
            "end_name": chain[-1]["dst_name"],
            "depth": len(chain),
            "effective_percentage": eff_pct if eff_pct is not None else "",
            "percentage_chain": pct_chain_str,
            "path": path_str,
        })

    # Dedup: keep the shortest / highest-confidence chain per (start, end) pair
    best = {}
    for r in rows:
        key = (r["start_qid"], r["end_qid"])
        if key not in best:
            best[key] = r
        else:
            # Prefer chain with a known effective % over unknown,
            # and shorter depth as tiebreaker
            cur = best[key]
            cur_known = cur["effective_percentage"] != ""
            new_known = r["effective_percentage"] != ""
            if (new_known and not cur_known) or \
               (new_known == cur_known and r["depth"] < cur["depth"]):
                best[key] = r

    final_rows = list(best.values())
    final_rows.sort(key=lambda r: (r["effective_percentage"] == "",
                                   -(r["effective_percentage"] or 0)))

    with open(OUT_CHAINS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "start_qid","start_name","end_qid","end_name",
            "depth","effective_percentage","percentage_chain","path"
        ])
        w.writeheader()
        w.writerows(final_rows)

    with_pct = sum(1 for r in final_rows if r["effective_percentage"] != "")
    print(f"   → {len(final_rows):,} unique indirect ownership pairs")
    print(f"     {with_pct:,} with computable effective %")
    print(f"   Saved -> {OUT_CHAINS}")

    return final_rows


# ─────────────────────────────────────────────────────────────────────────────
# 2. Board interlocks
# ─────────────────────────────────────────────────────────────────────────────

def mine_board_interlocks(driver):
    print("\n② Fetching board / position edges ...")
    edges = fetch_board_edges(driver)
    print(f"   {len(edges):,} board-type edges")

    # company_qid -> set of (person_qid, person_name)
    company_to_people = defaultdict(set)
    person_names = {}
    for e in edges:
        company_to_people[e["company_qid"]].add(e["person_qid"])
        person_names[e["person_qid"]] = e["person_name"]

    # person_qid -> set of company_qids they sit on
    person_to_companies = defaultdict(set)
    company_names = {}
    for e in edges:
        person_to_companies[e["person_qid"]].add(e["company_qid"])
        company_names[e["company_qid"]] = e["company_name"]

    print("   Finding person pairs with shared boards ...")
    pair_shared = defaultdict(set)   # (p1,p2) -> set of shared company_qids

    for company_qid, people in company_to_people.items():
        people = list(people)
        for p1, p2 in itertools.combinations(sorted(people), 2):
            pair_shared[(p1, p2)].add(company_qid)

    rows = []
    for (p1, p2), shared in pair_shared.items():
        if len(shared) < MIN_INTERLOCK_SHARED:
            continue
        rows.append({
            "person_1_qid": p1, "person_1_name": person_names.get(p1, p1),
            "person_2_qid": p2, "person_2_name": person_names.get(p2, p2),
            "shared_company_count": len(shared),
            "shared_companies": "; ".join(
                company_names.get(c, c) for c in sorted(shared)
            ),
        })

    rows.sort(key=lambda r: -r["shared_company_count"])

    with open(OUT_INTERLOCKS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "person_1_qid","person_1_name","person_2_qid","person_2_name",
            "shared_company_count","shared_companies"
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"   → {len(rows):,} interlocking pairs (≥ {MIN_INTERLOCK_SHARED} shared boards)")
    print(f"   Saved -> {OUT_INTERLOCKS}")

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 3. General association rule mining (AMIE-style, single-hop r1 => r2)
# ─────────────────────────────────────────────────────────────────────────────
'''
def mine_association_rules(driver):
    print("\n③ Mining relation-pair association rules ...")
    print(f"   Relation types considered: {RELATION_TYPES}")

    rel_pairs = {}
    for rel in RELATION_TYPES:
        pairs = fetch_relation_pairs(driver, rel)
        if pairs:
            rel_pairs[rel] = pairs
            print(f"   {rel:<18} {len(pairs):>5,} (X,Y) pairs")

    total_entity_pairs = len({p for pairs in rel_pairs.values() for p in pairs})

    rows = []
    for r1, r2 in itertools.permutations(rel_pairs.keys(), 2):
        pairs_r1 = rel_pairs[r1]
        pairs_r2 = rel_pairs[r2]

        support = len(pairs_r1 & pairs_r2)
        if support < MIN_RULE_SUPPORT:
            continue

        confidence = support / len(pairs_r1)
        p_r2       = len(pairs_r2) / max(total_entity_pairs, 1)
        lift       = (confidence / p_r2) if p_r2 > 0 else 0

        rows.append({
            "rule": f"{r1}(X,Y) => {r2}(X,Y)",
            "antecedent": r1,
            "consequent": r2,
            "support": support,
            "confidence": round(confidence, 4),
            "lift": round(lift, 4),
            "antecedent_total": len(pairs_r1),
            "consequent_total": len(pairs_r2),
        })

    rows.sort(key=lambda r: (-r["confidence"], -r["lift"]))

    with open(OUT_RULES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "rule","antecedent","consequent","support","confidence","lift",
            "antecedent_total","consequent_total"
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"   → {len(rows):,} rules with support ≥ {MIN_RULE_SUPPORT}")
    print(f"   Saved -> {OUT_RULES}")

    return rows
'''

# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def write_report(chains, interlocks, rules):
    lines = ["="*70, "  RULE MINING REPORT — Billionaires KG", "="*70, ""]

    lines.append("── TOP INDIRECT OWNERSHIP CHAINS (by effective %) " + "─"*15)
    known = [c for c in chains if c["effective_percentage"] != ""]
    for c in known[:15]:
        lines.append(
            f"  {c['start_name']:<25} → {c['end_name']:<25} "
            f"eff.={c['effective_percentage']:>6}%  depth={c['depth']}  "
            f"[{c['percentage_chain']}]"
        )
    lines.append(f"\n  Total indirect pairs: {len(chains):,}  "
                 f"({len(known):,} with known %)\n")

    lines.append("── TOP BOARD INTERLOCKS " + "─"*40)
    for r in interlocks[:15]:
        lines.append(
            f"  {r['person_1_name']:<22} ↔ {r['person_2_name']:<22} "
            f"shared {r['shared_company_count']} boards: {r['shared_companies']}"
        )
    lines.append(f"\n  Total interlocking pairs: {len(interlocks):,}\n")

    lines.append("── TOP ASSOCIATION RULES (by confidence) " + "─"*25)
    for r in rules[:20]:
        lines.append(
            f"  {r['rule']:<45} "
            f"supp={r['support']:>4}  conf={r['confidence']:.2f}  lift={r['lift']:.2f}"
        )
    lines.append(f"\n  Total rules found: {len(rules):,}\n")

    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nSaved report -> {OUT_REPORT}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    chains     = mine_ownership_chains(driver)
    interlocks = mine_board_interlocks(driver)
    #rules      = mine_association_rules(driver)

    driver.close()

    write_report(chains, interlocks) #rules)
    #{OUT_RULES:<28}  relation-pair association rules
    print(f"""
─────────────────────────────────────────────────────────
 Done. Outputs:
   {OUT_CHAINS:<28}  indirect ownership chains + effective %
   {OUT_INTERLOCKS:<28}  board interlock pairs
   {OUT_REPORT:<28}  human-readable summary
─────────────────────────────────────────────────────────
 Neo4j import (optional) — add indirect ownership as edges:
   LOAD CSV WITH HEADERS FROM 'file:///{OUT_CHAINS}' AS row
   MATCH (a {{qid: row.start_qid}}) MATCH (b {{qid: row.end_qid}})
   MERGE (a)-[r:INDIRECT_OWNER_OF]->(b)
   SET r.effective_percentage = toFloat(row.effective_percentage),
       r.depth = toInteger(row.depth),
       r.path = row.path
─────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()