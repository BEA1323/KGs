from neo4j import GraphDatabase
import pandas as pd

driver = GraphDatabase.driver(
    "bolt://localhost:7687",
    auth=("neo4j", "135B246a")
)

query = """
MATCH (a)-[r]->(b)
RETURN
id(a) as source,
id(b) as target,
type(r) as relation
"""

with driver.session() as session:
    result = session.run(query)
    edges = pd.DataFrame([dict(r) for r in result])

print(edges.head())