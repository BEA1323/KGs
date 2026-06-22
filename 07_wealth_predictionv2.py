"""
Step 4 GraphSAGE Wealth Prediction for unlabelled Persons
"""

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero , GATConv
from neo4j import GraphDatabase
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

# ── 1. Configuration ────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "135B246a"

HIDDEN_CHANNELS = 256
EPOCHS          = 500
LEARNING_RATE   = 0.05
DROP_OUT        = 0.2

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

# ── 2. Neo4j Fetch Helpers ──────────────────────────────────────────────────
def run_query(driver, cypher):
    with driver.session() as s:
        return [r.data() for r in s.run(cypher)]

def fetch_all_data(driver):
    print("Fetching Nodes...")
    persons = run_query(driver, "MATCH (p:Person) RETURN p.qid AS qid, p.name AS name, p.net_worth_usd_m AS net_worth, p.age AS age, p.gender AS gender, p.self_made AS self_made, p.country AS country, p.industry AS industry")
    companies = run_query(driver, "MATCH (c:Company) RETURN c.qid AS qid, c.employee_count AS employee_count, c.founded_date AS founded_date, c.country AS country, c.industry AS industry, c.stock_exchange AS stock_exchange")
    orgs = run_query(driver, "MATCH (o:Organization) WHERE NOT o:Company RETURN o.qid AS qid, o.country AS country")
    unis = run_query(driver, "MATCH (u:University) RETURN u.qid AS qid, u.country AS country")
    entities = run_query(driver, "MATCH (e:Entity) RETURN e.qid AS qid, e.country AS country")
    
    return pd.DataFrame(persons), pd.DataFrame(companies), pd.DataFrame(orgs), pd.DataFrame(unis), pd.DataFrame(entities)

def fetch_edges(driver, rel_type, src_label, dst_label):
    return run_query(driver, f"MATCH (a:{src_label})-[r:{rel_type}]->(b:{dst_label}) RETURN a.qid AS src_qid, b.qid AS dst_qid")

# ── 3. Feature Engineering & Graph Building ─────────────────────────────────
def safe_label_encode(series):
    # Convert to string, fill NaNs with "MISSING", and encode to integers
    s = series.astype(str).replace(["None", "nan", ""], "MISSING")
    return LabelEncoder().fit_transform(s)

def build_graph(driver, df_p, df_c, df_o, df_u, df_e):
    print("\nBuilding PyG HeteroData...")
    data = HeteroData()
    
    # --- A. Process Person Nodes ---
    p_map = {qid: i for i, qid in enumerate(df_p['qid'])}
    
    # Target: Log1p of Net Worth
    raw_wealth = pd.to_numeric(df_p['net_worth'], errors='coerce').values
    y_wealth = np.log1p(np.where(raw_wealth < 0, np.nan, raw_wealth))
    
    # Features (No Target Leakage! Rank and Net Worth excluded)
    age = pd.to_numeric(df_p['age'], errors='coerce').fillna(df_p['age'].median()).values
    gender = df_p['gender'].apply(lambda x: 1.0 if str(x).upper() == 'M' else (0.0 if str(x).upper() == 'F' else 0.5)).values
    self_made = df_p['self_made'].apply(lambda x: 1.0 if str(x).lower() in ('true', '1') else 0.0).values
    country_enc = safe_label_encode(df_p['country'])
    industry_enc = safe_label_encode(df_p['industry'])
    
    x_person = np.column_stack([age, gender, self_made, country_enc, industry_enc])
    data['person'].x = torch.tensor(StandardScaler().fit_transform(x_person), dtype=torch.float)
    data['person'].y = torch.tensor(y_wealth, dtype=torch.float)
    
    known_mask = ~torch.isnan(data['person'].y)
    data['person'].train_mask = known_mask
    data['person'].predict_mask = ~known_mask
    data['person'].num_nodes = len(df_p)

    # --- B. Process Company Nodes ---
    c_map = {qid: i for i, qid in enumerate(df_c['qid'])}
    emp = np.log1p(pd.to_numeric(df_c['employee_count'], errors='coerce').fillna(0).values)
    year = pd.to_numeric(df_c['founded_date'].str[:4], errors='coerce').fillna(2000).values
    stock = df_c['stock_exchange'].apply(lambda x: 1.0 if pd.notnull(x) else 0.0).values
    c_country = safe_label_encode(df_c['country'])
    c_ind = safe_label_encode(df_c['industry'])
    
    x_company = np.column_stack([emp, year, stock, c_country, c_ind])
    data['company'].x = torch.tensor(StandardScaler().fit_transform(x_company), dtype=torch.float)
    data['company'].num_nodes = len(df_c)

    # --- C. Process Generic Nodes (Org, Uni, Entity) ---
    def process_generic(df, node_type, mapping_dict):
        if len(df) == 0: return mapping_dict
        mapping_dict.update({qid: i for i, qid in enumerate(df['qid'])})
        country = safe_label_encode(df['country'])
        bias = np.ones_like(country) # simple bias term
        x_gen = np.column_stack([country, bias])
        data[node_type].x = torch.tensor(StandardScaler().fit_transform(x_gen), dtype=torch.float)
        data[node_type].num_nodes = len(df)
        return mapping_dict

    o_map = process_generic(df_o, 'organization', {})
    u_map = process_generic(df_u, 'university', {})
    e_map = process_generic(df_e, 'entity', {})
    
    # --- D. Process ALL Edges ---
    print("Fetching and building edges...")
    type_to_map = {
        "Person": p_map, "Company": c_map, 
        "Organization": o_map, "University": u_map, "Entity": e_map
    }
    
    for rel, src_label, dst_label in EDGE_TYPES:
        rows = fetch_edges(driver, rel, src_label, dst_label)
        if not rows: continue
        
        src_map = type_to_map[src_label]
        dst_map = type_to_map[dst_label]
        
        srcs = [src_map[r['src_qid']] for r in rows if r['src_qid'] in src_map and r['dst_qid'] in dst_map]
        dsts = [dst_map[r['dst_qid']] for r in rows if r['src_qid'] in src_map and r['dst_qid'] in dst_map]
        
        if srcs:
            edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
            # Add forward edge
            data[src_label.lower(), rel, dst_label.lower()].edge_index = edge_index
            # Add reverse edge (Crucial for message passing in both directions!)
            data[dst_label.lower(), f"rev_{rel}", src_label.lower()].edge_index = edge_index.flip([0])
            
    return data

# ── 4. Model Definition ─────────────────────────────────────────────────────
class BaseGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        # PyG's Lazy Initialization: (-1, -1) means it figures out feature sizes automatically!
        self.conv1 = GATConv((-1, -1), hidden_channels)
        self.conv2 = GATConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=DROP_OUT, training=self.training)
        x = self.conv2(x, edge_index)
        return x
    
class StableSAGE(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        # Layer 1: Gather neighborhood info
        self.conv1 = SAGEConv((-1, -1), hidden_channels, aggr='mean')
        # Layer 2: Refine neighborhood info
        self.conv2 = SAGEConv((-1, -1), hidden_channels, aggr='mean')
        # Final Output Layer: Separate the prediction logic from the message passing
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # Pass the finalized graph embeddings through the linear layer
        x = self.lin(x)
        return x

# ── 5. Main Execution ───────────────────────────────────────────────────────
def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    # 1. Load Data
    df_p, df_c, df_o, df_u, df_e = fetch_all_data(driver)
    data = build_graph(driver, df_p, df_c, df_o, df_u, df_e)
    driver.close()
    
    # 2. Initialize HeteroGNN
    base_model = StableSAGE(hidden_channels=HIDDEN_CHANNELS, out_channels=1)
    model = to_hetero(base_model, data.metadata(), aggr='mean')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
    criterion = torch.nn.MSELoss()
    
    # 3. Training Loop
    print(f"\nStarting Training on Graph: {data.num_nodes} nodes, {data.num_edges} edges...")
    model.train()
    
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)
        
        train_mask = data['person'].train_mask
        pred_known = out['person'][train_mask].squeeze()
        target_known = data['person'].y[train_mask]
        
        loss = criterion(pred_known, target_known)
        loss.backward()
        optimizer.step()
        
        if epoch % 25 == 0:
            print(f"Epoch {epoch:03d}/{EPOCHS} | MSE Loss: {loss.item():.4f}")
            
    # 4. Predict Missing Values
    model.eval()
    with torch.no_grad():
        final_out = model(data.x_dict, data.edge_index_dict)
        
        predict_mask = data['person'].predict_mask
        predicted_log_wealth = final_out['person'][predict_mask].squeeze()
        
        # Reverse the math to get real dollars
        predicted_wealth_m = torch.expm1(predicted_log_wealth)
        missing_indices = torch.where(predict_mask)[0].tolist()
        
        print("\n── Top 20 Predictions for Unlabeled Persons ──────────────────")
        for i, node_idx in enumerate(missing_indices[:20]):
            name = df_p.iloc[node_idx]['name']
            pred_val = predicted_wealth_m[i].item()
            # If the model predicts a negative wealth (rare but possible), clamp to $0M
            pred_val = max(0, pred_val) 
            print(f" {name:<35} | Predicted Net Worth: ${pred_val:,.2f}M")

if __name__ == "__main__":
    main()