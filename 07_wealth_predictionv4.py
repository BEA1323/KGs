'''
Step 4.2 GraphSAGE Wealth Prediction for labelled Persons
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero
from neo4j import GraphDatabase
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# ── 1. Configuration ────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "135B246a"

HIDDEN_CHANNELS = 256
EPOCHS          = 400
LEARNING_RATE   = 0.01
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
    print("Fetching Nodes from Neo4j...")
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
    s = series.astype(str).replace(["None", "nan", ""], "MISSING")
    return LabelEncoder().fit_transform(s)

def build_graph(driver, df_p, df_c, df_o, df_u, df_e):
    print("\nBuilding PyG HeteroData...")
    data = HeteroData()
    
    # --- A. Process Person Nodes ---
    p_map = {qid: i for i, qid in enumerate(df_p['qid'])}
    
    raw_wealth = pd.to_numeric(df_p['net_worth'], errors='coerce').values
    y_wealth = np.log1p(np.where(raw_wealth < 0, np.nan, raw_wealth))
    
    age = pd.to_numeric(df_p['age'], errors='coerce').fillna(df_p['age'].median()).values
    gender = df_p['gender'].apply(lambda x: 1.0 if str(x).upper() == 'M' else (0.0 if str(x).upper() == 'F' else 0.5)).values
    self_made = df_p['self_made'].apply(lambda x: 1.0 if str(x).lower() in ('true', '1') else 0.0).values
    country_enc = safe_label_encode(df_p['country'])
    industry_enc = safe_label_encode(df_p['industry'])
    
    x_person = np.column_stack([age, gender, self_made, country_enc, industry_enc])
    data['person'].x = torch.tensor(StandardScaler().fit_transform(x_person), dtype=torch.float)
    data['person'].y = torch.tensor(y_wealth, dtype=torch.float)
    
    # --- TRAIN / TEST SPLIT LOGIC ---
    # 1. Find indices of people with known wealth
    known_indices = torch.where(~torch.isnan(data['person'].y))[0]
    torch.manual_seed(42) 
    shuffled_indices = known_indices[torch.randperm(known_indices.size(0))]
    
    # 3. Split 80% Train, 20% Test
    split_idx = int(len(shuffled_indices) * 0.8)
    train_idx = shuffled_indices[:split_idx]
    test_idx = shuffled_indices[split_idx:]
    
    # 4. Create boolean masks
    train_mask = torch.zeros(len(df_p), dtype=torch.bool)
    test_mask = torch.zeros(len(df_p), dtype=torch.bool)
    
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    
    data['person'].train_mask = train_mask
    data['person'].test_mask = test_mask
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

    # --- C. Process Generic Nodes ---
    def process_generic(df, node_type, mapping_dict):
        if len(df) == 0: return mapping_dict
        mapping_dict.update({qid: i for i, qid in enumerate(df['qid'])})
        country = safe_label_encode(df['country'])
        bias = np.ones_like(country)
        x_gen = np.column_stack([country, bias])
        data[node_type].x = torch.tensor(StandardScaler().fit_transform(x_gen), dtype=torch.float)
        data[node_type].num_nodes = len(df)
        return mapping_dict

    o_map = process_generic(df_o, 'organization', {})
    u_map = process_generic(df_u, 'university', {})
    e_map = process_generic(df_e, 'entity', {})
    
    # --- D. Process ALL Edges ---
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
            data[src_label.lower(), rel, dst_label.lower()].edge_index = edge_index
            data[dst_label.lower(), f"rev_{rel}", src_label.lower()].edge_index = edge_index.flip([0])
            
    return data

# ── 4. Original BaseGNN Architecture ────────────────────────────────────────
class BaseGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=DROP_OUT, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class OptimizedSAGE(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        # Layer 1
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels) # Stabilizes data
        
        # Layer 2
        self.conv2 = SAGEConv((-1, -1), hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels) # Stabilizes data
        
        # Final Output Combines Original Features (Skip Connection) + Graph Features
        # We take the output of layer 1 and layer 2 and mash them together
        self.lin = nn.Linear(hidden_channels * 2, out_channels)

    def forward(self, x, edge_index):
        # Pass 1
        h1 = self.conv1(x, edge_index)
        h1 = self.norm1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, p=0.2, training=self.training)
        
        # Pass 2
        h2 = self.conv2(h1, edge_index)
        h2 = self.norm2(h2)
        h2 = F.relu(h2)
        h2 = F.dropout(h2, p=0.2, training=self.training)
        
        # JUMPING KNOWLEDGE: Concatenate Pass 1 and Pass 2 together
        # This prevents the model from forgetting the node's immediate neighborhood
        out = torch.cat([h1, h2], dim=-1)
        
        # Final prediction
        return self.lin(out)


# ── 5. Main Execution ───────────────────────────────────────────────────────
def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    df_p, df_c, df_o, df_u, df_e = fetch_all_data(driver)
    data = build_graph(driver, df_p, df_c, df_o, df_u, df_e)
    driver.close()
    
    base_model = OptimizedSAGE(hidden_channels=HIDDEN_CHANNELS, out_channels=1)
    model = to_hetero(base_model, data.metadata(), aggr='mean')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.MSELoss()
    
    train_count = data['person'].train_mask.sum().item()
    test_count = data['person'].test_mask.sum().item()
    print(f"\nGraph Ready! Training on {train_count} people, Testing on {test_count} people.")
    
    # ── TRAINING LOOP ──
    model.train()
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)
        
        # Optimize ONLY on the Train Mask
        train_mask = data['person'].train_mask
        pred_train = out['person'][train_mask].squeeze()
        target_train = data['person'].y[train_mask]
        
        loss = criterion(pred_train, target_train)
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d}/{EPOCHS} | Train Loss: {loss.item():.4f}")
            
    # ── TESTING / EVALUATION LOOP ──
    print("\nEvaluating on Test Set...")
    model.eval()
    with torch.no_grad():
        final_out = model(data.x_dict, data.edge_index_dict)
        
        test_mask = data['person'].test_mask
        pred_test_log = final_out['person'][test_mask].squeeze()
        target_test_log = data['person'].y[test_mask]
        
        test_loss = criterion(pred_test_log, target_test_log)
        print(f"Final Test MSE Loss (Log Space): {test_loss.item():.4f}")
        
        # Convert values back from Log Space to millions of dollars
        pred_test_m = torch.expm1(pred_test_log)
        actual_test_m = torch.expm1(target_test_log)
        
        test_indices = torch.where(test_mask)[0].tolist()
        
        print("\n── Test Set: Actual vs. Predicted Wealth (Millions) ────────────────")
        print(f" {'Name':<30} | {'Actual Net Worth':<20} | {'Predicted Net Worth'}")
        print("-" * 75)
        
        # Print a sample of 25 people from the test set to compare
        for i, node_idx in enumerate(test_indices[:25]):
            name = df_p.iloc[node_idx]['name']
            actual = actual_test_m[i].item()
            pred = max(0, pred_test_m[i].item()) # Clamp negatives to 0
            
            # Simple string formatting for neat alignment
            print(f" {name[:28]:<30} | ${actual:>10,.2f}M       | ${pred:>10,.2f}M")

if __name__ == "__main__":
    main()