"""Re-export demo samples with named stock profiles."""
import sys
sys.path.insert(0, '/home/joshua/.local/lib/python3.11/site-packages')

import torch
import json
import numpy as np

data = torch.load('/home/joshua/deepstock/data_v6_10y/training_data_500k.pt', weights_only=False, map_location='cpu')
features = data['features'].numpy()
sector_indices = data['sector_indices'].numpy()
horizon_returns = data['horizon_returns'].numpy()

SECTORS = [
    "Technology", "Healthcare", "Financials", "Consumer Discretionary",
    "Consumer Staples", "Energy", "Industrials", "Materials",
    "Real Estate", "Utilities", "Communication Services", "Unknown"
]

# Well-known stock tickers mapped to sectors for demo
STOCK_PROFILES = {
    "Technology": ["AAPL", "MSFT", "NVDA"],
    "Healthcare": ["JNJ", "PFE", "UNH"],
    "Financials": ["JPM", "GS", "BAC"],
    "Consumer Discretionary": ["AMZN", "TSLA"],
    "Consumer Staples": ["PG", "KO"],
    "Energy": ["XOM", "CVX"],
    "Industrials": ["BA", "CAT"],
    "Materials": ["LIN", "NEM"],
    "Real Estate": ["AMT", "PLD"],
    "Utilities": ["NEE", "DUK"],
    "Communication Services": ["GOOGL", "META"],
}

np.random.seed(42)

demo_samples = []
for sector_name, tickers in STOCK_PROFILES.items():
    sector_idx = SECTORS.index(sector_name)
    mask = sector_indices == sector_idx
    indices = np.where(mask)[0]
    if len(indices) == 0:
        continue
    
    # Shuffle indices for variety
    chosen_indices = np.random.choice(indices, min(len(tickers), len(indices)), replace=False)
    
    for i, ticker in enumerate(tickers[:len(chosen_indices)]):
        idx = chosen_indices[i]
        sample = {
            'ticker': ticker,
            'sector_idx': sector_idx,
            'sector_name': sector_name,
            'features': features[idx].tolist(),
            'horizon_returns': horizon_returns[idx].tolist(),
        }
        demo_samples.append(sample)

# Write as JS file
with open('/home/joshua/deepstock/demo_samples.js', 'w') as f:
    f.write("// DeepStock v7 Demo Samples — Stock profiles with real training features\n\n")
    f.write("export const DEMO_SAMPLES = [\n")
    for i, s in enumerate(demo_samples):
        comma = "," if i < len(demo_samples) - 1 else ""
        feat_arr = ",".join(f"{x:.6f}" for x in s['features'])
        hr_arr = ",".join(f"{x:.6f}" for x in s['horizon_returns'])
        f.write(f'  {{\n')
        f.write(f'    ticker: "{s["ticker"]}",\n')
        f.write(f'    sector_idx: {s["sector_idx"]},\n')
        f.write(f'    sector_name: "{s["sector_name"]}",\n')
        f.write(f'    features: [{feat_arr}],\n')
        f.write(f'    horizon_returns: [{hr_arr}]\n')
        f.write(f'  }}{comma}\n')
    f.write("];\n")

import os
size = os.path.getsize('/home/joshua/deepstock/demo_samples.js')
print(f"Exported {len(demo_samples)} demo samples ({size/1024:.0f} KB)")
