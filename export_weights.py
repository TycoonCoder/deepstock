"""Export model weights to JS-friendly JSON and extract demo samples."""
import sys
sys.path.insert(0, '/home/joshua/.local/lib/python3.11/site-packages')

import torch
import json
import numpy as np

# Load checkpoint
ckpt = torch.load('/home/joshua/deepstock/checkpoints_v7_compact/best_model.pt', weights_only=False, map_location='cpu')

print("Checkpoint keys:", list(ckpt.keys()))
print("Config:", ckpt.get('config', {}))
print("Epoch:", ckpt.get('epoch'))
print("Val dir acc:", ckpt.get('val_dir_acc'))
print("Val ret mae:", ckpt.get('val_ret_mae'))
print("Composite:", ckpt.get('composite'))
print("H dir acc:", ckpt.get('h_dir_acc'))
print("H ret mae:", ckpt.get('h_ret_mae'))

model_state = ckpt['model_state']
print(f"\nModel state keys ({len(model_state)}):")
total_params = 0
for k, v in model_state.items():
    total_params += v.numel()
    print(f"  {k}: {list(v.shape)} = {v.numel()}")
print(f"\nTotal params: {total_params}")

# Export weights as flat arrays
weights_js = {}
for k, v in model_state.items():
    weights_js[k] = v.numpy().flatten().tolist()

# Also export config
config = ckpt.get('config', {})
training_metrics = {
    'epoch': ckpt.get('epoch', 0),
    'val_dir_acc': ckpt.get('val_dir_acc', 0),
    'val_ret_mae': ckpt.get('val_ret_mae', 0),
    'composite': ckpt.get('composite', 0),
    'h_dir_acc': ckpt.get('h_dir_acc', {}),
    'h_ret_mae': ckpt.get('h_ret_mae', {}),
}

# Write weights as JS module
with open('/home/joshua/deepstock/model_weights.js', 'w') as f:
    f.write("// DeepStock v7 Model Weights — Auto-exported from PyTorch checkpoint\n")
    f.write("// 411,288 parameters total\n\n")
    f.write("export const MODEL_WEIGHTS = {\n")
    for i, (k, v) in enumerate(weights_js.items()):
        comma = "," if i < len(weights_js) - 1 else ""
        f.write(f'  "{k}": new Float32Array([{",".join(f"{x:.8f}" for x in v)}]){comma}\n')
    f.write("};\n\n")
    f.write(f"export const MODEL_CONFIG = {json.dumps(config, default=str)};\n\n")
    f.write(f"export const TRAINING_METRICS = {json.dumps(training_metrics, default=str)};\n")

print(f"\nWeights exported to model_weights.js")

# Now extract demo samples from training data
print("\nLoading training data...")
data = torch.load('/home/joshua/deepstock/data_v6_10y/training_data_500k.pt', weights_only=False, map_location='cpu')
print("Data keys:", list(data.keys()))
features = data['features']
sector_indices = data['sector_indices']
horizon_returns = data.get('horizon_returns', None)
tickers = data.get('tickers', None)
dates = data.get('dates', None)

print(f"Features shape: {features.shape}")
print(f"Sector indices shape: {sector_indices.shape}")
if horizon_returns is not None:
    print(f"Horizon returns shape: {horizon_returns.shape}")
if tickers is not None:
    print(f"Tickers shape: {tickers.shape}")
    print(f"Unique tickers: {len(torch.unique(tickers)) if tickers.ndim > 0 else 'N/A'}")

SECTORS = [
    "Technology", "Healthcare", "Financials", "Consumer Discretionary",
    "Consumer Staples", "Energy", "Industrials", "Materials",
    "Real Estate", "Utilities", "Communication Services", "Unknown"
]

# Pick ~20 diverse samples — different sectors
np.random.seed(42)
sector_indices_np = sector_indices.numpy()
features_np = features.numpy()

demo_samples = []
used_sectors = set()

# Try to get 2 samples per sector
for target_sector in range(12):
    mask = sector_indices_np == target_sector
    indices = np.where(mask)[0]
    if len(indices) == 0:
        continue
    # Pick 2 random indices
    chosen = np.random.choice(indices, min(2, len(indices)), replace=False)
    for idx in chosen:
        ticker_str = ""
        date_str = ""
        if tickers is not None:
            try:
                ticker_str = str(tickers[idx]) if tickers.ndim > 0 else ""
            except:
                pass
        if dates is not None:
            try:
                date_str = str(dates[idx]) if dates.ndim > 0 else ""
            except:
                pass
        
        sample = {
            'sector_idx': int(sector_indices_np[idx]),
            'sector_name': SECTORS[int(sector_indices_np[idx])],
            'features': features_np[idx].flatten().tolist(),
            'ticker': ticker_str,
            'date': date_str,
        }
        if horizon_returns is not None:
            sample['horizon_returns'] = horizon_returns[idx].numpy().flatten().tolist()
        demo_samples.append(sample)

print(f"\nExtracted {len(demo_samples)} demo samples")

# Write demo samples as JS
with open('/home/joshua/deepstock/demo_samples.js', 'w') as f:
    f.write("// DeepStock v7 Demo Samples — Extracted from training data\n\n")
    f.write("export const DEMO_SAMPLES = [\n")
    for i, s in enumerate(demo_samples):
        comma = "," if i < len(demo_samples) - 1 else ""
        ticker_display = s['ticker'] or f"Sample_{s['sector_name']}_{i}"
        feat_arr = ",".join(f"{x:.6f}" for x in s['features'])
        f.write(f'  {{\n')
        f.write(f'    "ticker": "{ticker_display}",\n')
        f.write(f'    "sector_idx": {s["sector_idx"]},\n')
        f.write(f'    "sector_name": "{s["sector_name"]}",\n')
        f.write(f'    "features": new Float32Array([{feat_arr}]),\n')
        if s.get('horizon_returns'):
            hr_arr = ",".join(f"{x:.6f}" for x in s['horizon_returns'])
            f.write(f'    "horizon_returns": [{hr_arr}],\n')
        f.write(f'    "date": "{s["date"]}"\n')
        f.write(f'  }}{comma}\n')
    f.write("];\n")

print("Demo samples exported to demo_samples.js")
print("Done!")
