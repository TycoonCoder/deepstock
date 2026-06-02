"""Re-export weights in compact float64 format for JS."""
import sys
sys.path.insert(0, '/home/joshua/.local/lib/python3.11/site-packages')

import torch
import json

ckpt = torch.load('/home/joshua/deepstock/checkpoints_v7_compact/best_model.pt', weights_only=False, map_location='cpu')
model_state = ckpt['model_state']

# Build a compact representation - use base64 encoded float32 arrays
import struct
import base64

def float32_to_base64(arr):
    """Convert a flat float array to base64-encoded Float32 binary."""
    binary = struct.pack(f'{len(arr)}f', *arr)
    return base64.b64encode(binary).decode('ascii')

weights_data = {}
shapes = {}
for k, v in model_state.items():
    flat = v.numpy().flatten().tolist()
    # Round to 6 significant figures to save space
    flat_rounded = [round(x, 6) for x in flat]
    weights_data[k] = flat_rounded
    shapes[k] = list(v.shape)

config = ckpt.get('config', {})
# Convert tuples to lists for JSON
if 'horizon_thresholds' in config:
    config['horizon_thresholds'] = {k: list(v) for k, v in config['horizon_thresholds'].items()}

training_metrics = {
    'epoch': ckpt.get('epoch', 0),
    'val_dir_acc': float(ckpt.get('val_dir_acc', 0)),
    'val_ret_mae': float(ckpt.get('val_ret_mae', 0)),
    'composite': float(ckpt.get('composite', 0)),
    'h_dir_acc': {k: float(v) for k, v in ckpt.get('h_dir_acc', {}).items()},
    'h_ret_mae': {k: float(v) for k, v in ckpt.get('h_ret_mae', {}).items()},
}

# Write as a compact JS file using Float32Array from base64
with open('/home/joshua/deepstock/model_weights.js', 'w') as f:
    f.write("// DeepStock v7 Model Weights — Auto-exported from PyTorch checkpoint\n")
    f.write("// 411,288 parameters | 126 weight tensors\n\n")
    
    # Write shapes
    f.write("export const WEIGHT_SHAPES = ")
    f.write(json.dumps(shapes))
    f.write(";\n\n")
    
    # Write weights as compact arrays
    f.write("export const MODEL_WEIGHTS = {\n")
    items = list(weights_data.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        # Use Float32Array.from with the array
        # For compactness, write as typed array
        f.write(f'  "{k}": Float32Array.from([{",".join(f"{x:.6g}" for x in v)}]){comma}\n')
    f.write("};\n\n")
    
    f.write(f"export const MODEL_CONFIG = {json.dumps(config)};\n\n")
    f.write(f"export const TRAINING_METRICS = {json.dumps(training_metrics)};\n")

print("Compact weights exported")
