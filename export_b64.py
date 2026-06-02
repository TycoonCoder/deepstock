"""Export weights as base64-encoded binary Float32 arrays for maximum compactness."""
import sys
sys.path.insert(0, '/home/joshua/.local/lib/python3.11/site-packages')

import torch
import json
import struct
import base64

ckpt = torch.load('/home/joshua/deepstock/checkpoints_v7_compact/best_model.pt', weights_only=False, map_location='cpu')
model_state = ckpt['model_state']

shapes = {}
b64_data = {}
for k, v in model_state.items():
    arr = v.numpy().astype('float32').flatten()
    binary = arr.tobytes()
    b64_data[k] = base64.b64encode(binary).decode('ascii')
    shapes[k] = list(v.shape)

config = ckpt.get('config', {})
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

with open('/home/joshua/deepstock/model_weights.js', 'w') as f:
    f.write("// DeepStock v7 Model Weights — Base64-encoded Float32 binary\n")
    f.write("// 411,288 parameters | 126 weight tensors\n")
    f.write("// Decode: new Float32Array(Uint8Array.from(atob(str), c => c.charCodeAt(0)).buffer)\n\n")
    
    f.write("export const WEIGHT_SHAPES = ")
    f.write(json.dumps(shapes))
    f.write(";\n\n")
    
    f.write("export const MODEL_WEIGHTS_B64 = {\n")
    items = list(b64_data.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        f.write(f'  "{k}": "{v}"{comma}\n')
    f.write("};\n\n")
    
    # Decoder helper
    f.write("""export function decodeWeights() {
  const w = {};
  for (const [k, v] of Object.entries(MODEL_WEIGHTS_B64)) {
    const bin = Uint8Array.from(atob(v), c => c.charCodeAt(0));
    w[k] = new Float32Array(bin.buffer);
  }
  return w;
}

export function reshapeWeight(w, name) {
  const shape = WEIGHT_SHAPES[name];
  // Float32Array is already flat, return as-is with shape info
  return { data: w, shape: shape };
}
""")
    
    f.write(f"\nexport const MODEL_CONFIG = {json.dumps(config)};\n\n")
    f.write(f"export const TRAINING_METRICS = {json.dumps(training_metrics)};\n")

import os
size = os.path.getsize('/home/joshua/deepstock/model_weights.js')
print(f"Base64 weights exported: {size/1024:.0f} KB ({size/1024/1024:.1f} MB)")
