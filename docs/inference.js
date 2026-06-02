/**
 * DeepStock v7 — Pure JavaScript Inference Engine
 * Reimplements the PyTorch model forward pass for browser execution.
 */

// ── Math helpers ──────────────────────────────────────────────────
function gelu(x) {
  return 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, x))));
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}

function layerNorm(x, weight, bias) {
  const n = x.length;
  let mean = 0, var2 = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  for (let i = 0; i < n; i++) var2 += (x[i] - mean) ** 2;
  var2 /= n;
  const invStd = 1 / Math.sqrt(var2 + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = weight[i] * (x[i] - mean) * invStd + bias[i];
  return out;
}

// y = x @ W^T + bias  (W is [out_dim, in_dim], x is [in_dim])
function linear(x, weight, bias) {
  const outDim = bias.length;
  const inDim = x.length;
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let sum = bias[o];
    const wOff = o * inDim;
    for (let i = 0; i < inDim; i++) sum += weight[wOff + i] * x[i];
    out[o] = sum;
  }
  return out;
}

function embedding(idx, weight, dim) {
  const off = idx * dim;
  return weight.slice(off, off + dim);
}

// ── Model forward pass ────────────────────────────────────────────

function film(x, cond, gammaW, gammaB, betaW, betaB) {
  const gamma = linear(cond, gammaW, gammaB);
  const beta = linear(cond, betaW, betaB);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = gamma[i] * x[i] + beta[i];
  return out;
}

function groupAttention(x, qkvW, qkvB, outW, outB, normW, normB) {
  // x: [4, groupDim], self-attention with residual
  const B = 4, D = x[0].length;
  // LayerNorm per group
  const xn = x.map(row => layerNorm(row, normW, normB));
  // QKV projection
  const qkv = xn.map(row => linear(row, qkvW, qkvB)); // [4, 3*D]
  const q = [], k = [], v = [];
  for (let b = 0; b < B; b++) {
    q.push(qkv[b].slice(0, D));
    k.push(qkv[b].slice(D, 2 * D));
    v.push(qkv[b].slice(2 * D, 3 * D));
  }
  // Scaled dot-product attention (1 head)
  const scale = 1 / Math.sqrt(D);
  const attnOut = new Array(B);
  for (let b = 0; b < B; b++) {
    const scores = new Float32Array(B);
    for (let j = 0; j < B; j++) {
      let dot = 0;
      for (let d = 0; d < D; d++) dot += q[b][d] * k[j][d];
      scores[j] = dot * scale;
    }
    const probs = softmax(Array.from(scores));
    const out = new Float32Array(D);
    for (let j = 0; j < B; j++) {
      for (let d = 0; d < D; d++) out[d] += probs[j] * v[j][d];
    }
    attnOut[b] = out;
  }
  // Output projection + residual
  const result = new Array(B);
  for (let b = 0; b < B; b++) {
    const proj = linear(attnOut[b], outW, outB);
    result[b] = new Float32Array(D);
    for (let d = 0; d < D; d++) result[b][d] = x[b][d] + proj[d];
  }
  return result;
}

function gatedResidualBlock(x, normW, normB, mlp0W, mlp0B, mlp3W, mlp3B, gateW, gateB) {
  const hNorm = layerNorm(x, normW, normB);
  const h = linear(hNorm, mlp0W, mlp0B);
  for (let i = 0; i < h.length; i++) h[i] = gelu(h[i]);
  const h2 = linear(h, mlp3W, mlp3B);
  const g = linear(hNorm, gateW, gateB);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    out[i] = x[i] + sigmoid(g[i]) * h2[i];
  }
  return out;
}

function horizonHead(x, bn0W, bn0B, dirW, dirB, rm0W, rm0B, rm2W, rm2B, conf0W, conf0B, conf2W, conf2B) {
  const bn = linear(x, bn0W, bn0B);
  for (let i = 0; i < bn.length; i++) bn[i] = gelu(bn[i]);
  // Direction
  const dirLogits = linear(bn, dirW, dirB);
  // Return magnitude
  let rm = linear(bn, rm0W, rm0B);
  for (let i = 0; i < rm.length; i++) rm[i] = gelu(rm[i]);
  rm = linear(rm, rm2W, rm2B);
  // Confidence
  let conf = linear(bn, conf0W, conf0B);
  for (let i = 0; i < conf.length; i++) conf[i] = gelu(conf[i]);
  conf = linear(conf, conf2W, conf2B);
  conf[0] = sigmoid(conf[0]);
  return { dirLogits, returnPred: rm[0], confidence: conf[0] };
}

// ── Main inference function ───────────────────────────────────────

function deepstockPredict(features, horizonIdx, sectorIdx, w) {
  // 1. Conditioning: concat horizon_embed + sector_embed
  const hEmb = embedding(horizonIdx, w['horizon_embed.weight'], 16);
  const sEmb = embedding(sectorIdx, w['sector_embed.weight'], 12);
  const cond = new Float32Array(28);
  for (let i = 0; i < 16; i++) cond[i] = hEmb[i];
  for (let i = 0; i < 12; i++) cond[16 + i] = sEmb[i];

  // 2. Input normalization
  let x = layerNorm(features, w['input_norm.weight'], w['input_norm.bias']);

  // 3. FiLM conditioning
  x = film(x, cond, w['film.gamma_net.weight'], w['film.gamma_net.bias'],
           w['film.beta_net.weight'], w['film.beta_net.bias']);

  // 4. Group attention (4 groups of 37)
  const groups = [new Float32Array(37), new Float32Array(37), new Float32Array(37), new Float32Array(37)];
  for (let g = 0; g < 4; g++)
    for (let d = 0; d < 37; d++) groups[g][d] = x[g * 37 + d];

  const attended = groupAttention(
    groups,
    w['group_attn.qkv.weight'], w['group_attn.qkv.bias'],
    w['group_attn.out.weight'], w['group_attn.out.bias'],
    w['group_attn.norm.weight'], w['group_attn.norm.bias']
  );

  // Flatten back
  const flat = new Float32Array(148);
  for (let g = 0; g < 4; g++)
    for (let d = 0; d < 37; d++) flat[g * 37 + d] = attended[g][d];

  // 5. Second FiLM
  let x2 = film(flat, cond, w['film2.gamma_net.weight'], w['film2.gamma_net.bias'],
                w['film2.beta_net.weight'], w['film2.beta_net.bias']);

  // 6. Input projection: 148 → 128
  let h = linear(x2, w['input_proj.0.weight'], w['input_proj.0.bias']);
  h = layerNorm(h, w['input_proj.1.weight'], w['input_proj.1.bias']);
  for (let i = 0; i < h.length; i++) h[i] = gelu(h[i]);

  // 7. Gated residual blocks
  for (let b = 0; b < 4; b++) {
    const p = `blocks.${b}.`;
    h = gatedResidualBlock(h,
      w[p+'norm.weight'], w[p+'norm.bias'],
      w[p+'mlp.0.weight'], w[p+'mlp.0.bias'],
      w[p+'mlp.3.weight'], w[p+'mlp.3.bias'],
      w[p+'gate.weight'], w[p+'gate.bias']
    );
  }

  // 8. Horizon heads
  const results = [];
  for (let hi = 0; hi < 6; hi++) {
    const p = `horizon_heads.${hi}.`;
    const head = horizonHead(h,
      w[p+'bottleneck.0.weight'], w[p+'bottleneck.0.bias'],
      w[p+'direction.weight'], w[p+'direction.bias'],
      w[p+'return_mag.0.weight'], w[p+'return_mag.0.bias'],
      w[p+'return_mag.2.weight'], w[p+'return_mag.2.bias'],
      w[p+'confidence.0.weight'], w[p+'confidence.0.bias'],
      w[p+'confidence.2.weight'], w[p+'confidence.2.bias']
    );
    const probs = softmax(Array.from(head.dirLogits));
    results.push({
      dirProbs: { SELL: probs[0], HOLD: probs[1], BUY: probs[2] },
      recommendation: probs[0] > probs[1] && probs[0] > probs[2] ? 'SELL' :
                      probs[2] > probs[0] && probs[2] > probs[1] ? 'BUY' : 'HOLD',
      returnPred: head.returnPred,
      confidence: head.confidence,
    });
  }
  return results;
}
