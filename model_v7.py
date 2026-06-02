"""
DeepStock v7 — Improved Multi-Head Price Target Architecture

Key improvements from v6:
1. Focal loss for direction heads — prevents class collapse (fixes 30d=0% bug)
2. Asymmetric thresholds — wider SELL thresholds to match market downside
3. Horizon-aware loss scaling — longer horizons get more weight during training
4. Deeper shared trunk with skip connections — better feature extraction
5. Gated residual blocks — better gradient flow
6. Multi-scale horizon heads — each head has a different bottleneck size
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Horizon config ──────────────────────────────────────────────────
HORIZONS = {
    "1d": 1,
    "5d": 5,
    "30d": 30,
    "90d": 90,
    "180d": 180,
    "365d": 365,
}

# Asymmetric thresholds: SELL side wider (markets fall faster)
# This creates more balanced labels and better bear-market detection
HORIZON_THRESHOLDS = {
    "1d":  (0.015, 0.020),   # SELL < -1.5%, BUY > +2.0%
    "5d":  (0.025, 0.030),   # SELL < -2.5%, BUY > +3.0%
    "30d": (0.040, 0.050),   # SELL < -4.0%, BUY > +5.0%
    "90d": (0.080, 0.100),   # SELL < -8%, BUY > +10%
    "180d":(0.120, 0.150),   # SELL < -12%, BUY > +15%
    "365d":(0.180, 0.220),   # SELL < -18%, BUY > +22%
}

# 11 GICS sectors + 1 "unknown"
SECTORS = [
    "Technology", "Healthcare", "Financials", "Consumer Discretionary",
    "Consumer Staples", "Energy", "Industrials", "Materials",
    "Real Estate", "Utilities", "Communication Services", "Unknown"
]
HORIZON_DAYS = list(HORIZONS.values())
HORIZON_KEYS = list(HORIZONS.keys())
NUM_SECTORS = len(SECTORS)
NUM_HORIZONS = len(HORIZONS)

FEATURE_DIM = 148  # Same features as v6, can be expanded later
HORIZON_EMBED_DIM = 16
SECTOR_EMBED_DIM = 12
NUM_CLASSES = 3  # SELL=0, HOLD=1, BUY=2


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: gamma * x + beta."""
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.gamma_net = nn.Linear(cond_dim, feat_dim)
        self.beta_net = nn.Linear(cond_dim, feat_dim)
        nn.init.zeros_(self.gamma_net.weight)
        nn.init.zeros_(self.gamma_net.bias)
        nn.init.zeros_(self.beta_net.weight)
        nn.init.zeros_(self.beta_net.bias)

    def forward(self, x, cond):
        gamma = self.gamma_net(cond)
        beta = self.beta_net(cond)
        return gamma * x + beta


class FeatureGroupAttention(nn.Module):
    """Lightweight self-attention over 4 feature groups."""
    def __init__(self, group_dim=37, n_heads=1):
        super().__init__()
        self.group_dim = group_dim
        self.n_heads = n_heads
        self.head_dim = group_dim // n_heads
        self.qkv = nn.Linear(group_dim, group_dim * 3)
        self.out = nn.Linear(group_dim, group_dim)
        self.norm = nn.LayerNorm(group_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, N, D = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out(out)
        return residual + out


class GatedResidualBlock(nn.Module):
    """Gated residual MLP block — better gradient flow than vanilla residual.
    gate = sigmoid(W_g * norm(x))
    out = gate * MLP(norm(x)) + (1 - gate) * x
    """
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.gate = nn.Linear(dim, dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.ones_(self.gate.bias)  # Initialize gate to ~1 (pass-through)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.mlp(self.norm(x))
        g = torch.sigmoid(self.gate(self.norm(x)))
        return self.drop(x + g * h)


class HorizonHead(nn.Module):
    """Per-horizon 3-head: direction (cls) + return magnitude (reg) + confidence.
    Bottleneck size scales with horizon length — longer horizons need more capacity.
    """
    def __init__(self, in_dim, bottleneck_dim=48, dropout=0.1):
        super().__init__()
        # Shared bottleneck
        self.bottleneck = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Direction head: BUY/HOLD/SELL
        self.direction = nn.Linear(bottleneck_dim, NUM_CLASSES)
        # Return magnitude head
        self.return_mag = nn.Sequential(
            nn.Linear(bottleneck_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Confidence head
        self.confidence = nn.Sequential(
            nn.Linear(bottleneck_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        shared = self.bottleneck(x)
        dir_logits = self.direction(shared)
        ret_pred = self.return_mag(shared).squeeze(-1)
        conf_pred = self.confidence(shared).squeeze(-1)
        return dir_logits, ret_pred, conf_pred


class DeepStockModelV7(nn.Module):
    """
    DeepStock v7 — Improved Multi-Head Price Target Architecture.
    
    Key changes from v6:
    - Gated residual blocks instead of vanilla residual
    - Multi-scale horizon heads (longer horizons get bigger bottlenecks)
    - Asymmetric thresholds for better SELL detection
    """
    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        n_sectors=NUM_SECTORS,
        n_horizons=NUM_HORIZONS,
        hidden_dim=128,
        n_residual_blocks=4,  # More blocks than v6 default of 2
        dropout=0.15,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        # Pad feature_dim to be divisible by 4 for group attention
        self.pad_dim = math.ceil(feature_dim / 4) * 4
        self.group_dim = self.pad_dim // 4
        self.padded = self.pad_dim != feature_dim

        # Embeddings
        self.horizon_embed = nn.Embedding(n_horizons, HORIZON_EMBED_DIM)
        self.sector_embed = nn.Embedding(n_sectors, SECTOR_EMBED_DIM)
        cond_dim = HORIZON_EMBED_DIM + SECTOR_EMBED_DIM  # 28

        # Input normalization
        self.input_norm = nn.LayerNorm(feature_dim)

        # FiLM conditioning
        self.film = FiLM(cond_dim, self.pad_dim)

        # Feature group attention (4 groups)
        self.group_attn = FeatureGroupAttention(self.group_dim, n_heads=1)

        # Second FiLM after attention
        self.film2 = FiLM(cond_dim, self.pad_dim)

        # Input projection: features -> hidden
        self.input_proj = nn.Sequential(
            nn.Linear(self.pad_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gated residual trunk
        self.blocks = nn.Sequential(
            *[GatedResidualBlock(hidden_dim, dropout) for _ in range(n_residual_blocks)]
        )

        # Multi-scale horizon heads — longer horizons get bigger bottlenecks
        # Keep small to maintain data ratio
        bottleneck_sizes = [24, 28, 32, 40, 48, 56]  # 1d=24, 5d=28, ..., 365d=56
        self.horizon_heads = nn.ModuleList([
            HorizonHead(hidden_dim, bottleneck_dim=bn, dropout=dropout * 0.5)
            for bn in bottleneck_sizes
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, features, horizon_idx, sector_idx):
        """
        Args:
            features: (B, 148) — feature vector
            horizon_idx: (B,) — integer horizon index (0-5)
            sector_idx: (B,) — integer sector index (0-11)
        Returns:
            dir_logits: (B, 3) — direction logits
            return_pred: (B,) — predicted return fraction
            confidence: (B,) — confidence score [0, 1]
        """
        B = features.shape[0]

        # Conditioning vector
        h_emb = self.horizon_embed(horizon_idx)
        s_emb = self.sector_embed(sector_idx)
        cond = torch.cat([h_emb, s_emb], dim=-1)

        # Input normalization
        x = self.input_norm(features)

        # Pad to divisible by 4
        if self.padded:
            x = F.pad(x, (0, self.pad_dim - self.feature_dim))

        # FiLM conditioning
        x = self.film(x, cond)

        # Cross-group attention
        groups = x.view(B, 4, self.group_dim)
        attended = self.group_attn(groups)
        attended = attended.reshape(B, self.pad_dim)

        # Second FiLM
        attended = self.film2(attended, cond)

        # Trunk
        x = self.input_proj(attended)
        x = self.blocks(x)

        # Route to correct horizon head
        all_dir = torch.zeros(B, NUM_CLASSES, device=features.device)
        all_ret = torch.zeros(B, device=features.device)
        all_conf = torch.zeros(B, device=features.device)

        for h in range(NUM_HORIZONS):
            mask = (horizon_idx == h)
            if mask.sum() > 0:
                d, r, c = self.horizon_heads[h](x[mask])
                all_dir[mask] = d
                all_ret[mask] = r
                all_conf[mask] = c

        return all_dir, all_ret, all_conf

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = DeepStockModelV7(hidden_dim=192, n_residual_blocks=6)
    n = model.count_parameters()
    print(f"DeepStock v7 (192/6): {n:,} params, ~{n*4/1e6:.1f} MB")
    print(f"Feature dim: {FEATURE_DIM} (padded to {model.pad_dim})")
    print(f"Group dim: {model.group_dim} x 4 groups")
    print(f"Horizons: {list(HORIZONS.keys())}")
    print(f"Sectors: {NUM_SECTORS}")

    # Smoke test
    B = 8
    feat = torch.randn(B, FEATURE_DIM)
    h_idx = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
    s_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    d, r, c = model(feat, h_idx, s_idx)
    print(f"Direction logits: {d.shape}")
    print(f"Return pred: {r.shape}")
    print(f"Confidence: {c.shape}")
    print(f"Sample probs: {d[0].softmax(dim=-1).detach().numpy()}")
    print(f"Sample return: {r[0].item():.4f}")
    print(f"Sample confidence: {c[0].item():.4f}")
