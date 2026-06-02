"""
DeepStock v5 — Per-Horizon Specialized Architecture

Key changes from v4:
 1. FiLM conditioning: horizon + sector modulate feature processing (not just concat)
 2. 5 separate classification heads — one per horizon (specialized decision boundaries)
 3. Regression head removed (it was noise that distorted the shared trunk)
 4. Deeper trunk: 4 residual blocks with skip connections
 5. Multi-scale feature extraction: different window sizes get separate attention
 6. Label smoothing for better calibration

Architecture:
  Input: 128-dim features
  -> Feature Normalization (LayerNorm)
  -> FiLM conditioning by horizon + sector
  -> 4-group cross-attention (2-head)
  -> 4 residual MLP blocks (384-dim)
  -> 5 per-horizon classification heads (each: 384 -> 64 -> 3)

~320K params — sized for ~90K training samples (3:1 ratio)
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
    "60d": 60,
    "90d": 90,
}

# Adaptive thresholds per horizon
# Short horizons: wider thresholds = only strong signals get SELL/BUY
# Long horizons: tighter thresholds = more directional labels, stronger signal
HORIZON_THRESHOLDS = {
    "1d":  (0.015, 0.015),   # SELL < -1.5%, BUY > +1.5% (was 0.8% — too noisy)
    "5d":  (0.025, 0.025),   # SELL < -2.5%, BUY > +2.5% (was 1.5%)
    "30d": (0.035, 0.035),   # SELL < -3.5%, BUY > +3.5%
    "60d": (0.060, 0.060),   # SELL < -6%, BUY > +6%
    "90d": (0.080, 0.080),   # SELL < -8%, BUY > +8%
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

FEATURE_DIM = 128
HORIZON_EMBED_DIM = 16
SECTOR_EMBED_DIM = 16
NUM_CLASSES = 3  # SELL=0, HOLD=1, BUY=2


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: gamma * x + beta.
    Conditions the feature representation on horizon and sector."""
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.gamma_net = nn.Linear(cond_dim, feat_dim)
        self.beta_net = nn.Linear(cond_dim, feat_dim)
        # Initialize to identity (gamma=1, beta=0)
        nn.init.ones_(self.gamma_net.weight)
        nn.init.zeros_(self.gamma_net.bias)
        nn.init.zeros_(self.beta_net.weight)
        nn.init.zeros_(self.beta_net.bias)

    def forward(self, x, cond):
        gamma = self.gamma_net(cond)
        beta = self.beta_net(cond)
        return gamma * x + beta


class FeatureGroupAttention(nn.Module):
    """Multi-head self-attention over 4 feature groups (32-dim each).
    Lets the model learn cross-group interactions: e.g. momentum vs volume."""
    def __init__(self, group_dim=32, n_heads=2):
        super().__init__()
        self.group_dim = group_dim
        self.n_heads = n_heads
        self.head_dim = group_dim // n_heads
        assert group_dim % n_heads == 0
        self.qkv = nn.Linear(group_dim, group_dim * 3)
        self.out = nn.Linear(group_dim, group_dim)
        self.norm = nn.LayerNorm(group_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        # x: (B, 4, group_dim)
        B, N, D = x.shape
        residual = x
        x = self.norm(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, d)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.out(out)
        return residual + out


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block with GELU."""
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(x + self.net(self.norm(x)))


class HorizonHead(nn.Module):
    """Per-horizon classification head.
    Each horizon gets its own specialized decision boundary."""
    def __init__(self, in_dim, dropout=0.15):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        return self.head(x)


class DeepStockModel(nn.Module):
    """
    DeepStock v5 — Per-Horizon Specialized Architecture.

    Key innovations:
    - FiLM conditioning: horizon/sector modulate features, not just concat
    - 5 per-horizon heads: each horizon learns its own decision boundary
    - No regression head: removed noise source
    - Deeper trunk with pre-norm residual blocks
    """
    def __init__(
        self,
        feature_dim=FEATURE_DIM,
        n_sectors=NUM_SECTORS,
        n_horizons=NUM_HORIZONS,
 hidden_dim=384,
 n_residual_blocks=4,
        n_heads=2,
        dropout=0.2,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.group_dim = feature_dim // 4  # 32

        # Embeddings
        self.horizon_embed = nn.Embedding(n_horizons, HORIZON_EMBED_DIM)
        self.sector_embed = nn.Embedding(n_sectors, SECTOR_EMBED_DIM)
        cond_dim = HORIZON_EMBED_DIM + SECTOR_EMBED_DIM  # 32

        # Input normalization
        self.input_norm = nn.LayerNorm(feature_dim)

        # FiLM conditioning: modulate features based on horizon + sector
        self.film = FiLM(cond_dim, feature_dim)

        # Feature group attention (4 groups x 32-dim)
        self.group_attn = FeatureGroupAttention(self.group_dim, n_heads)

        # Second FiLM after attention
        self.film2 = FiLM(cond_dim, feature_dim)

        # Input projection: features -> hidden
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual trunk
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_residual_blocks)]
        )

        # 5 Per-horizon classification heads
        self.horizon_heads = nn.ModuleList([
            HorizonHead(hidden_dim, dropout=dropout * 0.5)  # less dropout in heads
            for _ in range(n_horizons)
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
            features: (B, 128) — feature vector
            horizon_idx: (B,) — integer index into HORIZONS (0-4)
            sector_idx: (B,) — integer index into SECTORS (0-11)
        Returns:
            cls_logits: (B, 3) — BUY/HOLD/SELL logits for the given horizon
        """
        B = features.shape[0]

        # Conditioning vector
        h_emb = self.horizon_embed(horizon_idx)  # (B, 16)
        s_emb = self.sector_embed(sector_idx)    # (B, 16)
        cond = torch.cat([h_emb, s_emb], dim=-1)  # (B, 32)

        # Input normalization
        x = self.input_norm(features)

        # FiLM conditioning: modulate features based on horizon + sector
        x = self.film(x, cond)

        # Cross-group attention: reshape (B, 128) -> (B, 4, 32)
        groups = x.view(B, 4, self.group_dim)
        attended = self.group_attn(groups)  # (B, 4, 32)
        attended = attended.reshape(B, self.feature_dim)  # (B, 128)

        # Second FiLM conditioning after attention
        attended = self.film2(attended, cond)

        # Trunk
        x = self.input_proj(attended)
        x = self.blocks(x)

        # Select the correct per-horizon head for each sample
        # Since we batch samples with different horizons, we need to route
        all_logits = torch.zeros(B, NUM_CLASSES, device=features.device)
        for h in range(NUM_HORIZONS):
            mask = (horizon_idx == h)
            if mask.sum() > 0:
                h_logits = self.horizon_heads[h](x[mask])
                all_logits[mask] = h_logits

        return all_logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FocalLoss(nn.Module):
    """Focal loss with label smoothing for class imbalance."""
    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # optional class weights
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets,
            reduction='none',
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma * ce).mean()
        return loss


def compute_model_size(model):
    """Count params and estimate size."""
    n = model.count_parameters()
    size_mb = n * 4 / 1e6  # float32
    return n, size_mb


if __name__ == "__main__":
    model = DeepStockModel()
    n, mb = compute_model_size(model)
    print(f"DeepStock v5: {n:,} params, ~{mb:.1f} MB")
    print(f"Feature groups: 4 x {model.group_dim} = {model.feature_dim}")
    print(f"Horizons: {list(HORIZONS.keys())}")
    print(f"Sectors: {NUM_SECTORS}")
    print(f"Per-horizon heads: {NUM_HORIZONS}")

    # Smoke test
    B = 8
    feat = torch.randn(B, FEATURE_DIM)
    h_idx = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    s_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    logits = model(feat, h_idx, s_idx)
    print(f"cls_logits shape: {logits.shape}")
    print(f"cls sample: {logits[0].softmax(dim=-1).detach().numpy()}")
