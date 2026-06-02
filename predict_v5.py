"""
DeepStock v5 — Inference Engine

Load trained v5 model, fetch live data, predict with any horizon.
Uses per-horizon classification heads for specialized predictions.
Includes temperature scaling for calibrated confidence.
"""

import torch
import torch.nn.functional as F
import numpy as np

from model_v5 import DeepStockModel, HORIZONS, HORIZON_KEYS, HORIZON_THRESHOLDS, NUM_CLASSES, SECTORS
from feature_engineer import compute_features, FEATURE_DIM, SECTOR_MAP, UNKNOWN_SECTOR_IDX
from data_fetcher import fetch_stock_data

CLASS_NAMES = ["SELL", "HOLD", "BUY"]
CLASS_EMOJI = {"SELL": "🔻", "HOLD": "➖", "BUY": "🔺"}

# Temperature scaling per horizon — longer horizons need less scaling
# because they have stronger signal and less noise
TEMPERATURE = {
    "1d": 3.0,   # Very uncertain at 1 day
    "5d": 2.5,   # Still noisy
    "30d": 2.0,  # Moderate signal
    "60d": 2.0,  # Good signal but still overconfident
    "90d": 2.0,  # Good signal but still overconfident
}


class DeepStockPredictor:
    """Neural multi-horizon stock predictor (v5 architecture)."""

    def __init__(self, checkpoint_path="checkpoints_v5/best_model.pt", device="cpu"):
        self.device = torch.device(device)
        self.checkpoint = torch.load(checkpoint_path, weights_only=False)
        self.config = self.checkpoint.get("config", {})

        # Build model with v5 architecture
        self.model = DeepStockModel(
            feature_dim=self.config.get("feature_dim", FEATURE_DIM),
 hidden_dim=self.config.get("hidden_dim", 384),
 n_residual_blocks=self.config.get("n_residual_blocks", 4),
            dropout=self.config.get("dropout", 0.1),  # lower dropout at inference
        ).to(self.device)

        self.model.load_state_dict(self.checkpoint["model_state"])
        self.model.eval()

        # Feature normalization stats
        self.feat_mean = self.checkpoint.get("feat_mean")
        self.feat_std = self.checkpoint.get("feat_std")
        if self.feat_std is not None:
            self.feat_std = self.feat_std.clone()
            self.feat_std[self.feat_std < 1e-6] = 1.0

        self.epoch = self.checkpoint.get("epoch", "?")
        self.val_acc = self.checkpoint.get("val_acc", 0)
        self.val_dir_acc = self.checkpoint.get("val_dir_acc", 0)

    def predict(self, ticker, horizon="30d"):
        """
        Predict stock direction for a given ticker and time horizon.

        Args:
            ticker: Stock symbol (e.g. "AAPL")
            horizon: One of "1d", "5d", "30d", "60d", "90d"

        Returns:
            dict with verdict, confidence, probabilities, sector, etc.
        """
        if horizon not in HORIZONS:
            raise ValueError(f"Invalid horizon '{horizon}'. Choose from: {list(HORIZONS.keys())}")

        # Fetch data
        data = fetch_stock_data(ticker, period="1y", spy_period="1y")

        # Compute features
        features, sector_idx = compute_features(data)

        if features is None:
            return {
                "ticker": ticker,
                "horizon": horizon,
                "verdict": "HOLD",
                "confidence": 0.0,
                "probabilities": {"SELL": 0.33, "HOLD": 0.34, "BUY": 0.33},
                "predicted_return": 0.0,
                "sector": data.get("sector", "Unknown"),
                "method": "heuristic_fallback",
                "error": "Insufficient data for feature computation",
            }

        # Normalize features
        if self.feat_mean is not None and self.feat_std is not None:
            features = (features - self.feat_mean.numpy()) / self.feat_std.numpy()
            features = np.clip(features, -5.0, 5.0)

        # Prepare tensors
        feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
        h_idx = torch.tensor([HORIZON_KEYS.index(horizon)], dtype=torch.long).to(self.device)
        s_idx = torch.tensor([sector_idx], dtype=torch.long).to(self.device)

        # Run model with temperature scaling
        with torch.no_grad():
            cls_logits = self.model(feat_tensor, h_idx, s_idx)
            temp = TEMPERATURE.get(horizon, 2.0)
            scaled_logits = cls_logits.squeeze() / temp
            probs = F.softmax(scaled_logits, dim=-1)

        probs_np = probs.cpu().numpy()
        pred_class = int(probs_np.argmax())

        # Build result
        sell_thresh, buy_thresh = HORIZON_THRESHOLDS[horizon]
        verdict = CLASS_NAMES[pred_class]

        # Estimated return from probability distribution
        p_buy = float(probs_np[2])
        p_sell = float(probs_np[0])
        p_hold = float(probs_np[1])
        estimated_return = (p_buy * buy_thresh - p_sell * sell_thresh) * 0.5

        result = {
            "ticker": ticker,
            "horizon": horizon,
            "horizon_days": HORIZONS[horizon],
            "verdict": verdict,
            "confidence": float(probs_np[pred_class]),
            "probabilities": {
                "SELL": float(probs_np[0]),
                "HOLD": float(probs_np[1]),
                "BUY": float(probs_np[2]),
            },
            "predicted_return": estimated_return,
            "predicted_return_pct": f"{estimated_return * 100:.1f}%",
            "sector": data.get("sector", "Unknown"),
            "industry": data.get("industry", "Unknown"),
            "threshold_info": {
                "sell_threshold": f"-{sell_thresh*100:.1f}%",
                "buy_threshold": f"+{buy_thresh*100:.1f}%",
            },
            "temperature": temp,
            "method": "neural_v5",
            "model_epoch": self.epoch,
            "model_val_acc": f"{self.val_acc:.1%}" if isinstance(self.val_acc, float) else "N/A",
            "model_val_dir_acc": f"{self.val_dir_acc:.1%}" if isinstance(self.val_dir_acc, float) else "N/A",
            "current_price": self._get_current_price(data),
        }

        return result

    def predict_multi_horizon(self, ticker):
        """Predict for ALL horizons at once."""
        results = {}
        for horizon in HORIZON_KEYS:
            results[horizon] = self.predict(ticker, horizon=horizon)
        return results

    def _get_current_price(self, data):
        history = data.get("history")
        if history is not None and len(history) > 0:
            return float(history['Close'].iloc[-1])
        return None
