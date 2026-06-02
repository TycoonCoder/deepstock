"""
DeepStock v7 — Inference & Price Target Pipeline

Load a trained v7 model, fetch features for a stock,
and generate BUY/SELL/HOLD recommendations with price targets.
"""

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from model_v7 import (
    DeepStockModelV7, FEATURE_DIM, NUM_CLASSES, NUM_HORIZONS,
    HORIZON_KEYS, HORIZON_THRESHOLDS, SECTORS, HORIZONS,
)

LABEL_NAMES = ["SELL", "HOLD", "BUY"]


class DeepStockPredictorV7:
    """Load a trained v7 model and generate predictions."""
    
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        
        # Load checkpoint
        ckpt = torch.load(checkpoint_path, weights_only=False)
        config = ckpt.get("config", {})
        
        self.hidden_dim = config.get("hidden_dim", 128)
        self.n_blocks = config.get("n_residual_blocks", 4)
        self.thresholds = config.get("horizon_thresholds", HORIZON_THRESHOLDS)
        
        # Build model
        self.model = DeepStockModelV7(
            feature_dim=FEATURE_DIM,
            hidden_dim=self.hidden_dim,
            n_residual_blocks=self.n_blocks,
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()
        
        # Normalization stats
        self.feat_mean = ckpt.get("feat_mean", None)
        self.feat_std = ckpt.get("feat_std", None)
        
        # Training metrics
        self.train_composite = ckpt.get("composite", 0)
        self.train_h_dir = ckpt.get("h_dir_acc", {})
        
        P(f"Loaded v7 model from epoch {ckpt.get('epoch', '?')}")
        P(f"Training composite: {self.train_composite:.4f}")
        for k, v in self.train_h_dir.items():
            P(f"  {k}: {v:.1%}")
    
    def predict(self, features, sector_name="Unknown"):
        """
        Generate predictions for a single stock.
        
        Args:
            features: numpy array of shape (148,) or (1, 148)
            sector_name: GICS sector name string
        
        Returns:
            dict with per-horizon predictions
        """
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features).float()
        
        if features.dim() == 1:
            features = features.unsqueeze(0)
        
        # Normalize
        if self.feat_mean is not None and self.feat_std is not None:
            if isinstance(self.feat_mean, np.ndarray):
                feat_mean = torch.from_numpy(self.feat_mean).float()
                feat_std = torch.from_numpy(self.feat_std).float()
            else:
                feat_mean = self.feat_mean.float()
                feat_std = self.feat_std.float()
            features = (features - feat_mean) / (feat_std + 1e-8)
        
        # Sector index
        sector_idx = SECTORS.index(sector_name) if sector_name in SECTORS else SECTORS.index("Unknown")
        sector_idx = torch.tensor([sector_idx], dtype=torch.long)
        
        results = {}
        
        with torch.no_grad():
            for hi, h_key in enumerate(HORIZON_KEYS):
                horizon_idx = torch.tensor([hi], dtype=torch.long)
                
                dir_logits, ret_pred, conf_pred = self.model(
                    features.to(self.device),
                    horizon_idx.to(self.device),
                    sector_idx.to(self.device),
                )
                
                probs = F.softmax(dir_logits, dim=-1)
                pred_class = probs.argmax(dim=-1).item()
                pred_label = LABEL_NAMES[pred_class]
                confidence = conf_pred.item()
                
                # Sell/buy thresholds for this horizon
                sell_t, buy_t = self.thresholds.get(h_key, HORIZON_THRESHOLDS[h_key])
                
                results[h_key] = {
                    "recommendation": pred_label,
                    "confidence": confidence,
                    "return_pred": ret_pred.item(),
                    "price_change_pct": ret_pred.item() * 100,
                    "sell_threshold": sell_t * 100,
                    "buy_threshold": buy_t * 100,
                    "probabilities": {
                        "SELL": probs[0, 0].item(),
                        "HOLD": probs[0, 1].item(),
                        "BUY": probs[0, 2].item(),
                    },
                    "days": HORIZONS[h_key],
                }
        
        return results
    
    def predict_batch(self, features, sector_indices):
        """Predict for a batch of stocks at all horizons."""
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features).float()
        
        # Normalize
        if self.feat_mean is not None and self.feat_std is not None:
            if isinstance(self.feat_mean, np.ndarray):
                feat_mean = torch.from_numpy(self.feat_mean).float()
                feat_std = torch.from_numpy(self.feat_std).float()
            else:
                feat_mean = self.feat_mean.float()
                feat_std = self.feat_std.float()
            features = (features - feat_mean) / (feat_std + 1e-8)
        
        sector_idx = torch.tensor(sector_indices, dtype=torch.long)
        
        all_results = []
        with torch.no_grad():
            for hi, h_key in enumerate(HORIZON_KEYS):
                horizon_idx = torch.full((len(features),), hi, dtype=torch.long)
                
                dir_logits, ret_pred, conf_pred = self.model(
                    features.to(self.device),
                    horizon_idx.to(self.device),
                    sector_idx.to(self.device),
                )
                
                probs = F.softmax(dir_logits, dim=-1)
                pred_classes = probs.argmax(dim=-1)
                
                sell_t, buy_t = self.thresholds.get(h_key, HORIZON_THRESHOLDS[h_key])
                
                for i in range(len(features)):
                    if len(all_results) <= i:
                        all_results.append({})
                    all_results[i][h_key] = {
                        "recommendation": LABEL_NAMES[pred_classes[i].item()],
                        "confidence": conf_pred[i].item(),
                        "return_pred": ret_pred[i].item(),
                        "price_change_pct": ret_pred[i].item() * 100,
                        "probabilities": {
                            "SELL": probs[i, 0].item(),
                            "HOLD": probs[i, 1].item(),
                            "BUY": probs[i, 2].item(),
                        },
                    }
        
        return all_results
    
    def format_report(self, ticker, results, current_price=None):
        """Format predictions as a readable report."""
        lines = [f"=== DeepStock v7 Analysis: {ticker} ==="]
        
        # Overall recommendation (weighted toward 365d)
        weights = {"1d": 0.05, "5d": 0.10, "30d": 0.15, "90d": 0.20, "180d": 0.25, "365d": 0.25}
        weighted_buy = sum(weights[k] * results[k]["probabilities"]["BUY"] for k in HORIZON_KEYS)
        weighted_sell = sum(weights[k] * results[k]["probabilities"]["SELL"] for k in HORIZON_KEYS)
        
        if weighted_buy > 0.45:
            overall = "BUY"
        elif weighted_sell > 0.40:
            overall = "SELL"
        else:
            overall = "HOLD"
        
        lines.append(f"\nOverall Recommendation: {overall}")
        lines.append(f"  Weighted BUY probability: {weighted_buy:.1%}")
        lines.append(f"  Weighted SELL probability: {weighted_sell:.1%}")
        
        if current_price is not None:
            # Compute price targets
            ret_365 = results["365d"]["return_pred"]
            target_365 = current_price * (1 + ret_365)
            lines.append(f"\n  Current Price: ${current_price:.2f}")
            lines.append(f"  365-Day Target: ${target_365:.2f} ({ret_365*100:+.1f}%)")
        
        lines.append(f"\nPer-Horizon Breakdown:")
        for h_key in HORIZON_KEYS:
            r = results[h_key]
            rec = r["recommendation"]
            conf = r["confidence"]
            ret_pct = r["price_change_pct"]
            probs = r["probabilities"]
            
            if current_price is not None:
                target = current_price * (1 + r["return_pred"])
                price_str = f" → ${target:.2f}"
            else:
                price_str = ""
            
            lines.append(
                f"  {h_key:>5}: {rec} (conf={conf:.0%}, "
                f"ret={ret_pct:+.1f}%{price_str}) "
                f"[S={probs['SELL']:.0%} H={probs['HOLD']:.0%} B={probs['BUY']:.0%}]"
            )
        
        return "\n".join(lines)


def P(*a, **k):
    print(*a, **k, flush=True)


if __name__ == "__main__":
    import argparse
    pa = argparse.ArgumentParser()
    pa.add_argument("--checkpoint", default="checkpoints_v7_compact/best_model.pt")
    pa.add_argument("--data", default="data_v6_10y/training_data_500k.pt")
    pa.add_argument("--n-samples", type=int, default=100)
    a = pa.parse_args()
    
    # Test the predictor on random samples from the dataset
    predictor = DeepStockPredictorV7(a.checkpoint)
    
    # Load test data
    data = torch.load(a.data, weights_only=False)
    features = data["features"]
    sector_indices = data["sector_indices"]
    horizon_returns = data["horizon_returns"]
    
    # Pick random samples
    idx = torch.randperm(len(features))[:a.n_samples]
    
    # Test single prediction
    P("\nSingle prediction test:")
    feat = features[idx[0]].numpy()
    sec = SECTORS[sector_indices[idx[0]].item()]
    results = predictor.predict(feat, sec)
    report = predictor.format_report("TEST", results)
    P(report)
    
    # Batch prediction accuracy
    P(f"\nBatch accuracy on {a.n_samples} random samples:")
    batch_results = predictor.predict_batch(features[idx].numpy(), sector_indices[idx].numpy())
    
    correct = {k: 0 for k in HORIZON_KEYS}
    total = {k: 0 for k in HORIZON_KEYS}
    
    for i, res in enumerate(batch_results):
        for hi, h_key in enumerate(HORIZON_KEYS):
            sell_t, buy_t = HORIZON_THRESHOLDS[h_key]
            ret = horizon_returns[idx[i], hi].item()
            if ret < -sell_t:
                true_label = 0
            elif ret > buy_t:
                true_label = 2
            else:
                true_label = 1
            
            pred_label = LABEL_NAMES.index(res[h_key]["recommendation"])
            if pred_label == true_label:
                correct[h_key] += 1
            total[h_key] += 1
    
    for k in HORIZON_KEYS:
        acc = correct[k] / total[k] if total[k] > 0 else 0
        P(f"  {k}: {acc:.1%} ({correct[k]}/{total[k]})")
