"""
DeepStock v7 Training Script

Key improvements from v6:
1. Focal loss for direction heads — prevents class collapse
2. Asymmetric thresholds — wider BUY thresholds for better SELL detection
3. Horizon-aware loss weighting — longer horizons get more weight
4. Gradient accumulation — effective larger batch size on Pi
5. Cosine annealing with warm restarts
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from model_v7 import (
    DeepStockModelV7, FEATURE_DIM, NUM_CLASSES,
    HORIZON_KEYS, HORIZON_THRESHOLDS, NUM_HORIZONS,
)


def P(*a, **k):
    print(*a, **k, flush=True)


def check_memory():
    try:
        with open("/proc/meminfo") as f:
            lines = f.readlines()
        info = {}
        for line in lines:
            parts = line.split()
            info[parts[0].rstrip(":")] = int(parts[1]) // 1024
        total = info["MemTotal"]
        avail = info["MemAvailable"]
        used_pct = (1 - avail / total) * 100
        return total, avail, used_pct
    except Exception:
        return 8192, 4096, 50


class FocalLoss(nn.Module):
    """Focal Loss for classification — down-weights easy examples.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    gamma > 0 reduces the relative loss for well-classified examples,
    focusing the model on hard, misclassified examples.
    This prevents class collapse (e.g., predicting all HOLD for 30d).
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32) if not isinstance(alpha, torch.Tensor) else alpha.clone().detach().float())
        else:
            self.alpha = None
    
    def forward(self, logits, targets):
        # Apply label smoothing
        if self.label_smoothing > 0:
            num_classes = logits.size(-1)
            with torch.no_grad():
                smooth_targets = torch.zeros_like(logits)
                smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            smooth_targets = F.one_hot(targets, num_classes=logits.size(-1)).float()
        
        # Compute log probs
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # Get p_t for the true class
        p_t = (smooth_targets * probs).sum(dim=-1)
        log_p_t = (smooth_targets * log_probs).sum(dim=-1)
        
        # Focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
        else:
            alpha_t = 1.0
        
        loss = -alpha_t * focal_weight * log_p_t
        return loss.mean()


def mixup_data(features, sector_idx, labels, returns, alpha=0.2):
    """Mixup augmentation for regression targets too."""
    if alpha <= 0:
        return features, sector_idx, labels, returns
    
    lam = np.random.beta(alpha, alpha)
    batch_size = features.size(0)
    index = torch.randperm(batch_size)
    
    mixed_features = lam * features + (1 - lam) * features[index]
    mixed_returns = lam * returns + (1 - lam) * returns[index]
    # For classification labels, use lam probability of choosing original vs mixed
    # We keep both sets of labels and handle in the loss
    mixed_labels = labels  # Keep original labels (mixup handled in loss)
    mixed_labels2 = labels[index]
    lam_tensor = torch.tensor(lam, dtype=torch.float32)
    
    return mixed_features, sector_idx, (mixed_labels, mixed_labels2, lam_tensor), mixed_returns


def evaluate(model, loader, device, horizon_loss_weights=None):
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0
    n_batches = 0
    
    # Per-horizon metrics
    h_results = {k: {"correct": 0, "total": 0, "ret_ae": 0, "ret_n": 0,
                      "conf_sum": 0, "conf_n": 0,
                      "pred_sell": 0, "pred_hold": 0, "pred_buy": 0,
                      "true_sell": 0, "true_hold": 0, "true_buy": 0,
                      "confusion": {"SELL": {"SELL": 0, "HOLD": 0, "BUY": 0},
                                    "HOLD": {"SELL": 0, "HOLD": 0, "BUY": 0},
                                    "BUY":  {"SELL": 0, "HOLD": 0, "BUY": 0}},
                      "sign_match": 0, "sign_total": 0}
                 for k in HORIZON_KEYS}
    
    with torch.no_grad():
        for features, sector_idx, horizon_idx, labels, returns in loader:
            features = features.to(device)
            sector_idx = sector_idx.to(device)
            horizon_idx = horizon_idx.to(device)
            labels = labels.to(device)
            returns = returns.to(device)
            
            dir_logits, ret_pred, conf_pred = model(features, horizon_idx, sector_idx)
            dir_probs = F.softmax(dir_logits, dim=-1)
            preds = dir_probs.argmax(dim=-1)
            
            # Per-horizon stats
            for hi, h_key in enumerate(HORIZON_KEYS):
                mask = (horizon_idx == hi)
                if mask.sum() == 0:
                    continue
                h_pred = preds[mask]
                h_label = labels[mask]
                h_ret_pred = ret_pred[mask]
                h_ret_true = returns[mask]
                h_conf = conf_pred[mask]
                
                r = h_results[h_key]
                r["correct"] += (h_pred == h_label).sum().item()
                r["total"] += mask.sum().item()
                r["ret_ae"] += (h_ret_pred - h_ret_true).abs().sum().item()
                r["ret_n"] += mask.sum().item()
                r["conf_sum"] += h_conf.sum().item()
                r["conf_n"] += mask.sum().item()
                
                # Prediction distribution
                r["pred_sell"] += (h_pred == 0).sum().item()
                r["pred_hold"] += (h_pred == 1).sum().item()
                r["pred_buy"] += (h_pred == 2).sum().item()
                r["true_sell"] += (h_label == 0).sum().item()
                r["true_hold"] += (h_label == 1).sum().item()
                r["true_buy"] += (h_label == 2).sum().item()
                
                # Sign match (both predict same direction)
                h_sign_pred = torch.sign(h_ret_pred)
                h_sign_true = torch.sign(h_ret_true)
                r["sign_match"] += (h_sign_pred == h_sign_true).sum().item()
                r["sign_total"] += mask.sum().item()
                
                # Confusion matrix
                label_names = ["SELL", "HOLD", "BUY"]
                for pi, pl in enumerate(label_names):
                    for li, ll in enumerate(label_names):
                        r["confusion"][ll][pl] += ((h_pred == pi) & (h_label == li)).sum().item()
    
    # Compute final metrics
    for h_key in HORIZON_KEYS:
        r = h_results[h_key]
        n = r["total"]
        if n > 0:
            r["dir_acc"] = r["correct"] / n
            r["ret_mae"] = r["ret_ae"] / n
            r["conf"] = r["conf_sum"] / n
            r["sign_match"] = r["sign_match"] / r["sign_total"]
            r["pred_dist"] = (r["pred_sell"]/n, r["pred_hold"]/n, r["pred_buy"]/n)
            # Normalize confusion
            for ll in ["SELL", "HOLD", "BUY"]:
                total_true = r["true_sell"] if ll == "SELL" else (r["true_hold"] if ll == "HOLD" else r["true_buy"])
                if total_true > 0:
                    for pl in ["SELL", "HOLD", "BUY"]:
                        r["confusion"][ll][pl] /= total_true
        else:
            r["dir_acc"] = 0
            r["ret_mae"] = 1
            r["conf"] = 0
            r["sign_match"] = 0
            r["pred_dist"] = (0, 1, 0)
    
    # Composite score: average directional accuracy across horizons,
    # weighted toward longer horizons
    weights = [0.05, 0.05, 0.10, 0.20, 0.25, 0.35]  # 365d gets 35%
    composite = sum(w * h_results[k]["dir_acc"] for w, k in zip(weights, HORIZON_KEYS))
    dir_acc = sum(h_results[k]["dir_acc"] for k in HORIZON_KEYS) / NUM_HORIZONS
    ret_mae = sum(h_results[k]["ret_mae"] for k in HORIZON_KEYS) / NUM_HORIZONS
    
    return composite, dir_acc, ret_mae, h_results


def train(
    data_path="data_v6_10y/training_data_500k.pt",
    output_dir="checkpoints_v7",
    epochs=100,
    batch_size=256,
    lr=3e-4,
    weight_decay=0.05,
    dropout=0.15,
    label_smoothing=0.1,
    patience=20,
    hidden_dim=128,
    n_residual_blocks=2,
    samples_per_horizon=80000,
    eval_every=2,
    mixup_alpha=0.2,
    focal_gamma=2.0,
    return_loss_weight=0.5,
    confidence_loss_weight=0.1,
    swa_start=80,
    swa_freq=5,
    swa_lr=5e-5,
    grad_accum_steps=2,  # Effective batch = batch_size * grad_accum_steps
):
    import sys; sys.stdout.reconfigure(line_buffering=True)
    P("=" * 70)
    P("DeepStock v7 — Focal Loss + Asymmetric Threshold Training")
    P("=" * 70)
    
    # Lower process priority for Pi safety
    try:
        os.nice(5)
        P("Process priority lowered (nice +5)")
    except Exception:
        pass
    
    device = torch.device("cpu")
    
    # Memory check
    total_mb, avail_mb, used_pct = check_memory()
    P(f"\nMemory: {total_mb}MB total, {avail_mb}MB available ({used_pct:.0f}% used)")
    if avail_mb < 2048:
        P("WARNING: Low memory! Reducing batch size...")
        batch_size = min(batch_size, 128)
    
    # Load data
    P(f"\nLoading data from {data_path}...")
    t_load = time.time()
    feat_mean = None
    feat_std = None
    if data_path.endswith(".npz"):
        npz = np.load(data_path, allow_pickle=True)
        features = torch.from_numpy(npz["features"]).float()
        sector_indices = torch.from_numpy(npz["sector_indices"]).long()
        horizon_returns = torch.from_numpy(npz["horizon_returns"]).float()
    else:
        data = torch.load(data_path, weights_only=False)
        features = data["features"].float()
        sector_indices = data["sector_indices"].long()
        horizon_returns = data["horizon_returns"].float()
        feat_mean = data.get("feat_mean", None)
        feat_std = data.get("feat_std", None)
    n_samples = len(features)
    P(f" Loaded {n_samples:,} samples in {time.time()-t_load:.1f}s")
    P(f" Feature dim: {features.shape[1]}")
    
    # Relabel with v7 asymmetric thresholds
    P("\nRelabeling with v7 asymmetric thresholds...")
    horizon_labels = torch.zeros(n_samples, NUM_HORIZONS, dtype=torch.long)
    for hi, h_key in enumerate(HORIZON_KEYS):
        sell_t, buy_t = HORIZON_THRESHOLDS[h_key]
        rets = horizon_returns[:, hi]
        lab = torch.ones(n_samples, dtype=torch.long)  # Default HOLD=1
        lab[rets < -sell_t] = 0  # SELL
        lab[rets > buy_t] = 2    # BUY
        horizon_labels[:, hi] = lab
        
        n_sell = (lab == 0).sum().item()
        n_hold = (lab == 1).sum().item()
        n_buy = (lab == 2).sum().item()
        P(f"  {h_key}: SELL={n_sell:,} ({n_sell/n_samples:.1%}) "
          f"HOLD={n_hold:,} ({n_hold/n_samples:.1%}) "
          f"BUY={n_buy:,} ({n_buy/n_samples:.1%})")
    
    # Create per-horizon datasets and subsample
    P(f"\nSubsampling {samples_per_horizon:,} samples per horizon...")
    all_features, all_sectors, all_horizon_idx, all_labels, all_returns = [], [], [], [], []
    
    for hi, h_key in enumerate(HORIZON_KEYS):
        h_feat = features
        h_sec = sector_indices
        h_ret = horizon_returns[:, hi]
        h_lab = horizon_labels[:, hi]
        h_idx = torch.full((n_samples,), hi, dtype=torch.long)
        
        # Subsample if needed
        if samples_per_horizon > 0 and len(h_feat) > samples_per_horizon:
            idx = torch.randperm(len(h_feat))[:samples_per_horizon]
            h_feat = h_feat[idx]
            h_sec = h_sec[idx]
            h_ret = h_ret[idx]
            h_lab = h_lab[idx]
            h_idx = h_idx[idx]
        
        all_features.append(h_feat)
        all_sectors.append(h_sec)
        all_horizon_idx.append(h_idx)
        all_labels.append(h_lab)
        all_returns.append(h_ret)
    
    features = torch.cat(all_features)
    sector_indices = torch.cat(all_sectors)
    horizon_idx = torch.cat(all_horizon_idx)
    labels = torch.cat(all_labels)
    returns = torch.cat(all_returns)
    n_total = len(features)
    P(f" Total: {n_total:,} samples")
    
    # Train/val/test split (70/15/15)
    perm = torch.randperm(n_total)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    
    P(f"\n Train: {len(train_idx):,} Val: {len(val_idx):,} Test: {len(test_idx):,}")
    
    # Create datasets
    train_ds = TensorDataset(features[train_idx], sector_indices[train_idx],
                             horizon_idx[train_idx], labels[train_idx], returns[train_idx])
    val_ds = TensorDataset(features[val_idx], sector_indices[val_idx],
                           horizon_idx[val_idx], labels[val_idx], returns[val_idx])
    test_ds = TensorDataset(features[test_idx], sector_indices[test_idx],
                            horizon_idx[test_idx], labels[test_idx], returns[test_idx])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)
    
    # Build model
    model = DeepStockModelV7(
        feature_dim=FEATURE_DIM,
        hidden_dim=hidden_dim,
        n_residual_blocks=n_residual_blocks,
        dropout=dropout,
    )
    n_params = model.count_parameters()
    data_ratio = n_total / n_params
    P(f"\n Model: {n_params:,} params, ~{n_params*4/1e6:.1f} MB")
    P(f" Data-to-param ratio: {data_ratio:.1f}:1")
    
    # Per-horizon class weights (inverse frequency)
    P("\nComputing class weights per horizon...")
    focal_losses = {}
    for hi, h_key in enumerate(HORIZON_KEYS):
        mask = (horizon_idx == hi)
        h_lab = labels[mask]
        counts = torch.bincount(h_lab, minlength=3).float()
        weights = 1.0 / (counts + 1)  # Inverse frequency
        weights = weights / weights.sum() * 3  # Normalize to sum=3
        
        focal_losses[h_key] = FocalLoss(
            alpha=weights, gamma=focal_gamma, label_smoothing=label_smoothing
        ).to(device)
        P(f"  {h_key} weights: SELL={weights[0]:.2f} HOLD={weights[1]:.2f} BUY={weights[2]:.2f}")
    
    # Return magnitude loss
    return_criterion = nn.HuberLoss(delta=0.1)
    
    # Confidence loss: MSE toward correctness
    def confidence_loss(conf_pred, correct):
        """Train confidence to predict whether direction was correct."""
        return F.mse_loss(conf_pred, correct.float())
    
    # Optimizer with cosine annealing + warm restarts
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Horizon loss weights (emphasize longer horizons for composite score)
    horizon_weights = {
        "1d": 0.10, "5d": 0.10, "30d": 0.15,
        "90d": 0.20, "180d": 0.20, "365d": 0.25,
    }
    P(f"\nHorizon loss weights: {horizon_weights}")
    
    # SWA setup
    if swa_start > 0:
        from torch.optim.swa_utils import AveragedModel, SWALR
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=swa_lr)
        P(f"\nSWA enabled: starts at epoch {swa_start}, freq={swa_freq}")
    else:
        swa_model = None
    
    # Training loop
    P(f"\nTraining (eval every {eval_every} epochs, patience={patience})...")
    P(f"Effective batch size: {batch_size * grad_accum_steps} (accum={grad_accum_steps})")
    P("-" * 120)
    P(f" {'Ep':>3} {'Loss':>8} {'1d':>4} {'5d':>4} {'30d':>4} {'90d':>4} "
      f"{'180d':>4} {'365d':>4} {'DirAcc':>7} {'RetMAE':>7} {'Conf':>5} {'LR':>10} {'Mem':>6}")
    P("-" * 120)
    
    best_composite = 0
    no_improve = 0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
        optimizer.zero_grad()
        
        for batch_idx, (feat, sec, h_idx, lab, ret) in enumerate(train_loader):
            feat = feat.to(device)
            sec = sec.to(device)
            h_idx = h_idx.to(device)
            lab = lab.to(device)
            ret = ret.to(device)
            
            # Mixup
            if mixup_alpha > 0:
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                perm = torch.randperm(feat.size(0))
                feat = lam * feat + (1 - lam) * feat[perm]
                ret_mix = lam * ret + (1 - lam) * ret[perm]
            else:
                ret_mix = ret
                lam = 1.0
            
            # Forward
            dir_logits, ret_pred, conf_pred = model(feat, h_idx, sec)
            
            # Per-horizon focal loss
            dir_loss = torch.tensor(0.0, device=device)
            for hi, h_key in enumerate(HORIZON_KEYS):
                mask = (h_idx == hi)
                if mask.sum() > 0:
                    h_loss = focal_losses[h_key](dir_logits[mask], lab[mask])
                    dir_loss += horizon_weights[h_key] * h_loss
            
            # Return magnitude loss
            ret_loss = return_criterion(ret_pred, ret_mix)
            
            # Confidence loss
            with torch.no_grad():
                correct = (dir_logits.argmax(dim=-1) == lab).float()
            conf_loss = confidence_loss(conf_pred, correct)
            
            # Total loss
            loss = (dir_loss 
                    + return_loss_weight * ret_loss 
                    + confidence_loss_weight * conf_loss)
            
            # Gradient accumulation
            (loss / grad_accum_steps).backward()
            
            if (batch_idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        # Step scheduler
        if swa_model is not None and epoch >= swa_start and (epoch - swa_start) % swa_freq == 0:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()
        
        # Evaluate
        if (epoch + 1) % eval_every == 0:
            val_composite, val_dir_acc, val_ret_mae, val_results = evaluate(
                model, val_loader, device, horizon_weights
            )
            
            # Per-horizon accuracy
            h_acc = {k: f"{val_results[k]['dir_acc']:.0%}" for k in HORIZON_KEYS}
            
            # Check for class collapse (any horizon at 0% means all one class)
            collapsed = any(val_results[k]['dir_acc'] < 0.01 for k in HORIZON_KEYS)
            
            P(f" {epoch+1:>3} {epoch_loss/n_batches:>8.4f} "
              f"{h_acc['1d']:>4} {h_acc['5d']:>4} {h_acc['30d']:>4} "
              f"{h_acc['90d']:>4} {h_acc['180d']:>4} {h_acc['365d']:>4} "
              f"{val_dir_acc:>7.1%} {val_ret_mae:>7.4f} "
              f"{sum(val_results[k]['conf'] for k in HORIZON_KEYS)/NUM_HORIZONS:>5.1%} "
              f"{optimizer.param_groups[0]['lr']:>10.2e} "
              f"{check_memory()[1]:>5}M"
              f"{' **COLLAPSED**' if collapsed else ''}")
            
            if val_composite > best_composite:
                best_composite = val_composite
                no_improve = 0
                os.makedirs(output_dir, exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(),
                    "feat_mean": feat_mean,
                    "feat_std": feat_std,
                    "epoch": epoch + 1,
                    "val_dir_acc": val_dir_acc,
                    "val_ret_mae": val_ret_mae,
                    "composite": val_composite,
                    "h_dir_acc": {k: val_results[k]["dir_acc"] for k in HORIZON_KEYS},
                    "h_ret_mae": {k: val_results[k]["ret_mae"] for k in HORIZON_KEYS},
                    "config": {
                        "feature_dim": FEATURE_DIM,
                        "hidden_dim": hidden_dim,
                        "n_residual_blocks": n_residual_blocks,
                        "dropout": dropout,
                        "focal_gamma": focal_gamma,
                        "model_version": "v7",
                        "horizon_thresholds": HORIZON_THRESHOLDS,
                    },
                }, os.path.join(output_dir, "best_model.pt"))
                P(f"  → New best: composite={val_composite:.4f}")
            else:
                no_improve += 1
                if no_improve >= patience:
                    P(f"\nEarly stopping: no improvement for {patience} evals")
                    break
    
    # SWA evaluation
    if swa_model is not None and epoch >= swa_start:
        P("\nEvaluating SWA model...")
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        swa_comp, swa_dir, swa_mae, swa_results = evaluate(
            swa_model, val_loader, device, horizon_weights
        )
        if swa_comp > best_composite:
            P("SWA model is better! Saving as best_swa.pt")
            torch.save({
                "model_state": swa_model.module.state_dict(),
                "feat_mean": feat_mean,
                "feat_std": feat_std,
                "epoch": epochs,
                "val_dir_acc": swa_dir,
                "val_ret_mae": swa_mae,
                "composite": swa_comp,
                "h_dir_acc": {k: swa_results[k]["dir_acc"] for k in HORIZON_KEYS},
                "h_ret_mae": {k: swa_results[k]["ret_mae"] for k in HORIZON_KEYS},
                "config": {
                    "feature_dim": FEATURE_DIM,
                    "hidden_dim": hidden_dim,
                    "n_residual_blocks": n_residual_blocks,
                    "dropout": dropout,
                    "focal_gamma": focal_gamma,
                    "model_version": "v7",
                    "horizon_thresholds": HORIZON_THRESHOLDS,
                },
            }, os.path.join(output_dir, "best_swa.pt"))
    
    # Final test evaluation
    P("\n" + "=" * 70)
    P("FINAL TEST EVALUATION")
    P("=" * 70)
    
    # Load best model
    best_path = os.path.join(output_dir, "best_model.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        P(f"Loaded best model from epoch {ckpt['epoch']}")
    
    test_composite, test_dir_acc, test_ret_mae, test_results = evaluate(
        model, test_loader, device, horizon_weights
    )
    
    P(f"\nOverall: DirAcc={test_dir_acc:.1%} RetMAE={test_ret_mae:.4f} Composite={test_composite:.4f}")
    P(f"\nPer-horizon results:")
    for h_key in HORIZON_KEYS:
        r = test_results[h_key]
        P(f"\n  {h_key}:")
        P(f"   Directional: {r['dir_acc']:.1%}")
        P(f"   Return MAE: {r['ret_mae']:.4f}")
        P(f"   Sign Match: {r['sign_match']:.1%}")
        P(f"   Avg Confidence: {r['conf']:.1%}")
        P(f"   Pred Dist: SELL={r['pred_dist'][0]:.0%} HOLD={r['pred_dist'][1]:.0%} BUY={r['pred_dist'][2]:.0%}")
        P(f"   Confusion:")
        for tn in ["SELL", "HOLD", "BUY"]:
            if tn in r["confusion"]:
                c = r["confusion"][tn]
                P(f"    True {tn}: SELL={c['SELL']:.0%} | HOLD={c['HOLD']:.0%} | BUY={c['BUY']:.0%}")
    
    # Save final model + log
    torch.save({
        "model_state": model.state_dict(),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "epoch": epoch + 1,
        "val_dir_acc": test_dir_acc,
        "val_ret_mae": test_ret_mae,
        "composite": test_composite,
        "h_dir_acc": {k: test_results[k]["dir_acc"] for k in HORIZON_KEYS},
        "h_ret_mae": {k: test_results[k]["ret_mae"] for k in HORIZON_KEYS},
        "config": {
            "feature_dim": FEATURE_DIM,
            "hidden_dim": hidden_dim,
            "n_residual_blocks": n_residual_blocks,
            "dropout": dropout,
            "focal_gamma": focal_gamma,
            "model_version": "v7",
            "horizon_thresholds": HORIZON_THRESHOLDS,
        },
    }, os.path.join(output_dir, "final_model.pt"))
    
    P(f"\nTraining complete. Best composite: {best_composite:.4f}")
    P(f"Test composite: {test_composite:.4f}")
    P(f"Models saved to: {output_dir}/")


if __name__ == "__main__":
    import argparse, sys
    sys.stdout.reconfigure(line_buffering=True)
    P("Starting DeepStock v7 training...")
    pa = argparse.ArgumentParser()
    pa.add_argument("--data", default="data_v6_10y/training_data_500k.pt")
    pa.add_argument("--output-dir", default="checkpoints_v7")
    pa.add_argument("--epochs", type=int, default=100)
    pa.add_argument("--batch-size", type=int, default=256)
    pa.add_argument("--lr", type=float, default=3e-4)
    pa.add_argument("--hidden-dim", type=int, default=128)
    pa.add_argument("--n-blocks", type=int, default=2)
    pa.add_argument("--patience", type=int, default=20)
    pa.add_argument("--label-smoothing", type=float, default=0.1)
    pa.add_argument("--eval-every", type=int, default=2)
    pa.add_argument("--samples-per-horizon", type=int, default=80000)
    pa.add_argument("--mixup-alpha", type=float, default=0.2)
    pa.add_argument("--focal-gamma", type=float, default=2.0)
    pa.add_argument("--return-loss-weight", type=float, default=0.5)
    pa.add_argument("--confidence-loss-weight", type=float, default=0.1)
    pa.add_argument("--swa-start", type=int, default=80)
    pa.add_argument("--grad-accum", type=int, default=2)
    a = pa.parse_args()
    
    train(
        data_path=a.data, output_dir=a.output_dir, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, hidden_dim=a.hidden_dim,
        n_residual_blocks=a.n_blocks, patience=a.patience,
        label_smoothing=a.label_smoothing, eval_every=a.eval_every,
        samples_per_horizon=a.samples_per_horizon,
        mixup_alpha=a.mixup_alpha, focal_gamma=a.focal_gamma,
        return_loss_weight=a.return_loss_weight,
        confidence_loss_weight=a.confidence_loss_weight,
        swa_start=a.swa_start, grad_accum_steps=a.grad_accum,
    )
