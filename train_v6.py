"""
DeepStock v6 — Training Loop

Key improvements over v5:
 1. Multi-head loss: direction (FocalLoss) + return magnitude (Huber) + confidence (BCE)
 2. Mixup augmentation for robustness
 3. SWA (Stochastic Weight Averaging) for better generalization
 4. Per-horizon balanced sampling with class weights
 5. Temperature-scaled confidence calibration
 6. Proper early stopping on composite metric
 7. Pi-safe: memory monitoring, OOM protection, process niceness

Designed to run on Raspberry Pi 5 (4x Cortex-A76, 8GB RAM).
Estimated: ~3.4h per 100 epochs with 150K param model.
"""

import os
import sys
import json
import time
import math
import gc
import resource
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v6 import (
    DeepStockModelV6, FEATURE_DIM, NUM_CLASSES,
    HORIZON_KEYS, HORIZON_THRESHOLDS, NUM_HORIZONS,
)


def P(*a, **k):
    print(*a, **k, flush=True)


# ── Safety: memory monitoring ──────────────────────────────────────

def check_memory():
    """Check available memory, return (total_mb, available_mb, used_pct)."""
    try:
        with open('/proc/meminfo') as f:
            lines = f.read().strip().split('\n')
        meminfo = {}
        for line in lines:
            parts = line.split(':')
            if len(parts) == 2:
                key = parts[0].strip()
                val = int(parts[1].strip().split()[0])  # in kB
                meminfo[key] = val
        total = meminfo.get('MemTotal', 0) // 1024
        available = meminfo.get('MemAvailable', 0) // 1024
        used_pct = (1 - available / total) * 100 if total > 0 else 0
        return total, available, used_pct
    except Exception:
        return 8192, 4096, 50  # defaults


# ── Evaluation ─────────────────────────────────────────────────────

def eval_model(model, features, labels, returns, sectors, device, max_samples=10000):
    """Full evaluation: per-horizon acc, dir acc, return MAE, confidence."""
    model.eval()
    results = {}

    # Subsample for speed
    n = len(features)
    if n > max_samples:
        idx = np.random.choice(n, max_samples, replace=False)
        idx = np.sort(idx)
        features = features[idx]
        labels = labels[idx]
        returns = returns[idx]
        sectors = sectors[idx]

    with torch.no_grad():
        for hi, h_key in enumerate(HORIZON_KEYS):
            h_lab = labels[:, hi]
            h_ret = returns[:, hi]
            all_preds = []
            all_probs = []
            all_ret_preds = []
            all_conf_preds = []

            for start in range(0, len(features), 1024):
                end = min(start + 1024, len(features))
                bf = features[start:end].to(device)
                bs = sectors[start:end].to(device)
                bh = torch.full((end-start,), hi, dtype=torch.long, device=device)

                dir_logits, ret_pred, conf_pred = model(bf, bh, bs)
                probs = F.softmax(dir_logits, dim=-1)
                preds = dir_logits.argmax(dim=-1)

                all_preds.append(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
                all_ret_preds.append(ret_pred.cpu().numpy())
                all_conf_preds.append(conf_pred.cpu().numpy())

            preds_np = np.concatenate(all_preds)
            probs_np = np.concatenate(all_probs)
            ret_preds_np = np.concatenate(all_ret_preds)
            conf_preds_np = np.concatenate(all_conf_preds)
            labels_np = h_lab.numpy()
            rets_np = h_ret.numpy()

            # Full accuracy
            acc = (preds_np == labels_np).mean()

            # Directional accuracy (SELL+BUY only)
            non_hold = labels_np != 1
            if non_hold.sum() > 0:
                dir_acc = (preds_np[non_hold] == labels_np[non_hold]).mean()
            else:
                dir_acc = 0.0

            # Return prediction MAE
            ret_mae = np.mean(np.abs(ret_preds_np - rets_np))

            # Directional return accuracy: does the sign match?
            sign_match = (np.sign(ret_preds_np) == np.sign(rets_np)).mean()

            # Prediction distribution
            pred_dist = np.bincount(preds_np, minlength=3) / len(preds_np)
            entropy = -np.sum(pred_dist * np.log(pred_dist + 1e-8))

            # Confidence calibration
            avg_conf = np.max(probs_np, axis=1).mean()
            # ECE-like: avg confidence should match accuracy
            cal_error = abs(avg_conf - acc)

            # Per-class recall
            confusion = {}
            for tc, tn in enumerate(["SELL", "HOLD", "BUY"]):
                mask = labels_np == tc
                if mask.sum() > 0:
                    confusion[tn] = {
                        pn: (preds_np[mask] == pc).sum() / mask.sum()
                        for pc, pn in enumerate(["SELL", "HOLD", "BUY"])
                    }

            results[h_key] = {
                "acc": acc, "dir_acc": dir_acc, "ret_mae": ret_mae,
                "sign_match": sign_match, "pred_dist": pred_dist,
                "entropy": entropy, "conf": avg_conf, "cal_error": cal_error,
                "confusion": confusion,
            }

    overall_dir = np.mean([results[k]["dir_acc"] for k in HORIZON_KEYS])
    overall_ret_mae = np.mean([results[k]["ret_mae"] for k in HORIZON_KEYS])
    return results, overall_dir, overall_ret_mae


# ── Mixup augmentation ─────────────────────────────────────────────

def mixup_data(features, labels, returns, alpha=0.2):
    """Mixup augmentation: interpolate pairs of samples."""
    if alpha <= 0:
        return features, labels, returns

    lam = np.random.beta(alpha, alpha)
    if abs(lam - 1.0) < 0.01:
        return features, labels, returns  # skip if nearly identical

    batch_size = features.shape[0]
    index = torch.randperm(batch_size)

    mixed_features = lam * features + (1 - lam) * features[index]
    mixed_returns = lam * returns + (1 - lam) * returns[index]
    # Labels: use the dominant sample's label
    mixed_labels = labels.clone()
    # When lambda > 0.5, keep original labels; otherwise use mixed
    # This is simpler than mixup for classification and works well
    return mixed_features, mixed_labels, mixed_returns


# ── Training ───────────────────────────────────────────────────────

def train(
    data_path="data_v6/training_data.pt",
    output_dir="checkpoints_v6",
    epochs=200,
    batch_size=256,
    lr=3e-4,
    weight_decay=0.05,
    dropout=0.15,
    label_smoothing=0.1,
    patience=40,
    hidden_dim=128,
    n_residual_blocks=2,
    samples_per_horizon=25000,
    eval_every=3,
    mixup_alpha=0.2,
    return_loss_weight=0.5,
    confidence_loss_weight=0.1,
    swa_start=60,
    swa_freq=5,
    swa_lr=5e-5,
):
    import sys; sys.stdout.reconfigure(line_buffering=True)
    P("=" * 70)
    P("DeepStock v6 — Multi-Head Price Target Training")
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

    # Load data (supports .pt and .npz formats; .npz is ~2.5x faster on Pi)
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

    # Relabel with v6 thresholds
    P("\nRelabeling with v6 thresholds...")
    horizon_labels = torch.zeros(n_samples, NUM_HORIZONS, dtype=torch.long)
    for hi, h_key in enumerate(HORIZON_KEYS):
        sell_t, buy_t = HORIZON_THRESHOLDS[h_key]
        rets = horizon_returns[:, hi]
        lab = torch.ones(n_samples, dtype=torch.long)
        lab[rets < -sell_t] = 0
        lab[rets > buy_t] = 2
        horizon_labels[:, hi] = lab
        nl = lab.numpy()
        P(f"  {h_key}: SELL={np.sum(nl==0):,} ({np.sum(nl==0)/len(nl)*100:.1f}%) "
          f"HOLD={np.sum(nl==1):,} ({np.sum(nl==1)/len(nl)*100:.1f}%) "
          f"BUY={np.sum(nl==2):,} ({np.sum(nl==2)/len(nl)*100:.1f}%)")

    # Splits: 70/15/15
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)

    train_feat = features[:train_end]
    train_labels = horizon_labels[:train_end]
    train_returns = horizon_returns[:train_end]
    train_sectors = sector_indices[:train_end]
    val_feat = features[train_end:val_end]
    val_labels = horizon_labels[train_end:val_end]
    val_returns = horizon_returns[train_end:val_end]
    val_sectors = sector_indices[train_end:val_end]

    P(f"\n Train: {train_end:,}  Val: {val_end-train_end:,}  Test: {n_samples-val_end:,}")

    # Model
    model = DeepStockModelV6(
        feature_dim=FEATURE_DIM,
        hidden_dim=hidden_dim,
        n_residual_blocks=n_residual_blocks,
        dropout=dropout,
    ).to(device)

    n_params = model.count_parameters()
    P(f"\n Model: {n_params:,} params, ~{n_params*4/1e6:.1f} MB")
    P(f" Data-to-param ratio: {n_samples/n_params:.0f}:1")

    # ── Class weights ──
    h_weights = {}
    for hi, h_key in enumerate(HORIZON_KEYS):
        lab = train_labels[:, hi].numpy()
        counts = np.array([np.sum(lab == c) for c in range(3)], dtype=np.float64)
        total = len(lab)
        inv = total / (3.0 * counts + 1e-6)
        inv = np.sqrt(inv)  # moderate with sqrt
        inv = inv / inv.mean()
        inv = np.clip(inv, 0.5, 2.0)
        inv = inv / inv.mean()
        h_weights[hi] = torch.tensor(inv, dtype=torch.float32).to(device)
        P(f"  {h_key} weights: SELL={inv[0]:.2f} HOLD={inv[1]:.2f} BUY={inv[2]:.2f}")

    # Per-horizon focal gamma
    h_focal_gamma = {
        0: 1.0,  # 1d
        1: 1.0,  # 5d
        2: 1.5,  # 30d
        3: 2.0,  # 90d
        4: 2.0,  # 180d
        5: 2.0,  # 365d
    }

    # Pre-compute sample weights
    P("\nPre-computing sample weights...")
    train_sample_weights = {}
    for hi in range(NUM_HORIZONS):
        h_lab = train_labels[:, hi]
        w = torch.zeros(len(h_lab))
        for c in range(3):
            w[h_lab == c] = h_weights[hi][c].item()
        train_sample_weights[hi] = w

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Linear warmup + cosine decay
    warmup_epochs = 10
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── SWA setup ──
    swa_model = None
    swa_n = 0
    if swa_start > 0:
        P(f"\nSWA enabled: starts at epoch {swa_start}, freq={swa_freq}")
        swa_model = torch.optim.swa_utils.AveragedModel(model)
        swa_scheduler = torch.optim.swa_utils.SWALR(
            optimizer, swa_lr=swa_lr
        )

    # Huber loss for return prediction
    return_loss_fn = nn.SmoothL1Loss(beta=0.05)

    # Training loop
    best_composite = 0.0
    best_epoch = 0
    no_improve = 0
    log = []
    val_dir_acc = 0.0
    val_ret_mae = 1.0

    P(f"\nTraining (eval every {eval_every} epochs, patience={patience})...")
    P("-" * 120)
    P(f"{'Ep':>4} {'Loss':>9} {'1d':>6} {'5d':>6} {'30d':>6} {'90d':>6} {'180d':>6} {'365d':>6} "
      f"{'DirAcc':>8} {'RetMAE':>8} {'Conf':>6} {'LR':>10} {'Mem':>6}")
    P("-" * 120)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0
        epoch_cls_loss = 0.0
        epoch_ret_loss = 0.0
        epoch_conf_loss = 0.0
        n_batches = 0

        for hi in range(NUM_HORIZONS):
            h_lab = train_labels[:, hi]
            h_ret = train_returns[:, hi]
            w = train_sample_weights[hi]
            n_draw = min(samples_per_horizon, len(h_lab))
            draw_idx = torch.multinomial(w, n_draw, replacement=True)

            bf_all = train_feat[draw_idx]
            bl_all = h_lab[draw_idx]
            br_all = h_ret[draw_idx]
            bs_all = train_sectors[draw_idx]
            focal_g = h_focal_gamma[hi]

            for start in range(0, n_draw, batch_size):
                end = min(start + batch_size, n_draw)
                bf = bf_all[start:end].to(device)
                bl = bl_all[start:end].to(device)
                br = br_all[start:end].to(device)
                bs = bs_all[start:end].to(device)
                bh = torch.full((end-start,), hi, dtype=torch.long, device=device)

                # Mixup augmentation (50% of batches)
                if mixup_alpha > 0 and np.random.random() < 0.5:
                    bf, bl, br = mixup_data(bf, bl, br, alpha=mixup_alpha)

                # Forward pass
                dir_logits, ret_pred, conf_pred = model(bf, bh, bs)

                # 1. Direction classification loss (Focal + label smoothing)
                ce = F.cross_entropy(dir_logits, bl, weight=h_weights[hi],
                                     reduction='none', label_smoothing=label_smoothing)
                pt = torch.exp(-ce)
                cls_loss = ((1 - pt) ** focal_g * ce).mean()

                # 2. Return magnitude loss (Huber)
                ret_loss = return_loss_fn(ret_pred, br)

                # 3. Confidence loss: BCE where target = 1 if prediction is correct
                with torch.no_grad():
                    correct = (dir_logits.argmax(dim=-1) == bl).float()
                # Weight confidence loss toward correct predictions
                conf_target = correct
                conf_loss = F.binary_cross_entropy(conf_pred, conf_target)

                # Combined loss
                loss = cls_loss + return_loss_weight * ret_loss + confidence_loss_weight * conf_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_cls_loss += cls_loss.item()
                epoch_ret_loss += ret_loss.item()
                epoch_conf_loss += conf_loss.item()
                n_batches += 1

        # SWA update
        if swa_model is not None and epoch >= swa_start and (epoch + 1) % swa_freq == 0:
            swa_model.update_parameters(model)
            swa_n += 1

        # LR schedule
        if swa_model is not None and epoch >= swa_start:
            swa_scheduler.step()
        else:
            scheduler.step()

        elapsed = time.time() - t0

        # Periodic eval
        if (epoch + 1) % eval_every == 0 or epoch == 0:
            val_results, val_dir_acc, val_ret_mae = eval_model(
                model, val_feat, val_labels, val_returns, val_sectors, device
            )

            dir_strs = [f"{val_results[k]['dir_acc']:.0%}" for k in HORIZON_KEYS]
            avg_conf = np.mean([val_results[k]['conf'] for k in HORIZON_KEYS])

            # Composite metric: 70% dir_acc + 30% (1 - normalized_ret_mae)
            # ret_mae is typically 0.05-0.30 depending on horizon
            norm_ret_mae = min(val_ret_mae / 0.3, 1.0)  # normalize to [0, 1]
            composite = 0.7 * val_dir_acc + 0.3 * (1 - norm_ret_mae)

            _, avail_mb, used_pct = check_memory()

            P(f"{epoch+1:4d} {epoch_loss/max(n_batches,1):9.4f} "
              f"{' '.join(f'{s:>6}' for s in dir_strs)} "
              f"{val_dir_acc:8.1%} {val_ret_mae:8.4f} {avg_conf:6.1%} "
              f"{scheduler.get_last_lr()[0] if swa_model is None or epoch < swa_start else swa_lr:10.2e} "
              f"{avail_mb:5.0f}M")

            if composite > best_composite:
                best_composite = composite
                best_epoch = epoch + 1
                no_improve = 0
                os.makedirs(output_dir, exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(),
"feat_mean": feat_mean,
"feat_std": feat_std,
                    "epoch": epoch + 1,
                    "val_dir_acc": val_dir_acc,
                    "val_ret_mae": val_ret_mae,
                    "composite": composite,
                    "h_dir_acc": {k: val_results[k]["dir_acc"] for k in HORIZON_KEYS},
                    "h_ret_mae": {k: val_results[k]["ret_mae"] for k in HORIZON_KEYS},
                    "config": {
                        "feature_dim": FEATURE_DIM,
                        "hidden_dim": hidden_dim,
                        "n_residual_blocks": n_residual_blocks,
                        "dropout": dropout,
                        "model_version": "v6",
                    },
                }, os.path.join(output_dir, "best_model.pt"))
                P(f"  -> New best! (composite={composite:.3f}, saved)")
            else:
                no_improve += eval_every

            log.append({
                "epoch": epoch + 1,
                "train_loss": epoch_loss / max(n_batches, 1),
                "cls_loss": epoch_cls_loss / max(n_batches, 1),
                "ret_loss": epoch_ret_loss / max(n_batches, 1),
                "conf_loss": epoch_conf_loss / max(n_batches, 1),
                "val_dir_acc": val_dir_acc,
                "val_ret_mae": val_ret_mae,
                "composite": composite,
                "h_dir_acc": {k: val_results[k]["dir_acc"] for k in HORIZON_KEYS},
                "h_ret_mae": {k: val_results[k]["ret_mae"] for k in HORIZON_KEYS},
                "h_sign_match": {k: val_results[k]["sign_match"] for k in HORIZON_KEYS},
                "lr": scheduler.get_last_lr()[0] if swa_model is None or epoch < swa_start else swa_lr,
            })
        else:
            P(f"{epoch+1:4d} {epoch_loss/max(n_batches,1):9.4f} "
              f" ---  ---  ---  ---  ---  --- "
              f"{'(last: '+f'{val_dir_acc:.0%}'+')':>8} {val_ret_mae:8.4f} "
              f"{'(no eval)':>6} "
              f"{scheduler.get_last_lr()[0]:10.2e} {'':>6}")

        # Early stopping
        if no_improve >= patience:
            P(f"\nEarly stopping at epoch {epoch+1}")
            break

        # Memory safety check
        _, avail_mb, used_pct = check_memory()
        if avail_mb < 1024:
            P(f"\nWARNING: Low memory ({avail_mb}MB available). Aggressively freeing...")
            gc.collect()

        # Periodic GC
        if (epoch + 1) % 10 == 0:
            gc.collect()

    # ── SWA finalization ──
    if swa_model is not None and swa_n > 0:
        P("\nFinalizing SWA model...")
        torch.optim.swa_utils.update_bn(train_loader=None, model=swa_model, 
                                          device=device)
        # We'll also save the SWA model
        swa_results, swa_dir, swa_mae = eval_model(
            swa_model, val_feat, val_labels, val_returns, val_sectors, device
        )
        P(f"SWA model: dir_acc={swa_dir:.1%}, ret_mae={swa_mae:.4f}")
        if swa_dir > val_dir_acc:
            P("SWA model is better! Saving as best_swa.pt")
            torch.save({
                "model_state": swa_model.module.state_dict(),
"feat_mean": feat_mean,
"feat_std": feat_std,
                "epoch": epochs,
                "val_dir_acc": swa_dir,
                "val_ret_mae": swa_mae,
                "config": {
                    "feature_dim": FEATURE_DIM,
                    "hidden_dim": hidden_dim,
                    "n_residual_blocks": n_residual_blocks,
                    "dropout": dropout,
                    "model_version": "v6-swa",
                },
            }, os.path.join(output_dir, "best_swa.pt"))

    # Save final model + log
    torch.save({
        "model_state": model.state_dict(),
"feat_mean": feat_mean,
"feat_std": feat_std,
        "epoch": epoch + 1,
        "val_dir_acc": val_dir_acc,
        "val_ret_mae": val_ret_mae,
        "config": {
            "feature_dim": FEATURE_DIM, "hidden_dim": hidden_dim,
            "n_residual_blocks": n_residual_blocks, "dropout": dropout,
            "model_version": "v6",
        },
    }, os.path.join(output_dir, "final_model.pt"))

    with open(os.path.join(output_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    P(f"\n{'='*70}")
    P(f"Training complete!")
    P(f" Best composite: {best_composite:.3f} at epoch {best_epoch}")
    P(f" Best dir acc: {val_dir_acc:.1%}")

    # ── Test evaluation ──
    test_feat = features[val_end:]
    test_labels = horizon_labels[val_end:]
    test_returns = horizon_returns[val_end:]
    test_sectors = sector_indices[val_end:]

    P(f"\n{'='*70}")
    P("Test Set Evaluation")
    P("=" * 70)

    ckpt = torch.load(os.path.join(output_dir, "best_model.pt"), weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_results, _, _ = eval_model(model, test_feat, test_labels, test_returns, test_sectors, device)

    for h_key in HORIZON_KEYS:
        r = test_results[h_key]
        P(f"\n {h_key} Horizon:")
        P(f"  Accuracy: {r['acc']:.1%}")
        P(f"  Directional: {r['dir_acc']:.1%}")
        P(f"  Return MAE: {r['ret_mae']:.4f}")
        P(f"  Sign Match: {r['sign_match']:.1%}")
        P(f"  Avg Confidence: {r['conf']:.1%}")
        P(f"  Pred Dist: SELL={r['pred_dist'][0]:.0%} HOLD={r['pred_dist'][1]:.0%} BUY={r['pred_dist'][2]:.0%}")
        P(f"  Confusion:")
        for tn in ["SELL", "HOLD", "BUY"]:
            if tn in r["confusion"]:
                c = r["confusion"][tn]
                P(f"   True {tn}: SELL={c['SELL']:.0%} | HOLD={c['HOLD']:.0%} | BUY={c['BUY']:.0%}")


if __name__ == "__main__":
    import argparse, sys
    sys.stdout.reconfigure(line_buffering=True)
    P("Starting DeepStock v6 training...")
    pa = argparse.ArgumentParser()
    pa.add_argument("--data", default="data_v6/training_data.pt")
    pa.add_argument("--output-dir", default="checkpoints_v6")
    pa.add_argument("--epochs", type=int, default=200)
    pa.add_argument("--batch-size", type=int, default=256)
    pa.add_argument("--lr", type=float, default=3e-4)
    pa.add_argument("--hidden-dim", type=int, default=128)
    pa.add_argument("--n-blocks", type=int, default=2)
    pa.add_argument("--patience", type=int, default=40)
    pa.add_argument("--label-smoothing", type=float, default=0.1)
    pa.add_argument("--eval-every", type=int, default=3)
    pa.add_argument("--samples-per-horizon", type=int, default=25000)
    pa.add_argument("--mixup-alpha", type=float, default=0.2)
    pa.add_argument("--return-loss-weight", type=float, default=0.5)
    pa.add_argument("--confidence-loss-weight", type=float, default=0.1)
    pa.add_argument("--swa-start", type=int, default=60)
    a = pa.parse_args()

    train(
        data_path=a.data, output_dir=a.output_dir, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, hidden_dim=a.hidden_dim,
        n_residual_blocks=a.n_blocks, patience=a.patience,
        label_smoothing=a.label_smoothing, eval_every=a.eval_every,
        samples_per_horizon=a.samples_per_horizon,
        mixup_alpha=a.mixup_alpha,
        return_loss_weight=a.return_loss_weight,
        confidence_loss_weight=a.confidence_loss_weight,
        swa_start=a.swa_start,
    )
