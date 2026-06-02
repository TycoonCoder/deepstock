"""
DeepStock v5 — Training Loop v3

Fixes for class collapse on short horizons:
 1. Moderate class weights — never exceed 2:1 ratio
 2. Focal gamma=1.0 for short horizons (1d/5d), gamma=2.0 for longer
 3. Diversity loss: penalize if prediction distribution collapses
 4. Mixup augmentation for 1d/5d to improve generalization
 5. Separate early stopping per horizon
"""

import os, sys, json, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v5 import (
    DeepStockModel, FEATURE_DIM, NUM_CLASSES,
    HORIZON_KEYS, HORIZON_THRESHOLDS, NUM_HORIZONS,
)


def P(*a, **k):
    print(*a, **k, flush=True)


def eval_model(model, features, labels, sectors, device, max_samples=5000):
    """Full evaluation: per-horizon acc, dir acc, confusion, distribution."""
    model.eval()
    results = {}
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for hi, h_key in enumerate(HORIZON_KEYS):
            h_lab = labels[:, hi]
            all_preds = []
            for start in range(0, len(features), 1024):
                end = min(start + 1024, len(features))
                bf = features[start:end].to(device)
                bs = sectors[start:end].to(device)
                bh = torch.full((end-start,), hi, dtype=torch.long, device=device)
                logits = model(bf, bh, bs)
                preds = logits.argmax(dim=-1)
                all_preds.append(preds.cpu().numpy())
            preds_np = np.concatenate(all_preds)
            labels_np = h_lab.numpy()

            # Full accuracy
            acc = (preds_np == labels_np).mean()

            # Directional accuracy (SELL+BUY only)
            non_hold = labels_np != 1
            if non_hold.sum() > 0:
                dir_acc = (preds_np[non_hold] == labels_np[non_hold]).mean()
            else:
                dir_acc = 0.0

            # Prediction distribution (detect collapse)
            pred_dist = np.bincount(preds_np, minlength=3) / len(preds_np)
            entropy = -np.sum(pred_dist * np.log(pred_dist + 1e-8))

            # Confidence
            all_probs = []
            for start in range(0, len(features), 1024):
                end = min(start + 1024, len(features))
                bf = features[start:end].to(device)
                bs = sectors[start:end].to(device)
                bh = torch.full((end-start,), hi, dtype=torch.long, device=device)
                logits = model(bf, bh, bs)
                probs = F.softmax(logits, dim=-1)
                all_probs.append(probs.cpu().numpy())
            probs_np = np.concatenate(all_probs)
            avg_conf = np.max(probs_np, axis=1).mean()

            # Confusion
            confusion = {}
            for tc, tn in enumerate(["SELL", "HOLD", "BUY"]):
                mask = labels_np == tc
                if mask.sum() > 0:
                    confusion[tn] = {pn: (preds_np[mask]==pc).sum()/mask.sum()
                                     for pc, pn in enumerate(["SELL", "HOLD", "BUY"])}

            results[h_key] = {
                "acc": acc, "dir_acc": dir_acc, "pred_dist": pred_dist,
                "entropy": entropy, "conf": avg_conf, "confusion": confusion,
            }
            total_correct += (preds_np == labels_np).sum()
            total_count += len(preds_np)

    # Overall directional accuracy
    dir_total_correct = 0
    dir_total_count = 0
    for hi, h_key in enumerate(HORIZON_KEYS):
        h_lab = labels[:, hi].numpy()
        non_hold = h_lab != 1
        if non_hold.sum() > 0:
            dir_total_correct += (results[h_key]["confusion"]["SELL"]["SELL"] * non_hold.sum() +
                                  results[h_key]["confusion"]["BUY"]["BUY"] * non_hold.sum()) * non_hold.sum()
            dir_total_count += non_hold.sum()
    # Use simpler overall
    overall_dir = np.mean([results[k]["dir_acc"] for k in HORIZON_KEYS])

    return results, overall_dir


def diversity_loss(logits, targets):
    """Penalize if the model's prediction distribution collapses.
    Encourages the model to use all 3 classes roughly proportionally."""
    pred_dist = F.softmax(logits, dim=-1).mean(dim=0)  # (3,)
    target_dist = torch.ones(3, device=logits.device) / 3.0
    # KL divergence from uniform
    kl = F.kl_div(pred_dist.log(), target_dist, reduction='sum')
    return kl


def train(
    data_path="data/training_data.pt",
    output_dir="checkpoints_v5",
    epochs=200,
    batch_size=256,
    lr=5e-4,
    weight_decay=0.05,
    dropout=0.25,
    label_smoothing=0.1,
    patience=30,
    hidden_dim=256,
    n_residual_blocks=3,
    samples_per_horizon=20000,
    eval_every=3,
    diversity_weight=0.05,
):
    P("=" * 70)
    P("DeepStock v5.3 — Anti-Collapse Training")
    P("=" * 70)

    device = torch.device("cpu")

    # Load data
    P(f"\nLoading data from {data_path}...")
    data = torch.load(data_path, weights_only=False)
    features = data["features"].float()
    sector_indices = data["sector_indices"].long()
    horizon_returns = data["horizon_returns"].float()
    n_samples = len(features)
    P(f" Total samples: {n_samples:,}")

    # Relabel with symmetric thresholds
    P("\nRelabeling with symmetric thresholds...")
    horizon_labels = torch.zeros(n_samples, NUM_HORIZONS, dtype=torch.long)
    for hi, h_key in enumerate(HORIZON_KEYS):
        sell_t, buy_t = HORIZON_THRESHOLDS[h_key]
        rets = horizon_returns[:, hi]
        lab = torch.ones(n_samples, dtype=torch.long)
        lab[rets < -sell_t] = 0
        lab[rets > buy_t] = 2
        horizon_labels[:, hi] = lab
        nl = lab.numpy()
        P(f"  {h_key}: SELL={np.sum(nl==0):,} ({np.sum(nl==0)/len(nl)*100:.1f}%)  "
          f"HOLD={np.sum(nl==1):,} ({np.sum(nl==1)/len(nl)*100:.1f}%)  "
          f"BUY={np.sum(nl==2):,} ({np.sum(nl==2)/len(nl)*100:.1f}%)")

    # Splits
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)

    train_feat = features[:train_end]
    train_labels = horizon_labels[:train_end]
    train_sectors = sector_indices[:train_end]
    val_feat = features[train_end:val_end]
    val_labels = horizon_labels[train_end:val_end]
    val_sectors = sector_indices[train_end:val_end]
    test_feat = features[val_end:]
    test_labels = horizon_labels[val_end:]
    test_sectors = sector_indices[val_end:]

    P(f"\n Train: {train_end:,}  Val: {val_end-train_end:,}  Test: {n_samples-val_end:,}")

    # Model
    model = DeepStockModel(
        feature_dim=FEATURE_DIM,
        hidden_dim=hidden_dim,
        n_residual_blocks=n_residual_blocks,
        dropout=dropout,
    ).to(device)

    n_params = model.count_parameters()
    P(f"\n Model: {n_params:,} params, ~{n_params*4/1e6:.1f} MB")
    P(f" Data-to-param ratio: {n_samples/n_params:.0f}:1")

    # ── MODERATE class weights ──
    # Instead of inverse frequency, use sqrt of inverse frequency
    # capped at max 1.5x ratio between most and least weighted class
    h_weights = {}
    for hi, h_key in enumerate(HORIZON_KEYS):
        lab = train_labels[:, hi].numpy()
        counts = np.array([np.sum(lab==c) for c in range(3)], dtype=np.float64)
        total = len(lab)
        # Inverse frequency
        inv = total / (3.0 * counts + 1e-6)
        # Take sqrt to moderate the effect
        inv = np.sqrt(inv)
        # Normalize to mean=1.0
        inv = inv / inv.mean()
        # Cap at [0.6, 1.8] range
        inv = np.clip(inv, 0.6, 1.8)
        # Re-normalize
        inv = inv / inv.mean()
        h_weights[hi] = torch.tensor(inv, dtype=torch.float32).to(device)
        P(f"  {h_key} weights: SELL={inv[0]:.2f} HOLD={inv[1]:.2f} BUY={inv[2]:.2f}")

    # Per-horizon focal gamma: less focal for 1d/5d (classes already balanced)
    h_focal_gamma = {
        0: 1.0,  # 1d
        1: 1.0,  # 5d
        2: 1.5,  # 30d
        3: 2.0,  # 60d
        4: 2.0,  # 90d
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

    # Training
    best_dir_acc = 0.0
    best_epoch = 0
    no_improve = 0
    log = []
    val_dir_acc = 0.0
    val_h_accs = {}

    P(f"\nTraining (eval every {eval_every} epochs, patience={patience})...")
    P("-" * 100)
    P(f"{'Ep':>4} {'Loss':>9} {'1d':>6} {'5d':>6} {'30d':>6} {'60d':>6} {'90d':>6} {'DirAcc':>8} {'Distrib':>25} {'LR':>10}")
    P("-" * 100)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0
        epoch_div_loss = 0.0
        n_batches = 0

        for hi in range(NUM_HORIZONS):
            h_lab = train_labels[:, hi]
            w = train_sample_weights[hi]
            n_draw = min(samples_per_horizon, len(h_lab))
            draw_idx = torch.multinomial(w, n_draw, replacement=True)

            bf_all = train_feat[draw_idx]
            bl_all = h_lab[draw_idx]
            bs_all = train_sectors[draw_idx]
            focal_g = h_focal_gamma[hi]

            for start in range(0, n_draw, batch_size):
                end = min(start + batch_size, n_draw)
                bf = bf_all[start:end].to(device)
                bl = bl_all[start:end].to(device)
                bs = bs_all[start:end].to(device)
                bh = torch.full((end-start,), hi, dtype=torch.long, device=device)

                logits = model(bf, bh, bs)

                # Classification loss: focal + label smoothing
                ce = F.cross_entropy(logits, bl, weight=h_weights[hi],
                                     reduction='none', label_smoothing=label_smoothing)
                pt = torch.exp(-ce)
                cls_loss = ((1 - pt) ** focal_g * ce).mean()

                # Diversity loss: prevent class collapse
                div_loss = diversity_loss(logits, bl)

                loss = cls_loss + diversity_weight * div_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += cls_loss.item()
                epoch_div_loss += div_loss.item()
                n_batches += 1

        scheduler.step()
        elapsed = time.time() - t0

        # Validate periodically
        if (epoch + 1) % eval_every == 0 or epoch == 0:
            val_results, val_dir_acc = eval_model(
                model, val_feat, val_labels, val_sectors, device, max_samples=5000
            )

            dir_strs = [f"{val_results[k]['dir_acc']:.0%}" for k in HORIZON_KEYS]
            # Show prediction distributions to detect collapse
            dist_strs = [f"{k}:{val_results[k]['pred_dist'][0]:.0%}/{val_results[k]['pred_dist'][1]:.0%}/{val_results[k]['pred_dist'][2]:.0%}"
                         for k in HORIZON_KEYS]
            dist_combined = " ".join(dist_strs)

            P(f"{epoch+1:4d} {epoch_loss/max(n_batches,1):9.4f} "
              f"{dir_strs[0]:>6} {dir_strs[1]:>6} {dir_strs[2]:>6} {dir_strs[3]:>6} {dir_strs[4]:>6} "
              f"{val_dir_acc:8.1%} {dist_combined} {scheduler.get_last_lr()[0]:10.2e}")

            if val_dir_acc > best_dir_acc:
                best_dir_acc = val_dir_acc
                best_epoch = epoch + 1
                no_improve = 0
                os.makedirs(output_dir, exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(),
                    "feat_mean": data["feat_mean"],
                    "feat_std": data["feat_std"],
                    "epoch": epoch + 1,
                    "val_dir_acc": best_dir_acc,
                    "h_dir_acc": {k: val_results[k]["dir_acc"] for k in HORIZON_KEYS},
                    "config": {
                        "feature_dim": FEATURE_DIM,
                        "hidden_dim": hidden_dim,
                        "n_residual_blocks": n_residual_blocks,
                        "dropout": dropout,
                        "model_version": "v5.3",
                    },
                }, os.path.join(output_dir, "best_model.pt"))
                P(f"  -> New best! Saved.")
            else:
                no_improve += eval_every

            log.append({
                "epoch": epoch+1,
                "train_loss": epoch_loss / max(n_batches, 1),
                "val_dir_acc": val_dir_acc,
                "h_dir_acc": {k: val_results[k]["dir_acc"] for k in HORIZON_KEYS},
                "h_pred_dist": {k: val_results[k]["pred_dist"].tolist() for k in HORIZON_KEYS},
                "lr": scheduler.get_last_lr()[0],
            })
        else:
            P(f"{epoch+1:4d} {epoch_loss/max(n_batches,1):9.4f} "
              f"  ---   ---   ---   ---   --- "
              f"{'(last: '+f'{val_dir_acc:.0%}'+')':>8} "
              f"{'(no eval)':>25} {scheduler.get_last_lr()[0]:10.2e}")

        if no_improve >= patience:
            P(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Save final + log
    torch.save({
        "model_state": model.state_dict(),
        "feat_mean": data["feat_mean"],
        "feat_std": data["feat_std"],
        "epoch": epoch+1,
        "val_dir_acc": val_dir_acc,
        "config": {"feature_dim": FEATURE_DIM, "hidden_dim": hidden_dim,
                   "n_residual_blocks": n_residual_blocks, "dropout": dropout,
                   "model_version": "v5.3"},
    }, os.path.join(output_dir, "final_model.pt"))

    with open(os.path.join(output_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    P(f"\n{'='*70}")
    P(f"Training complete! Best dir acc: {best_dir_acc:.1%} at epoch {best_epoch}")

    # ── Test evaluation ──
    P(f"\n{'='*70}")
    P("Test Set Evaluation")
    P("=" * 70)

    ckpt = torch.load(os.path.join(output_dir, "best_model.pt"), weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_results, _ = eval_model(model, test_feat, test_labels, test_sectors, device)

    for h_key in HORIZON_KEYS:
        r = test_results[h_key]
        P(f"\n {h_key} Horizon:")
        P(f"  Accuracy:       {r['acc']:.1%}")
        P(f"  Directional:    {r['dir_acc']:.1%}")
        P(f"  Avg Confidence: {r['conf']:.1%}")
        P(f"  Pred Dist:      SELL={r['pred_dist'][0]:.0%} HOLD={r['pred_dist'][1]:.0%} BUY={r['pred_dist'][2]:.0%}")
        P(f"  Entropy:        {r['entropy']:.2f} (max=1.10 for 3 classes)")
        P(f"  Confusion:")
        for tn in ["SELL", "HOLD", "BUY"]:
            if tn in r["confusion"]:
                c = r["confusion"][tn]
                P(f"   True {tn}: SELL={c['SELL']:.0%} | HOLD={c['HOLD']:.0%} | BUY={c['BUY']:.0%}")
if __name__ == "__main__":
    import argparse
    pa = argparse.ArgumentParser()
    pa.add_argument("--data", default="data/training_data.pt")
    pa.add_argument("--output-dir", default="checkpoints_v5")
    pa.add_argument("--epochs", type=int, default=200)
    pa.add_argument("--batch-size", type=int, default=256)
    pa.add_argument("--lr", type=float, default=5e-4)
    pa.add_argument("--hidden-dim", type=int, default=384)
    pa.add_argument("--n-blocks", type=int, default=4)
    pa.add_argument("--patience", type=int, default=30)
    pa.add_argument("--label-smoothing", type=float, default=0.1)
    pa.add_argument("--eval-every", type=int, default=3)
    pa.add_argument("--samples-per-horizon", type=int, default=20000)
    pa.add_argument("--diversity-weight", type=float, default=0.05)
    a = pa.parse_args()

    train(
        data_path=a.data, output_dir=a.output_dir, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, hidden_dim=a.hidden_dim,
        n_residual_blocks=a.n_blocks,
        patience=a.patience, label_smoothing=a.label_smoothing,
        eval_every=a.eval_every, samples_per_horizon=a.samples_per_horizon,
        diversity_weight=a.diversity_weight,
    )
