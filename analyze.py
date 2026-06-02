#!/usr/bin/env python3
"""
DeepStock v7 — Stock Analysis CLI

Analyze any stock with the trained v7 model.
Outputs BUY/SELL/HOLD recommendations with price targets across 6 time horizons.

Usage:
    python3 analyze.py NVDA
    python3 analyze.py RDDT --checkpoint checkpoints_v7_compact/best_model.pt
    python3 analyze.py NVDA AAPL MSFT  # multiple stocks
"""

import os
import sys
import time
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_fetcher import fetch_live_features, fetch_batch_features
from predict_v7 import DeepStockPredictorV7, LABEL_NAMES
from model_v7 import HORIZON_KEYS, HORIZONS


DEFAULT_CHECKPOINT = "checkpoints_v7_compact/best_model.pt"

# Weighted overall recommendation (favor longer horizons)
HORIZON_WEIGHTS = {
    "1d": 0.05,
    "5d": 0.10,
    "30d": 0.15,
    "90d": 0.20,
    "180d": 0.25,
    "365d": 0.25,
}


def analyze_stock(ticker, predictor, verbose=True):
    """Analyze a single stock and return results dict."""
    # Fetch live data
    fetch_result = fetch_live_features(ticker)
    
    if fetch_result["error"]:
        if verbose:
            print(f"  ERROR: {fetch_result['error']}")
        return {"ticker": ticker, "error": fetch_result["error"]}
    
    features = fetch_result["features"]
    sector_name = fetch_result["sector_name"]
    current_price = fetch_result["current_price"]
    
    if features is None:
        if verbose:
            print(f"  ERROR: Feature computation failed")
        return {"ticker": ticker, "error": "Feature computation failed"}
    
    # Run inference
    results = predictor.predict(features, sector_name)
    
    # Format report
    if verbose:
        report = predictor.format_report(ticker, results, current_price)
        print(report)
    
    return {
        "ticker": ticker,
        "current_price": current_price,
        "sector": sector_name,
        "results": results,
        "error": None,
    }


def print_summary_table(analyses):
    """Print a compact summary table for multiple stocks."""
    if not analyses:
        return
    
    print(f"\n{'='*80}")
    print(f"{'Ticker':<8} {'Sector':<20} {'Price':>8} {'Overall':>8} "
          f"{'30d':>6} {'90d':>6} {'365d':>8} {'365d Target':>12}")
    print(f"{'='*80}")
    
    for a in analyses:
        if a.get("error"):
            print(f"{a['ticker']:<8} ERROR: {a['error']}")
            continue
        
        r = a["results"]
        price = a["current_price"]
        
        # Compute overall recommendation
        w_buy = sum(HORIZON_WEIGHTS[k] * r[k]["probabilities"]["BUY"] for k in HORIZON_KEYS)
        w_sell = sum(HORIZON_WEIGHTS[k] * r[k]["probabilities"]["SELL"] for k in HORIZON_KEYS)
        overall = "BUY" if w_buy > 0.45 else ("SELL" if w_sell > 0.40 else "HOLD")
        
        # 365d target
        ret_365 = r["365d"]["return_pred"]
        target_365 = price * (1 + ret_365)
        
        print(f"{a['ticker']:<8} {a['sector']:<20} ${price:>7.2f} {overall:>8} "
              f"{r['30d']['recommendation']:>6} {r['90d']['recommendation']:>6} "
              f"{r['365d']['recommendation']:>8} ${target_365:>10.2f}")
    
    print(f"{'='*80}")


def main():
    import argparse
    pa = argparse.ArgumentParser(description="DeepStock v7 Stock Analysis")
    pa.add_argument("tickers", nargs="+", help="Stock ticker(s) to analyze")
    pa.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help=f"Model checkpoint path (default: {DEFAULT_CHECKPOINT})")
    pa.add_argument("--quiet", "-q", action="store_true",
                    help="Only show summary table, not per-stock details")
    args = pa.parse_args()
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        print(f"Looking for models in: {os.path.dirname(args.checkpoint)}/")
        if os.path.exists(os.path.dirname(args.checkpoint)):
            ckpts = [f for f in os.listdir(os.path.dirname(args.checkpoint)) if f.endswith('.pt')]
            if ckpts:
                print(f"Available: {ckpts}")
        sys.exit(1)
    
    # Load model
    print(f"Loading model from {args.checkpoint}...", flush=True)
    predictor = DeepStockPredictorV7(args.checkpoint)
    print(f"Model trained to epoch {predictor.train_composite:.4f} composite\n")
    
    # Analyze each stock
    analyses = []
    for i, ticker in enumerate(args.tickers):
        ticker = ticker.upper()
        if len(args.tickers) > 1:
            print(f"\n[{i+1}/{len(args.tickers)}] Analyzing {ticker}...")
        analysis = analyze_stock(ticker, predictor, verbose=not args.quiet)
        analyses.append(analysis)
        
        # Rate limit between stocks
        if i < len(args.tickers) - 1:
            time.sleep(1.0)
    
    # Summary table for multiple stocks
    if len(args.tickers) > 1:
        print_summary_table(analyses)


if __name__ == "__main__":
    main()
