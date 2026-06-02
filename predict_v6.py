"""
DeepStock v6 — Prediction & Price Target Output

Produces year-out price targets and BUY/SELL/HOLD verdicts
with confidence levels for any stock ticker.

Usage:
  python predict_v6.py AAPL
  python predict_v6.py NVDA --all-horizons
  python predict_v6.py RDDT NVDA SOFI --portfolio
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from datetime import datetime

from model_v6 import (
    DeepStockModelV6, FEATURE_DIM, NUM_CLASSES,
    HORIZON_KEYS, HORIZON_THRESHOLDS, NUM_HORIZONS, HORIZONS,
)
from feature_engineer_v6 import compute_features, SECTOR_MAP, UNKNOWN_SECTOR_IDX
from data_fetcher import fetch_stock_data, safe_history
import yfinance as yf

# Default checkpoint
DEFAULT_CKPT = "checkpoints_v6_large/best_model.pt"

# Sector ETF map (same as prepare_data_v6)
SECTOR_ETF_MAP = {
    "Technology": "XLK", "Healthcare": "XLV", "Financials": "XLF",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
    "Energy": "XLE", "Industrials": "XLI", "Materials": "XLB",
    "Real Estate": "XLRE", "Utilities": "XLU", "Communication Services": "XLC",
}

VERDICT_MAP = {0: "SELL", 1: "HOLD", 2: "BUY"}
VERDICT_EMOJI = {0: "🔻", 1: "➖", 2: "🔺"}


def load_model(ckpt_path=DEFAULT_CKPT, device="cpu"):
    """Load trained v6 model from checkpoint."""
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
    config = ckpt.get("config", {})
    
    model = DeepStockModelV6(
        feature_dim=config.get("feature_dim", FEATURE_DIM),
        hidden_dim=config.get("hidden_dim", 128),
        n_residual_blocks=config.get("n_residual_blocks", 2),
        dropout=config.get("dropout", 0.15),
    ).to(device)
    
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    feat_mean = ckpt["feat_mean"].numpy()
    feat_std = ckpt["feat_std"].numpy()
    
    return model, feat_mean, feat_std, config


def fetch_macro_data(period="6y"):
    """Fetch SPY, VIX, and sector ETF data for macro features."""
    macro_cache = {}
    
    try:
        spy = yf.Ticker("SPY")
        macro_cache['spy_history'] = safe_history(spy, period=period)
    except Exception:
        pass
    
    try:
        vix = yf.Ticker("^VIX")
        macro_cache['vix_history'] = safe_history(vix, period=period)
    except Exception:
        pass
    
    for sector, etf_symbol in SECTOR_ETF_MAP.items():
        try:
            etf = yf.Ticker(etf_symbol)
            macro_cache[f'etf_{sector}'] = safe_history(etf, period=period)
        except Exception:
            pass
    
    return macro_cache


def predict_ticker(ticker, model, feat_mean, feat_std, device="cpu",
                   all_horizons=False, macro_cache=None):
    """
    Generate prediction for a single ticker.
    
    Returns dict with per-horizon verdicts, price targets, and confidence.
    """
    # Fetch stock data
    data = fetch_stock_data(ticker, period="2y", spy_period="2y")
    history = data.get("history")
    
    if history is None or len(history) < 60:
        return {"ticker": ticker, "error": "Insufficient price history"}
    
    current_price = history['Close'].values[-1]
    info = data.get("info", {})
    sector_str = data.get("sector", "Unknown")
    sector_idx = SECTOR_MAP.get(sector_str, UNKNOWN_SECTOR_IDX)
    
    # Fetch macro data if not cached
    if macro_cache is None:
        macro_cache = fetch_macro_data(period="2y")
    
    # Build macro data dict
    spy_hist = macro_cache.get('spy_history', data.get('spy_history'))
    if spy_hist is not None:
        spy_slice = spy_hist[spy_hist.index <= history.index[-1]].copy()
    else:
        spy_slice = data.get("spy_history")
    
    sector_etf = None
    if sector_str in SECTOR_ETF_MAP:
        etf_data = macro_cache.get(f'etf_{sector_str}')
        if etf_data is not None:
            sector_etf = etf_data[etf_data.index <= history.index[-1]].copy()
    
    vix_hist = macro_cache.get('vix_history')
    vix_slice = None
    if vix_hist is not None:
        vix_slice = vix_hist[vix_hist.index <= history.index[-1]].copy()
    
    # Compute features
    sample_data = {
        "history": history,
        "info": info,
        "spy_history": spy_slice,
        "sector": sector_str,
    }
    
    macro_data = {
        "spy_history": spy_slice,
        "sector_etf_history": sector_etf,
        "vix_history": vix_slice,
    }
    
    features, _ = compute_features(sample_data, macro_data=macro_data)
    if features is None:
        return {"ticker": ticker, "error": "Feature computation failed"}
    
    # Normalize features
    features_norm = (features - feat_mean) / feat_std
    features_norm = np.clip(features_norm, -5.0, 5.0)
    
    # Convert to tensor
    feat_tensor = torch.tensor(features_norm, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Run inference for each horizon
    results = {
        "ticker": ticker,
        "current_price": round(current_price, 2),
        "sector": sector_str,
        "company_name": info.get("shortName", ticker),
        "horizons": {},
    }
    
    for hi, h_key in enumerate(HORIZON_KEYS):
        h_days = HORIZONS[h_key]
        horizon_tensor = torch.tensor([hi], dtype=torch.long).to(device)
        sector_tensor = torch.tensor([sector_idx], dtype=torch.long).to(device)
        
        with torch.no_grad():
            dir_logits, ret_pred, conf_pred = model(feat_tensor, horizon_tensor, sector_tensor)
        
        # Direction probabilities
        probs = F.softmax(dir_logits, dim=-1)[0].numpy()
        pred_class = dir_logits.argmax(dim=-1).item()
        
        # Temperature scaling for better probability calibration
        temperature = 1.5
        scaled_probs = F.softmax(dir_logits / temperature, dim=-1)[0].numpy()
        
        # Return prediction
        predicted_return = ret_pred.item()
        predicted_price = current_price * (1 + predicted_return)
        
        # Confidence
        confidence = conf_pred.item()
        
        # Strongest signal: if confidence > 0.6 AND probability of non-hold > 0.5
        verdict = VERDICT_MAP[pred_class]
        strength = "STRONG" if confidence > 0.65 else ("MODERATE" if confidence > 0.45 else "WEAK")
        
        horizon_result = {
            "verdict": verdict,
            "strength": strength,
            "confidence": round(confidence, 3),
            "direction_probs": {
                "SELL": round(scaled_probs[0], 3),
                "HOLD": round(scaled_probs[1], 3),
                "BUY": round(scaled_probs[2], 3),
            },
            "predicted_return": round(predicted_return, 4),
            "predicted_price": round(predicted_price, 2),
            "horizon_days": h_days,
        }
        
        results["horizons"][h_key] = horizon_result
    
    # Compute composite year-out verdict
    h365 = results["horizons"].get("365d", {})
    h90 = results["horizons"].get("90d", {})
    h30 = results["horizons"].get("30d", {})
    
    # Weight longer horizons more for the overall verdict
    if h365 and h90 and h30:
        # Composite score: weighted average of direction signals
        def direction_score(h):
            return h["direction_probs"]["BUY"] - h["direction_probs"]["SELL"]
        
        composite_score = (
            direction_score(h30) * 0.15 +
            direction_score(h90) * 0.25 +
            direction_score(h365) * 0.60
        )
        
        if composite_score > 0.15:
            overall = "BUY"
        elif composite_score < -0.15:
            overall = "SELL"
        else:
            overall = "HOLD"
        
        results["overall_verdict"] = overall
        results["composite_score"] = round(composite_score, 3)
        results["year_target"] = h365.get("predicted_price", round(current_price, 2))
        results["year_return_pct"] = h365.get("predicted_return", 0)
    
    return results


def format_report(results, verbose=False):
    """Format prediction results as a readable report."""
    if "error" in results:
        return f"❌ {results['ticker']}: {results['error']}"
    
    lines = []
    ticker = results["ticker"]
    name = results.get("company_name", ticker)
    price = results["current_price"]
    sector = results["sector"]
    
    overall = results.get("overall_verdict", "N/A")
    year_target = results.get("year_target", "N/A")
    year_return = results.get("year_return_pct", 0)
    
    emoji = VERDICT_EMOJI.get({"BUY": 2, "SELL": 0, "HOLD": 1}.get(overall, 1), "➖")
    
    lines.append(f"**{name}** ({ticker}) — ${price:.2f}")
    lines.append(f"Sector: {sector}")
    lines.append(f"")
    lines.append(f"**Overall: {emoji} {overall}** | Year target: ${year_target:.2f} ({year_return:+.1%})")
    lines.append(f"")
    lines.append(f"**Horizon Breakdown:**")
    
    for h_key in HORIZON_KEYS:
        h = results["horizons"].get(h_key, {})
        if not h:
            continue
        
        verdict = h["verdict"]
        conf = h["confidence"]
        strength = h["strength"]
        ret = h["predicted_return"]
        target = h["predicted_price"]
        days = h["horizon_days"]
        
        v_emoji = VERDICT_EMOJI.get({"BUY": 2, "SELL": 0, "HOLD": 1}.get(verdict, 1), "➖")
        
        if days >= 365:
            horizon_label = f"{days}d (1yr)"
        elif days >= 30:
            horizon_label = f"{days}d ({days//30}mo)"
        else:
            horizon_label = f"{days}d"
        
        lines.append(
            f"  {v_emoji} {h_key:>4}: {verdict} ({strength}) "
            f"| Conf: {conf:.0%} | Target: ${target:.2f} ({ret:+.1%})"
        )
    
    if verbose:
        lines.append(f"")
        lines.append(f"**Probability Detail:**")
        for h_key in HORIZON_KEYS:
            h = results["horizons"].get(h_key, {})
            if not h:
                continue
            probs = h["direction_probs"]
            lines.append(
                f"  {h_key:>4}: SELL {probs['SELL']:.0%} | HOLD {probs['HOLD']:.0%} | BUY {probs['BUY']:.0%}"
            )
    
    return "\n".join(lines)


def format_portfolio_report(results_list):
    """Format multiple ticker predictions as a portfolio summary."""
    lines = ["**📊 Portfolio Analysis**", ""]
    
    buy_list = []
    sell_list = []
    hold_list = []
    
    for r in results_list:
        if "error" in r:
            lines.append(f"❌ {r['ticker']}: {r['error']}")
            continue
        
        overall = r.get("overall_verdict", "HOLD")
        ticker = r["ticker"]
        price = r["current_price"]
        year_target = r.get("year_target", price)
        year_return = r.get("year_return_pct", 0)
        
        entry = f"{ticker}: ${price:.2f} → ${year_target:.2f} ({year_return:+.1%})"
        
        if overall == "BUY":
            buy_list.append(entry)
        elif overall == "SELL":
            sell_list.append(entry)
        else:
            hold_list.append(entry)
    
    if buy_list:
        lines.append("**🔺 BUY:**")
        for e in buy_list:
            lines.append(f"  {e}")
    
    if hold_list:
        lines.append("**➖ HOLD:**")
        for e in hold_list:
            lines.append(f"  {e}")
    
    if sell_list:
        lines.append("**🔻 SELL:**")
        for e in sell_list:
            lines.append(f"  {e}")
    
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    pa = argparse.ArgumentParser()
    pa.add_argument("tickers", nargs="+", help="Ticker symbols")
    pa.add_argument("--ckpt", default=DEFAULT_CKPT, help="Model checkpoint")
    pa.add_argument("--all-horizons", action="store_true", help="Show all horizons")
    pa.add_argument("--verbose", action="store_true", help="Show probabilities")
    pa.add_argument("--portfolio", action="store_true", help="Portfolio summary format")
    pa.add_argument("--json", action="store_true", help="Output raw JSON")
    a = pa.parse_args()
    
    model, feat_mean, feat_std, config = load_model(a.ckpt)
    
    # Fetch macro data once
    macro_cache = fetch_macro_data(period="2y")
    
    all_results = []
    for ticker in a.tickers:
        result = predict_ticker(
            ticker, model, feat_mean, feat_std,
            all_horizons=a.all_horizons,
            macro_cache=macro_cache,
        )
        all_results.append(result)
    
    if a.json:
        print(json.dumps(all_results, indent=2))
    elif a.portfolio and len(all_results) > 1:
        print(format_portfolio_report(all_results))
    else:
        for r in all_results:
            print(format_report(r, verbose=a.verbose))
            print()
