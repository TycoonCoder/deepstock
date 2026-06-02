"""
DeepStock v7 — Live Data Fetcher & Feature Pipeline

Fetches real-time data from Yahoo Finance, computes the 148-dim feature vector,
and returns everything needed for inference.

Usage:
    from live_fetcher import fetch_live_features
    features, sector_idx, current_price, data = fetch_live_features("NVDA")
"""

import os
import time
import numpy as np
import yfinance as yf
from data_fetcher import fetch_stock_data, safe_history
from feature_engineer_v6 import compute_features, SECTOR_MAP, UNKNOWN_SECTOR_IDX, FEATURE_DIM


# Sector ETF mapping for macro features
SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Communication Services": "XLC",
}

# Cache macro data for 4 hours (SPY, VIX don't change much intraday)
_cache = {
    "spy_history": None,
    "vix_history": None,
    "sector_etfs": {},
    "timestamp": 0,
}
_CACHE_TTL = 4 * 3600  # 4 hours


def _fetch_macro_data(sector_name="Unknown"):
    """Fetch SPY, VIX, and sector ETF data. Cached for 4 hours."""
    now = time.time()
    cache_age = now - _cache["timestamp"]
    
    if cache_age < _CACHE_TTL and _cache["spy_history"] is not None:
        # Cache is fresh
        sector_etf = _cache["sector_etfs"].get(sector_name)
        return {
            "spy_history": _cache["spy_history"],
            "vix_history": _cache["vix_history"],
            "sector_etf_history": sector_etf,
        }
    
    print("Fetching macro data (SPY, VIX, sector ETFs)...", flush=True)
    
    # Fetch SPY
    try:
        spy = yf.Ticker("SPY")
        spy_hist = safe_history(spy, period="1y")
        _cache["spy_history"] = spy_hist
    except Exception as e:
        print(f"  SPY fetch error: {e}", flush=True)
        spy_hist = _cache["spy_history"]  # use stale cache
    
    # Fetch VIX
    try:
        vix = yf.Ticker("^VIX")
        vix_hist = safe_history(vix, period="6mo")
        _cache["vix_history"] = vix_hist
    except Exception as e:
        print(f"  VIX fetch error: {e}", flush=True)
        vix_hist = _cache["vix_history"]
    
    # Fetch sector ETF if needed
    sector_etf = None
    etf_ticker = SECTOR_ETF_MAP.get(sector_name)
    if etf_ticker:
        cached_etf = _cache["sector_etfs"].get(sector_name)
        if cached_etf is None or cache_age >= _CACHE_TTL:
            try:
                etf = yf.Ticker(etf_ticker)
                sector_etf = safe_history(etf, period="6mo")
                _cache["sector_etfs"][sector_name] = sector_etf
            except Exception as e:
                print(f"  {etf_ticker} fetch error: {e}", flush=True)
                sector_etf = _cache["sector_etfs"].get(sector_name)
        else:
            sector_etf = cached_etf
    
    _cache["timestamp"] = now
    
    return {
        "spy_history": spy_hist,
        "vix_history": vix_hist,
        "sector_etf_history": sector_etf,
    }


def fetch_live_features(ticker, use_cache=True):
    """
    Fetch live data and compute features for a single ticker.
    
    Args:
        ticker: Stock ticker string (e.g. "NVDA")
        use_cache: Whether to cache macro data (default True)
    
    Returns:
        dict with:
            features: numpy array (148,) or None on failure
            sector_idx: int
            sector_name: str
            current_price: float (latest close)
            data: raw data dict from fetch_stock_data
            info: info dict from yfinance
            error: str or None
    """
    result = {
        "features": None,
        "sector_idx": UNKNOWN_SECTOR_IDX,
        "sector_name": "Unknown",
        "current_price": None,
        "data": None,
        "info": {},
        "error": None,
    }
    
    try:
        # Fetch stock data (1y history for feature computation)
        print(f"Fetching {ticker}...", flush=True)
        data = fetch_stock_data(ticker, period="1y", spy_period="1y")
        result["data"] = data
        result["info"] = data.get("info", {})
        
        if data.get("error"):
            result["error"] = f"Fetch error: {data['error']}"
            return result
        
        history = data.get("history")
        if history is None or len(history) < 60:
            result["error"] = f"Insufficient history ({len(history) if history is not None else 0} days, need 60)"
            return result
        
        # Current price
        close = history['Close'].values
        result["current_price"] = float(close[-1])
        
        # Sector
        sector_name = data.get("sector", "Unknown") or "Unknown"
        result["sector_name"] = sector_name
        result["sector_idx"] = SECTOR_MAP.get(sector_name, UNKNOWN_SECTOR_IDX)
        
        # Macro data
        macro_data = _fetch_macro_data(sector_name) if use_cache else {
            "spy_history": data.get("spy_history"),
            "vix_history": None,
            "sector_etf_history": None,
        }
        
        # Also attach spy_history to data if not present
        if data.get("spy_history") is None:
            data["spy_history"] = macro_data.get("spy_history")
        
        # Compute features
        features, sector_idx = compute_features(data, macro_data=macro_data)
        result["features"] = features
        result["sector_idx"] = sector_idx
        
        if features is None:
            result["error"] = "Feature computation failed"
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def fetch_batch_features(tickers, delay=0.5):
    """Fetch features for multiple tickers with rate limiting."""
    results = {}
    for i, ticker in enumerate(tickers):
        print(f"[{i+1}/{len(tickers)}] ", end="", flush=True)
        results[ticker] = fetch_live_features(ticker)
        if i < len(tickers) - 1:
            time.sleep(delay)
    return results


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    result = fetch_live_features(ticker)
    
    if result["error"]:
        print(f"\nError: {result['error']}")
    else:
        print(f"\n{'='*50}")
        print(f"Ticker: {ticker}")
        print(f"Sector: {result['sector_name']} (idx={result['sector_idx']})")
        print(f"Price: ${result['current_price']:.2f}")
        print(f"Features: {result['features'].shape} (non-zero: {np.count_nonzero(result['features'])})")
        print(f"Feature range: [{result['features'].min():.3f}, {result['features'].max():.3f}]")
