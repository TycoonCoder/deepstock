"""
DeepStock v4 — Yahoo Finance data fetcher
Safe wrappers for yfinance with pandas 3.0 compat.
"""

import time
import math
import yfinance as yf
import pandas as pd


def safe_history(ticker_obj, period="1y", interval="1d"):
    """Safely get history, handling pandas 3.0 MultiIndex cache errors."""
    try:
        hist = ticker_obj.history(period=period, interval=interval)
        if hist is not None and not hist.empty:
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            return hist
    except (ValueError, KeyError) as e:
        if "Cannot set" in str(e) or "_cache" in str(e):
            try:
                symbol = ticker_obj.ticker if hasattr(ticker_obj, 'ticker') else str(ticker_obj)
                hist = yf.download(symbol, period=period, interval=interval, progress=False)
                if hist is not None and not hist.empty:
                    if isinstance(hist.columns, pd.MultiIndex):
                        hist.columns = hist.columns.get_level_values(0)
                    return hist
            except Exception:
                return None
    except Exception:
        return None
    return None


def fetch_stock_data(ticker_str, period="1y", spy_period="1y"):
    """
    Fetch all data for a single ticker.
    Returns dict with: history, info, news, recommendations, insider, spy_history
    """
    result = {
        "ticker": ticker_str,
        "history": None,
        "info": {},
        "news": [],
        "recommendations": None,
        "insider": None,
        "spy_history": None,
        "sector": "Unknown",
        "industry": "Unknown",
        "error": None,
    }

    try:
        t = yf.Ticker(ticker_str)

        # Price history
        result["history"] = safe_history(t, period=period)

        # Info dict (fundamentals + sector)
        try:
            info = t.info or {}
            result["info"] = info
            result["sector"] = info.get("sector", "Unknown") or "Unknown"
            result["industry"] = info.get("industry", "Unknown") or "Unknown"
        except Exception:
            pass

        # News
        try:
            result["news"] = t.news or []
        except Exception:
            pass

        # Recommendations
        try:
            recs = t.recommendations
            if recs is not None and not recs.empty:
                result["recommendations"] = recs
        except Exception:
            pass

        # Insider transactions
        try:
            insider = t.insider_transactions
            if insider is not None and not insider.empty:
                result["insider"] = insider
        except Exception:
            pass

    except Exception as e:
        result["error"] = str(e)
        return result

    # SPY benchmark
    try:
        spy = yf.Ticker("SPY")
        result["spy_history"] = safe_history(spy, period=spy_period)
    except Exception:
        pass

    return result


def batch_fetch(tickers, period="1y", delay=0.5, on_progress=None):
    """Fetch data for multiple tickers with rate limiting."""
    results = {}
    total = len(tickers)
    for i, t in enumerate(tickers):
        data = fetch_stock_data(t, period=period)
        results[t] = data
        if on_progress:
            on_progress(i + 1, total, t, data.get("error"))
        time.sleep(delay)
    return results
