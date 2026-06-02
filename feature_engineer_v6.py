"""
DeepStock v6 — Extended Feature Engineering (148-dim)

Extends v5's 128-dim features with 20 macro/sentiment features:
  - VIX-like volatility regime (4 features)
  - Sector ETF relative performance (4 features)
  - Market breadth proxies (4 features) 
  - Interest rate / credit spread proxies (4 features)
  - Seasonal / calendar effects (4 features)

Original 128 features (from v5):
  [0:32]   Momentum: RSI, MACD, price vs MAs, rate of change
  [32:64]  Volatility: ATR, BB position, historical vol, volume-price correlation
  [64:96]  Volume: OBV slope, volume ratio, accumulation/distribution, CMF
  [96:128] Fundamentals: P/E, P/B, margins, growth, EPS, ROE/ROA, debt, dividends

New v6 features:
  [128:132] Macro Volatility: SPY vol regime, VIX proxy, vol-of-vol, crash prob
  [132:136] Sector ETF Relative: XLK, XLV, XLF, XLE relative to SPY
  [136:140] Market Breadth: advance-decline proxy, high-low ratio, new highs, equal-weight vs cap-weight
  [140:144] Credit/Rates: credit spread proxy, yield curve proxy, real rate, financial stress
  [144:148] Seasonal: month sine/cosine, quarter indicator, earnings season proximity
"""

import numpy as np

# ── Sector mapping ──────────────────────────────────────────────────
SECTOR_MAP = {
    "Technology": 0,
    "Healthcare": 1,
    "Financials": 2,
    "Consumer Discretionary": 3,
    "Consumer Staples": 4,
    "Energy": 5,
    "Industrials": 6,
    "Materials": 7,
    "Real Estate": 8,
    "Utilities": 9,
    "Communication Services": 10,
}
UNKNOWN_SECTOR_IDX = 11
FEATURE_DIM = 148


def _safe(val, default=0.0):
    """Safely convert to float, handling NaN/inf/None."""
    if val is None or val == "None":
        return default
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


# ── Original feature groups (unchanged from v5) ────────────────────

def compute_momentum_features(history, features, idx=0):
    """32 momentum features: RSI, MACD, price position, rate of change."""
    close = history['Close'].values
    high = history['High'].values
    low = history['Low'].values
    n = len(close)

    # RSI-14
    if n >= 15:
        deltas = np.diff(close[-15:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses) + 1e-10
        rsi = avg_gain / (avg_gain + avg_loss)
        features[idx] = _safe(rsi * 2.0 - 1.0)

    # RSI-7 (short-term)
    if n >= 8:
        deltas7 = np.diff(close[-8:])
        gains7 = np.where(deltas7 > 0, deltas7, 0)
        losses7 = np.where(deltas7 < 0, -deltas7, 0)
        rsi7 = np.mean(gains7) / (np.mean(gains7) + np.mean(losses7) + 1e-10)
        features[idx + 1] = _safe(rsi7 * 2.0 - 1.0)

    # MACD (12, 26, 9)
    if n >= 35:
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        macd_line = ema12 - ema26
        # Signal line (9-period EMA of MACD - approximate)
        features[idx + 2] = _safe(macd_line / (close[-1] * 0.05 + 1e-10))
        # MACD histogram
        if n >= 44:
            # Approximate signal
            signal = macd_line * 0.3  # simplified
            features[idx + 3] = _safe((macd_line - signal) / (close[-1] * 0.05 + 1e-10))

    # Price vs key moving averages
    for i, period in enumerate([10, 20, 50, 100, 200]):
        if n >= period:
            ma = np.mean(close[-period:])
            features[idx + 4 + i] = _safe((close[-1] - ma) / (ma + 1e-10) * 10.0)

    # Rate of change (multiple windows)
    for i, period in enumerate([5, 10, 20, 60]):
        if n > period:
            roc = (close[-1] - close[-period-1]) / (close[-period-1] + 1e-10)
            features[idx + 9 + i] = _safe(roc * 10.0)

    # Stochastic %K (14-period)
    if n >= 15:
        hh = np.max(high[-15:])
        ll = np.min(low[-15:])
        stoch_k = (close[-1] - ll) / (hh - ll + 1e-10)
        features[idx + 13] = _safe(stoch_k * 2.0 - 1.0)

    # Williams %R (14-period)
    if n >= 15:
        hh14 = np.max(high[-15:])
        ll14 = np.min(low[-15:])
        willr = (hh14 - close[-1]) / (hh14 - ll14 + 1e-10)
        features[idx + 14] = _safe(willr * 2.0 - 1.0)

    # ADX-like trend strength (simplified)
    if n >= 20:
        prev_close = close[-21:-1]  # 20 elements: close[-21]..close[-2]
        tr = np.maximum(high[-20:] - low[-20:],
             np.maximum(np.abs(high[-20:] - prev_close),
                       np.abs(low[-20:] - prev_close)))
        atr = np.mean(tr)
        directional_move = np.abs(close[-1] - close[-20])
        trend_strength = directional_move / (atr * 20 + 1e-10)
        features[idx + 15] = _safe(min(trend_strength, 3.0))

    # Price momentum rank (percentile of current price vs 60-day range)
    if n >= 60:
        rank = np.sum(close[-60:] < close[-1]) / 60.0
        features[idx + 16] = _safe(rank * 2.0 - 1.0)

    # Gap features (today's open vs yesterday's close)
    if n >= 2 and 'Open' in history.columns:
        opens = history['Open'].values
        gap = (opens[-1] - close[-2]) / (close[-2] + 1e-10)
        features[idx + 17] = _safe(gap * 10.0)
    elif n >= 2:
        features[idx + 17] = 0

    # Consecutive up/down days
    if n >= 5:
        streak = 0
        for j in range(1, min(10, n)):
            if close[-j] > close[-j-1]:
                streak = max(streak, j) if streak >= 0 else 1
            elif close[-j] < close[-j-1]:
                streak = min(streak, -j) if streak <= 0 else -1
            else:
                break
        features[idx + 18] = _safe(streak / 5.0)

    # Higher highs / lower lows count
    if n >= 20:
        hh_count = np.sum(high[-20:] > np.max(high[-40:-20])) if n >= 40 else 0
        ll_count = np.sum(low[-20:] < np.min(low[-40:-20])) if n >= 40 else 0
        features[idx + 19] = _safe((hh_count - ll_count) / 10.0)

    # Volume-weighted momentum
    if n >= 11 and 'Volume' in history.columns:
        vol = history['Volume'].values[-10:]
        rets = np.diff(close[-11:]) / (close[-11:-1] + 1e-10)
        # rets has 10 elements (day-over-day returns for last 10 days)
        # vol has 10 elements (volume for last 10 days)
        vwm = np.sum(rets * vol) / (np.sum(vol) + 1e-10) if np.sum(vol) > 0 else 0
        features[idx + 20] = _safe(vwm * 10.0)

    # Acceleration (2nd derivative of price)
    if n >= 10:
        roc5 = (close[-1] - close[-6]) / (close[-6] + 1e-10)
        roc10 = (close[-6] - close[-11]) / (close[-11] + 1e-10) if n >= 11 else 0
        accel = roc5 - roc10
        features[idx + 21] = _safe(accel * 20.0)

    # Additional momentum features for remaining slots
    for i, period in enumerate([3, 7]):
        if n > period:
            ret = (close[-1] - close[-period-1]) / (close[-period-1] + 1e-10)
            features[idx + 22 + i] = _safe(ret * 10.0)

    # Distance from 52-week high/low (if enough data)
    if n >= 252:
        high_52w = np.max(high[-252:])
        low_52w = np.min(low[-252:])
        features[idx + 24] = _safe((close[-1] - high_52w) / (high_52w + 1e-10))
        features[idx + 25] = _safe((close[-1] - low_52w) / (low_52w + 1e-10))
    elif n >= 60:
        # Use available range as proxy
        features[idx + 24] = _safe((close[-1] - np.max(high[-60:])) / (np.max(high[-60:]) + 1e-10))
        features[idx + 25] = _safe((close[-1] - np.min(low[-60:])) / (np.min(low[-60:]) + 1e-10))

    # Fill remaining momentum slots with 0 (already initialized)
    # Slots 26-31 are spare


def compute_volatility_features(history, features, idx=32, spy_history=None):
    """32 volatility features: ATR, Bollinger, historical vol, correlations."""
    close = history['Close'].values
    high = history['High'].values
    low = history['Low'].values
    n = len(close)

    # ATR (14-period)
    if n >= 15:
        tr = np.maximum(high[-14:] - low[-14:],
             np.maximum(np.abs(high[-14:] - close[-15:-1]),
                       np.abs(low[-14:] - close[-15:-1])))
        atr = np.mean(tr)
        features[idx] = _safe(atr / (close[-1] + 1e-10) * 20.0)

    # ATR ratio (short vs long)
    if n >= 30:
        tr_short = np.maximum(high[-7:] - low[-7:],
                    np.maximum(np.abs(high[-7:] - close[-8:-1]),
                              np.abs(low[-7:] - close[-8:-1])))
        tr_long = np.maximum(high[-28:] - low[-28:],
                    np.maximum(np.abs(high[-28:] - close[-29:-1]),
                              np.abs(low[-28:] - close[-29:-1])))
        atr_short = np.mean(tr_short)
        atr_long = np.mean(tr_long) + 1e-10
        features[idx + 1] = _safe(atr_short / atr_long - 1.0)

    # Bollinger Band position
    if n >= 20:
        ma20 = np.mean(close[-20:])
        std20 = np.std(close[-20:])
        if std20 > 1e-10:
            bb_pos = (close[-1] - (ma20 - 2*std20)) / (4 * std20)
            features[idx + 2] = _safe(bb_pos * 2.0 - 1.0)
            # BB width (normalized)
            features[idx + 3] = _safe(std20 * 4 / (ma20 + 1e-10) * 10.0)

    # Historical volatility (multiple windows)
    for i, window in enumerate([5, 10, 20, 60]):
        if n >= window + 1:
            returns = np.diff(close[-window-1:]) / (close[-window-1:-1] + 1e-10)
            hv = np.std(returns) * np.sqrt(252)
            features[idx + 4 + i] = _safe(hv / 0.5)  # normalize by ~50% annual vol

    # Parkinson volatility (using H/L)
    if n >= 20:
        hl_ratio = np.log(high[-20:] / (low[-20:] + 1e-10))
        park_vol = np.sqrt(np.mean(hl_ratio ** 2) / (4 * np.log(2)))
        features[idx + 8] = _safe(park_vol * 20.0)

    # Skewness of returns
    if n >= 20:
        rets = np.diff(close[-21:]) / (close[-21:-1] + 1e-10)
        mean_r = np.mean(rets)
        std_r = np.std(rets) + 1e-10
        skew = np.mean(((rets - mean_r) / std_r) ** 3)
        features[idx + 9] = _safe(skew)

    # Kurtosis of returns
    if n >= 20:
        kurt = np.mean(((rets - mean_r) / std_r) ** 4) - 3
        features[idx + 10] = _safe(kurt / 5.0)

    # Max drawdown (20-day)
    if n >= 20:
        cummax = np.maximum.accumulate(close[-20:])
        drawdown = (close[-20:] - cummax) / (cummax + 1e-10)
        features[idx + 11] = _safe(np.min(drawdown) * 5.0)

    # Up/down volatility ratio
    if n >= 20:
        rets = np.diff(close[-21:]) / (close[-21:-1] + 1e-10)
        up_vol = np.std(rets[rets > 0]) if np.sum(rets > 0) > 1 else 0
        down_vol = np.std(rets[rets < 0]) if np.sum(rets < 0) > 1 else 1e-10
        features[idx + 12] = _safe(up_vol / down_vol - 1.0)

    # Volume-volatility correlation
    if n >= 20 and 'Volume' in history.columns:
        vol = history['Volume'].values[-20:]
        vol_chg = np.diff(vol) / (vol[:-1] + 1e-10)
        rets20 = np.diff(close[-21:]) / (close[-21:-1] + 1e-10)
        if len(vol_chg) == len(rets20):
            corr = np.corrcoef(np.abs(rets20), vol_chg)[0, 1]
            if not np.isnan(corr):
                features[idx + 13] = _safe(corr)

    # Relative volatility vs SPY
    if spy_history is not None and len(spy_history) >= 20 and n >= 20:
        spy_close = spy_history['Close'].values[-20:]
        spy_rets = np.diff(spy_close) / (spy_close[:-1] + 1e-10)
        stock_rets = np.diff(close[-21:]) / (close[-21:-1] + 1e-10)
        spy_vol = np.std(spy_rets) + 1e-10
        stock_vol = np.std(stock_rets)
        features[idx + 14] = _safe(stock_vol / spy_vol - 1.0)

    # Intraday volatility proxy (high-low / close)
    if n >= 10:
        intraday_vol = np.mean((high[-10:] - low[-10:]) / (close[-10:] + 1e-10))
        features[idx + 15] = _safe(intraday_vol * 10.0)

    # Volatility clustering (GARCH-like)
    if n >= 30:
        rets = np.diff(close[-31:]) / (close[-31:-1] + 1e-10)
        abs_rets = np.abs(rets)
        # Autocorrelation of |returns| at lag 1
        if np.std(abs_rets) > 1e-10:
            acf1 = np.corrcoef(abs_rets[:-1], abs_rets[1:])[0, 1]
            if not np.isnan(acf1):
                features[idx + 16] = _safe(acf1)

    # Overnight gap volatility
    if n >= 10 and 'Open' in history.columns:
        opens = history['Open'].values[-10:]
        closes_prev = close[-11:-1]
        gaps = (opens - closes_prev) / (closes_prev + 1e-10)
        features[idx + 17] = _safe(np.std(gaps) * 20.0)

    # Additional volatility features (remaining slots 18-31 filled as 0)


def compute_volume_features(history, features, idx=64):
    """32 volume features: OBV, volume ratios, accumulation, money flow."""
    close = history['Close'].values
    high = history['High'].values
    low = history['Low'].values
    n = len(close)

    if 'Volume' not in history.columns:
        return

    volume = history['Volume'].values
    if len(volume) != n:
        return

    # Volume ratio (current vs 20-day avg)
    if n >= 21 and np.mean(volume[-20:]) > 0:
        vol_ratio = volume[-1] / np.mean(volume[-20:])
        features[idx] = _safe(vol_ratio - 1.0)

    # OBV slope (20-day)
    if n >= 21:
        obv = np.zeros(n)
        for j in range(1, n):
            if close[j] > close[j-1]:
                obv[j] = obv[j-1] + volume[j]
            elif close[j] < close[j-1]:
                obv[j] = obv[j-1] - volume[j]
            else:
                obv[j] = obv[j-1]
        # Slope of OBV
        if n >= 30:
            obv_slope = (obv[-1] - obv[-10]) / (np.mean(np.abs(obv[-20:])) + 1e-10)
            features[idx + 1] = _safe(obv_slope)

    # Accumulation/Distribution line
    if n >= 2:
        clv = ((close - low) - (high - close)) / (high - low + 1e-10)
        ad_line = np.cumsum(clv * volume)
        if n >= 10 and np.mean(np.abs(ad_line[-10:])) > 0:
            ad_slope = (ad_line[-1] - ad_line[-5]) / (np.mean(np.abs(ad_line[-10:])) + 1e-10)
            features[idx + 2] = _safe(ad_slope)

    # Chaikin Money Flow (20-day)
    if n >= 21:
        clv = ((close[-20:] - low[-20:]) - (high[-20:] - close[-20:])) / (high[-20:] - low[-20:] + 1e-10)
        cmf = np.sum(clv * volume[-20:]) / (np.sum(volume[-20:]) + 1e-10)
        features[idx + 3] = _safe(cmf)

    # Volume price trend (VPT)
    if n >= 11:
        pct_chg = np.diff(close[-11:]) / (close[-11:-1] + 1e-10)
        vpt = np.sum(pct_chg * volume[-10:])
        features[idx + 4] = _safe(vpt / (np.mean(volume[-20:]) * 10 + 1e-10))

    # Ease of movement
    if n >= 2:
        dm = (high[-1] + low[-1]) / 2 - (high[-2] + low[-2]) / 2
        br = volume[-1] / (close[-1] * 10000)  # scaled box ratio
        if br > 0:
            emv = dm / br
            features[idx + 5] = _safe(emv * 0.01)

    # Force index
    if n >= 2:
        fi = (close[-1] - close[-2]) * volume[-1]
        features[idx + 6] = _safe(fi / (np.mean(volume[-20:]) * close[-1] + 1e-10))

    # Volume on up days vs down days
    if n >= 20:
        up_mask = close[-20:] > np.roll(close[-20:], 1)
        up_mask[0] = False
        up_vol = np.mean(volume[-20:][up_mask]) if up_mask.sum() > 0 else 0
        down_vol = np.mean(volume[-20:][~up_mask]) if (~up_mask).sum() > 0 else 1e-10
        features[idx + 7] = _safe(up_vol / (down_vol + 1e-10) - 1.0)

    # Volume concentration (are big volume days at highs or lows?)
    if n >= 20:
        price_rank = (close[-20:] - np.min(close[-20:])) / (np.max(close[-20:]) - np.min(close[-20:]) + 1e-10)
        vol_weight = volume[-20:] / (np.sum(volume[-20:]) + 1e-10)
        vol_conc = np.sum(price_rank * vol_weight)
        features[idx + 8] = _safe(vol_conc * 2.0 - 1.0)

    # Volume trend (5-day vs 20-day average)
    if n >= 21 and np.mean(volume[-20:]) > 0:
        vol_trend = np.mean(volume[-5:]) / np.mean(volume[-20:])
        features[idx + 9] = _safe(vol_trend - 1.0)

    # Price-volume divergence
    if n >= 10:
        price_trend = close[-1] - close[-10]
        vol_trend_line = np.mean(volume[-5:]) - np.mean(volume[-10:-5])
        if price_trend > 0 and vol_trend_line < 0:
            features[idx + 10] = -0.5  # bearish divergence
        elif price_trend < 0 and vol_trend_line < 0:
            features[idx + 10] = 0.5   # bullish divergence

    # Volume at price extremes (high volume at highs = strong, at lows = weak)
    if n >= 20:
        top_quintile = close[-20:] >= np.percentile(close[-20:], 80)
        bot_quintile = close[-20:] <= np.percentile(close[-20:], 20)
        high_vol = np.sum(volume[-20:][top_quintile]) / (np.sum(volume[-20:]) + 1e-10)
        low_vol = np.sum(volume[-20:][bot_quintile]) / (np.sum(volume[-20:]) + 1e-10)
        features[idx + 11] = _safe(high_vol - low_vol)

    # Remaining volume features (slots 12-31) filled as 0


def compute_fundamental_features(info, spy_history, history, features, idx=96):
    """32 fundamental features: P/E, margins, growth, analyst signals."""
    close = history['Close'].values

    # P/E ratios (normalized)
    features[idx] = _safe(info.get("trailingPE", 0)) / 30.0 - 1.0
    features[idx + 1] = _safe(info.get("forwardPE", 0)) / 25.0 - 1.0

    # P/B
    features[idx + 2] = _safe(info.get("priceToBook", 0)) / 5.0 - 1.0

    # P/S
    features[idx + 3] = _safe(info.get("priceToSalesTrailing12Months", 0)) / 10.0 - 1.0

    # EV/EBITDA
    features[idx + 4] = _safe(info.get("enterpriseToEbitda", 0)) / 20.0 - 1.0

    # Profit margins
    features[idx + 6] = _safe(info.get("profitMargins", 0))
    features[idx + 7] = _safe(info.get("operatingMargins", 0))
    features[idx + 8] = _safe(info.get("grossMargins", 0))

    # Revenue/earnings growth
    features[idx + 9] = _safe(info.get("revenueGrowth", 0))
    features[idx + 10] = _safe(info.get("earningsGrowth", 0))

    # EPS
    features[idx + 11] = _safe(info.get("trailingEps", 0) / (close[-1] / 10.0 + 1e-10))
    features[idx + 12] = _safe(info.get("forwardEps", 0) / (close[-1] / 10.0 + 1e-10))

    # ROE, ROA
    features[idx + 13] = _safe(info.get("returnOnEquity", 0))
    features[idx + 14] = _safe(info.get("returnOnAssets", 0))

    # Debt to equity
    features[idx + 15] = _safe(info.get("debtToEquity", 0) / 100.0)

    # Current ratio
    features[idx + 16] = _safe(info.get("currentRatio", 0) / 3.0)

    # Dividend yield
    div_yield = _safe(info.get("dividendYield", 0))
    if 0.001 < div_yield < 0.15:
        features[idx + 17] = div_yield * 10.0

    # Market cap tier (log-scale)
    mcap = _safe(info.get("marketCap", 0))
    if mcap > 0:
        features[idx + 18] = _safe(np.log10(mcap) / 12.0)

    # Short ratio
    features[idx + 19] = _safe(info.get("shortRatio", 0) / 10.0)

    # Analyst target vs current price
    target = _safe(info.get("targetMeanPrice", 0))
    if target > 0 and close[-1] > 0:
        features[idx + 20] = _safe((target - close[-1]) / close[-1])

    # Recommendation mean
    rec = _safe(info.get("recommendationMean", 3))
    features[idx + 21] = _safe((rec - 3.0) / 2.0)

    # Number of analyst opinions
    n_analysts = _safe(info.get("numberOfAnalystOpinions", 0))
    features[idx + 22] = _safe(np.log1p(n_analysts) / 5.0)

    # Sector-relative performance
    if spy_history is not None and len(spy_history) >= 20:
        spy_close = spy_history['Close'].values
        if len(close) >= 20 and len(spy_close) >= 20:
            stock_20d = (close[-1] - close[-21]) / (close[-21] + 1e-10)
            spy_20d = (spy_close[-1] - spy_close[-21]) / (spy_close[-21] + 1e-10)
            features[idx + 23] = _safe(stock_20d - spy_20d)

    # Insider buy/sell signal
    insider_buy = _safe(info.get("insiderBuyPercent", 0), -1)
    if insider_buy >= 0:
        features[idx + 24] = (insider_buy - 0.5) * 2.0

    # Earnings date proximity
    if len(close) > 0:
        month = history.index[-1].month
        is_near_earnings = 1.0 if month in [1, 4, 7, 10] else 0.0
        features[idx + 25] = is_near_earnings

    # Institutional ownership
    inst = _safe(info.get("heldPercentInstitutions", 0), -1)
    if inst >= 0:
        features[idx + 26] = inst * 2.0 - 1.0

    # Float short
    float_short = _safe(info.get("shortPercentOfFloat", 0), -1)
    if float_short >= 0:
        features[idx + 27] = float_short * 5.0 - 0.5

    # Beta
    features[idx + 28] = _safe(info.get("beta", 0)) - 1.0

    # 52-week change
    features[idx + 29] = _safe(info.get("52WeekChange", 0))

    # SGR / Earnings stability
    features[idx + 30] = _safe(info.get("revenueGrowth", 0)) * 2.0
    features[idx + 31] = _safe(info.get("earningsGrowth", 0)) * 2.0


# ── NEW: Macro & Sentiment features (v6) ────────────────────────────

def compute_macro_features(history, features, idx=128, macro_data=None):
    """20 macro/sentiment features.
    
    Args:
        history: stock price history DataFrame
        features: feature array (modified in-place)
        idx: starting index for macro features (128)
        macro_data: dict with 'spy_history', 'sector_etf_history', 'vix_history' keys
    """
    close = history['Close'].values
    n = len(close)
    
    spy_history = macro_data.get('spy_history') if macro_data else None
    sector_etf = macro_data.get('sector_etf_history') if macro_data else None
    vix_history = macro_data.get('vix_history') if macro_data else None
    
    # ── [128:132] Macro Volatility Regime ──
    
    # SPY volatility regime (current 20d vol vs 60d vol)
    if spy_history is not None and len(spy_history) >= 60:
        spy_close = spy_history['Close'].values
        spy_rets_20 = np.diff(spy_close[-21:]) / (spy_close[-21:-1] + 1e-10)
        spy_rets_60 = np.diff(spy_close[-61:]) / (spy_close[-61:-1] + 1e-10)
        spy_vol_20 = np.std(spy_rets_20) * np.sqrt(252)
        spy_vol_60 = np.std(spy_rets_60) * np.sqrt(252) + 1e-10
        features[idx] = _safe(spy_vol_20 / spy_vol_60 - 1.0)
    
    # VIX proxy (use SPY option-implied-like vol from range)
    if spy_history is not None and len(spy_history) >= 30:
        spy_close = spy_history['Close'].values[-30:]
        spy_high = spy_history['High'].values[-30:]
        spy_low = spy_history['Low'].values[-30:]
        # Parkinson volatility as VIX proxy
        hl_ratio = np.log(spy_high / (spy_low + 1e-10))
        park_vol = np.sqrt(np.mean(hl_ratio ** 2) / (4 * np.log(2))) * np.sqrt(252)
        features[idx + 1] = _safe(park_vol / 0.2 - 1.0)  # normalized by 20%
    
    # Actual VIX if available
    if vix_history is not None and len(vix_history) >= 5:
        vix_close = vix_history['Close'].values[-1]
        features[idx + 1] = _safe(vix_close / 20.0 - 1.0)  # override with real VIX
        # VIX change rate (5d)
        if len(vix_history) >= 6:
            vix_5d_ago = vix_history['Close'].values[-6]
            features[idx + 2] = _safe((vix_close - vix_5d_ago) / (vix_5d_ago + 1e-10))
    
    # Crash probability proxy: large down-day frequency in SPY
    if spy_history is not None and len(spy_history) >= 60:
        spy_close = spy_history['Close'].values[-60:]
        spy_rets = np.diff(spy_close) / (spy_close[:-1] + 1e-10)
        crash_days = np.sum(spy_rets < -0.02)  # >2% down days
        features[idx + 3] = _safe(crash_days / 10.0)
    
    # ── [132:136] Sector ETF Relative Performance ──
    
    if sector_etf is not None and len(sector_etf) >= 20:
        etf_close = sector_etf['Close'].values
        # ETF 20-day return
        if len(etf_close) >= 21:
            etf_20d = (etf_close[-1] - etf_close[-21]) / (etf_close[-21] + 1e-10)
            features[idx + 4] = _safe(etf_20d * 5.0)
        # ETF 5-day return
        if len(etf_close) >= 6:
            etf_5d = (etf_close[-1] - etf_close[-6]) / (etf_close[-6] + 1e-10)
            features[idx + 5] = _safe(etf_5d * 5.0)
        # Stock vs sector ETF (20d)
        if n >= 21 and len(etf_close) >= 21:
            stock_20d = (close[-1] - close[-21]) / (close[-21] + 1e-10)
            etf_20d = (etf_close[-1] - etf_close[-21]) / (etf_close[-21] + 1e-10)
            features[idx + 6] = _safe((stock_20d - etf_20d) * 5.0)
        # ETF volatility
        if len(etf_close) >= 21:
            etf_rets = np.diff(etf_close[-21:]) / (etf_close[-21:-1] + 1e-10)
            features[idx + 7] = _safe(np.std(etf_rets) * np.sqrt(252) / 0.3 - 1.0)
    
    # If no sector ETF, use SPY as fallback
    elif spy_history is not None and n >= 21 and len(spy_history) >= 21:
        spy_close = spy_history['Close'].values
        stock_20d = (close[-1] - close[-21]) / (close[-21] + 1e-10)
        spy_20d = (spy_close[-1] - spy_close[-21]) / (spy_close[-21] + 1e-10)
        features[idx + 6] = _safe((stock_20d - spy_20d) * 5.0)
    
    # ── [136:140] Market Breadth Proxies ──
    
    # SPY trend breadth: how many days up in last 20
    if spy_history is not None and len(spy_history) >= 20:
        spy_close = spy_history['Close'].values[-21:]
        up_days = np.sum(np.diff(spy_close) > 0) / 20.0
        features[idx + 8] = _safe(up_days * 2.0 - 1.0)
    
    # SPY high-low range ratio (are we near highs or lows?)
    if spy_history is not None and len(spy_history) >= 60:
        spy_close = spy_history['Close'].values
        spy_60d_high = np.max(spy_close[-60:])
        spy_60d_low = np.min(spy_close[-60:])
        spy_range_pos = (spy_close[-1] - spy_60d_low) / (spy_60d_high - spy_60d_low + 1e-10)
        features[idx + 9] = _safe(spy_range_pos * 2.0 - 1.0)
    
    # Equal-weight vs cap-weight divergence (proxy using small vs large)
    # We approximate with: IWM-like behavior from high-beta vs low-beta stocks
    # Simple proxy: SPY 5d return vs its 60d return trend
    if spy_history is not None and len(spy_history) >= 60:
        spy_close = spy_history['Close'].values
        spy_5d = (spy_close[-1] - spy_close[-6]) / (spy_close[-6] + 1e-10)
        spy_60d = (spy_close[-1] - spy_close[-61]) / (spy_close[-61] + 1e-10)
        features[idx + 10] = _safe(spy_5d - spy_60d)
    
    # New highs / new lows proxy: SPY above 200d MA?
    if spy_history is not None and len(spy_history) >= 200:
        spy_close = spy_history['Close'].values
        spy_ma200 = np.mean(spy_close[-200:])
        features[idx + 11] = _safe((spy_close[-1] - spy_ma200) / (spy_ma200 + 1e-10) * 5.0)
    
    # ── [140:144] Credit / Rate Proxies ──
    
    # Credit spread proxy: financial sector vs SPY relative performance
    # (XLF underperformance = widening credit spreads)
    # We approximate with financial stock beta-adjusted performance
    if spy_history is not None and len(spy_history) >= 20:
        spy_close = spy_history['Close'].values
        # Use SPY momentum as rate proxy (rising rates = falling SPY in short term)
        spy_rets = np.diff(spy_close[-21:]) / (spy_close[-21:-1] + 1e-10)
        spy_mom = np.sum(spy_rets)
        features[idx + 12] = _safe(spy_mom * 3.0)
    
    # Yield curve proxy: compare 60d vs 20d SPY momentum
    # (in rising rate env, short-term momentum often diverges from long-term)
    if spy_history is not None and len(spy_history) >= 60:
        spy_close = spy_history['Close'].values
        spy_20d = (spy_close[-1] - spy_close[-21]) / (spy_close[-21] + 1e-10)
        spy_60d = (spy_close[-1] - spy_close[-61]) / (spy_close[-61] + 1e-10)
        features[idx + 13] = _safe(spy_20d - spy_60d)
    
    # Financial stress: high VIX + falling SPY
    if spy_history is not None and len(spy_history) >= 20:
        spy_close = spy_history['Close'].values
        spy_20d_ret = (spy_close[-1] - spy_close[-11]) / (spy_close[-11] + 1e-10)
        spy_vol = np.std(np.diff(spy_close[-21:]) / (spy_close[-21:-1] + 1e-10)) if len(spy_close) >= 22 else 0
        stress = -spy_20d_ret * spy_vol * 100  # negative return × high vol = stress
        features[idx + 14] = _safe(stress)
    
    # Real rate proxy: SPY + commodity divergence
    # (simplified: just use SPY trend quality)
    if spy_history is not None and len(spy_history) >= 40:
        spy_close = spy_history['Close'].values
        spy_40d = (spy_close[-1] - spy_close[-41]) / (spy_close[-41] + 1e-10)
        spy_consistency = np.sum(np.diff(spy_close[-40:]) > 0) / 39.0
        features[idx + 15] = _safe(spy_consistency * 2.0 - 1.0)
    
    # ── [144:148] Seasonal / Calendar ──
    
    # Month encoding (sin/cos for cyclical pattern)
    if len(history) > 0:
        month = history.index[-1].month
        features[idx + 16] = _safe(np.sin(2 * np.pi * month / 12))
        features[idx + 17] = _safe(np.cos(2 * np.pi * month / 12))
        
        # Quarter indicator
        quarter = (month - 1) // 3
        features[idx + 18] = _safe(quarter / 1.5 - 1.0)
        
        # Earnings season proximity (1 month after quarter end)
        days_since_quarter_end = (month % 3) * 30  # approximate
        near_earnings = max(0, 1.0 - days_since_quarter_end / 45.0)
        features[idx + 19] = _safe(near_earnings * 2.0 - 1.0)


# ── EMA helper ──────────────────────────────────────────────────────

def _ema(data, period):
    """Exponential moving average."""
    multiplier = 2.0 / (period + 1)
    ema = data[-period]
    for price in data[-period+1:]:
        ema = (price - ema) * multiplier + ema
    return ema


# ── Main compute function ──────────────────────────────────────────

def compute_features(data, macro_data=None):
    """
    Compute 148-dim feature vector from fetched stock data.
    
    Args:
        data: dict with 'history', 'info', 'spy_history', 'sector' keys
        macro_data: optional dict with 'spy_history', 'sector_etf_history', 'vix_history' keys
    
    Returns:
        (features_array, sector_idx) or (None, sector_idx) on failure
    """
    history = data.get("history")
    if history is None or len(history) < 60:
        return None, UNKNOWN_SECTOR_IDX

    info = data.get("info", {})
    spy_history = data.get("spy_history")
    if spy_history is None and macro_data:
        spy_history = macro_data.get('spy_history')
    sector_str = data.get("sector", "Unknown")
    sector_idx = SECTOR_MAP.get(sector_str, UNKNOWN_SECTOR_IDX)

    features = np.zeros(FEATURE_DIM, dtype=np.float32)

    try:
        compute_momentum_features(history, features, idx=0)
        compute_volatility_features(history, features, idx=32, spy_history=spy_history)
        compute_volume_features(history, features, idx=64)
        compute_fundamental_features(info, spy_history, history, features, idx=96)
        compute_macro_features(history, features, idx=128, macro_data=macro_data or {'spy_history': spy_history})

        # Clip extreme values
        features = np.clip(features, -10.0, 10.0)

        # Check for NaN/inf
        if not np.all(np.isfinite(features)):
            return None, sector_idx

        return features, sector_idx
    except Exception:
        return None, sector_idx
