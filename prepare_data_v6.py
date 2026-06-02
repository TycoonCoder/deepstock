"""
DeepStock v6 — Data Collection & Multi-Horizon Label Generation

Key changes from v5:
 1. 6 horizons: 1d, 5d, 30d, 90d, 180d, 365d
 2. 148-dim features (128 original + 20 macro/sentiment)
 3. Macro data: SPY, sector ETFs, VIX fetched alongside stock data
 4. More tickers (~500+) for better coverage
 5. 5y history + 1y forward for 365d horizon labels
"""

import os
import sys
import time
import json
import math
import numpy as np
import torch
from datetime import datetime, timedelta
from collections import defaultdict

from data_fetcher import fetch_stock_data, safe_history
from feature_engineer_v6 import compute_features, SECTOR_MAP, UNKNOWN_SECTOR_IDX, FEATURE_DIM
from model_v6 import HORIZONS, HORIZON_THRESHOLDS, NUM_SECTORS, HORIZON_KEYS
import yfinance as yf

# Expanded ticker universe (~800+ tickers across 11 sectors)
TICKER_UNIVERSE = {
 "Technology": [
 # Large cap
 "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSM", "AVGO", "ORCL", "ADBE",
 "CRM", "INTC", "AMD", "QCOM", "TXN", "IBM", "NOW", "INTU", "MU", "AMAT",
 # Mid cap
 "LRCX", "KLAC", "SNPS", "CDNS", "ADSK", "FTNT", "PANW", "CRWD", "DDOG", "MDB",
 "NET", "ZS", "BILL", "PLTR", "SHOP", "SQ", "COIN", "SNOW", "OKTA", "ZI",
 "PATH", "TTD", "TWLO", "DOCU", "VEEV", "HUBS", "PTC", "GDDY", "DBX", "BOX",
 "RNG", "NTAP", "CYBR", "SMCI", "MSTR", "ANET", "MRVL", "ON", "IT", "WIT",
 "INFY", "CTSH", "ACN", "FIS", "FISV", "GPN", "KEYS", "GLW", "JNPR", "STX",
 # Small cap / growth
 "RIVN", "S", "ZS", "ESTC", "AFRM", "RBLX", "BMBL", "HOOD", "SOFI", "UPST",
 "LCID", "PSNY", "AI", "RKLB", "JOBY", "RDW", "LUNR", "ASTS", "IONQ", "QMCO",
 "DELL", "HPQ", "HPE", "VMW", "PSTG", "NTNX", "SWI", "SOLR", "TVTK", "KYMR",
 ],
 "Healthcare": [
 # Large cap
 "JNJ", "UNH", "LLY", "PFE", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY",
 "AMGN", "GILD", "CVS", "CI", "HUM", "REGN", "VRTX", "BIIB", "MRNA", "AZN",
 # Mid cap
 "ISRG", "SYK", "BSX", "EW", "DXCM", "ILMN", "ALNY", "VTRS", "TEVA", "BNTX",
 "ALKS", "HALO", "BCRX", "EXEL", "IMMR", "INSP", "ICLR", "QDEL", "AXSM", "KRYS",
 "TBPH", "DCPH", "CTMX", "ARQT", "SDC", "NVO", "ROIV", "LNKB", "RDNT", "RPRX",
 # More coverage
 "ZTS", "ELV", "CNC", "ELAN", "VTRS", "MRK", "BAX", "BDX", "COO", "WST",
 "PODD", "TECH", "NTRA", "MYGN", "TWST", "ATRC", "PRCT", "VRDN", "CRSP", "NTLA",
 "BEAM", "EDIT", "SDGR", "RXRX", "ABOS", "IMVT", "ADPT", "DNA", "GDRX", "HIMS",
 ],
 "Financials": [
 # Large cap
 "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "BLK", "SCHW",
 "AXP", "C", "PNC", "USB", "COF", "BK", "STT", "TROW", "ICE", "MCO",
 "SPGI", "MSCI", "NDAQ", "CME", "AFL", "ALL", "MET", "PRU", "AIG", "PGR",
 # Mid cap
 "TRV", "CB", "AON", "MMC", "FITB", "RF", "HBAN", "KEY", "MTB", "ZION",
 "EWBC", "CMA", "PNFP", "BOKF", "FHN", "WBS", "PB", "SNV", "FCNCA", "TFC",
 "DFS", "FDS", "WRB", "EVR", "LAZ", "PJT", "SF", "TW", "STEP", "VIRT",
 # Fintech / digital
 "PYPL", "SQ", "HOOD", "SOFI", "AFRM", "UPST", "PATH", "FISV", "GPN", "FIS",
 "FLT", "WEX", "CPRT", "JKHY", "ACI", "EEX", "APLS", "OPRT", "VIAV", "LC",
 ],
 "Consumer Discretionary": [
 # Large cap
 "TSLA", "HD", "NKE", "MCD", "SBUX", "LOW", "TJX", "BKNG", "ABNB", "MAR",
 "CMG", "YUM", "ROST", "DLTR", "ETSY", "RCL", "CCL", "LULU", "TGT", "FIVE",
 # Mid cap
 "BURL", "ROL", "ULTA", "DRI", "DPZ", "EAT", "WING", "PLAY", "LFUS", "BAND",
 "STKS", "CHUY", "KRUS", "LOCO", "TAST", "W", "RH", "WSM", "BBY", "KSS",
 "JWN", "GPS", "ANF", "GES", "RL", "COH", "TPR", "PVH", "LEVI", "GIL",
 # More coverage
 "TSLA", "GM", "F", "STLA", "TM", "HMC", "RIVN", "LCID", "CAR", "VRNT",
 "DKS", "FL", "BBWI", "BKE", "ASO", "SMPL", "BOOT", "FVRR", "THO", "WGO",
 "SKX", "DECK", "CROX", "KTB", "PVH", "URBN", "AEO", "CHS", "SIG", "TIF",
 ],
 "Consumer Staples": [
 # Large cap
 "PG", "KO", "PEP", "COST", "PM", "MO", "MDLZ", "CL", "KMB", "GIS",
 "STZ", "WBA", "EL", "CAG", "HSY", "SJM", "CLX", "K", "CPB", "CHD",
 # Mid/Small cap
 "USFD", "SPTN", "MED", "SMPL", "POST", "LANC", "BGS", "FDP", "WBR", "MKC",
 "HRL", "BF-B", "DEO", "BUD", "TSN", "HSH", "ACI", "WRBY", "OLLI", "DG",
 "DLTR", "WMT", "BJ", "PSMT", "GO", "TAP", "SAM", "STKL", "PLNT", "FFMR",
 "NWFI", "VLGEA", "KR", "ACI", "INGR", "LWAY", "SMGB", "FARM", "NAFS", "VITL",
 ],
 "Energy": [
 # Large cap
 "XOM", "CVX", "COP", "SLB", "EOG", "OXY", "MPC", "VLO", "PXD", "WMB",
 "OKE", "TRGP", "KMI", "ENB", "ET", "WES", "HAL", "BKR", "FANG", "DVN",
 # Mid cap
 "MMP", "CEQP", "PAGP", "AM", "HES", "MRO", "MGY", "PR", "WTI", "FSLR",
 "ENPH", "SEDG", "RUN", "BE", "NOV", "NEX", "CWEN", "AY", "OEG", "CCJ",
 "SU", "IMO", "CVE", "AR", "COG", "EQT", "SWN", "RRC", "APA", "CLR",
 # More coverage
 "DVN", "CVE", "PAA", "SUN", "HEP", "NGL", "GEL", "MMP", "OXSQ", "AMLP",
 "BP", "SHEL", "TTE", "EQNR", "CNQ", "SU", "PBR", "VALE", "E", "DINO",
 "CLF", "TECK", "MTRN", "GPRE", "RENW", "ICLN", "PBW", "QCLN", "NLR", "URNM",
 ],
 "Industrials": [
 # Large cap
 "CAT", "HON", "UPS", "RTX", "BA", "GE", "MMM", "LMT", "NOC", "DE",
 "UNP", "FDX", "NSC", "CSX", "EMR", "ETN", "ITW", "PH", "CMI", "PCAR",
 # Mid cap
 "GNRC", "IR", "XYL", "DOV", "ROP", "TT", "IEX", "POOL", "LII", "AOS",
 "TDG", "HEI", "TDY", "CHRW", "ROK", "JCI", "CARR", "OTIS", "NDSN", "WAB",
 "HWM", "ALLE", "BLD", "MAS", "FBIN", "TREX", "AZZ", "WMS", "EXP", "SUM",
 # More coverage
 "LHX", "GD", "BJX", "FLR", "JEC", "ACM", "PWR", "MASI", "BKR", "WFSL",
 "PAYX", "VRSK", "CTAS", "REZI", "SWK", "CUBE", "PKG", "GWW", "FAST", "WCC",
 "WHD", "AGCO", "CNHI", "DECK", "ALIT", "BFS", "HLIO", "PGTI", "SWK", "KNL",
 ],
 "Materials": [
 # Large cap
 "LIN", "APD", "ECL", "SHW", "FCX", "NEM", "NUE", "DOW", "DD", "CE",
 "EMN", "ALB", "IFF", "FMC", "MOS", "CF", "VMC", "MLM", "AVY", "BALL",
 # Mid/Small cap
 "MP", "GOLD", "HL", "PAAS", "CDE", "SSRM", "SILV", "MGA", "TSE", "CC",
 "AVD", "FUL", "OLIN", "SEAL", "HWKN", "KOP", "ASH", "CMP", "HLIO", "RXO",
 # More coverage
 "NTR", "MOSAIC", "FNV", "AEM", "WPM", "GDX", "SLV", "IYM", "XLB", "VALE",
 "RIO", "BHP", "GLNCY", "SQM", "LTHM", "ALTM", "LAC", "TMRC", "MP", "USAU",
 "STLD", "CLF", "AKS", "ATI", "CRS", "WSM", "KRA", "ECVT", "TRN", "BECN",
 ],
 "Real Estate": [
 # Large cap
 "AMT", "PLD", "CCI", "EQIX", "SPG", "O", "PSA", "WELL", "DLR", "SBAC",
 "VICI", "EQR", "AVB", "ESS", "ARE", "OHI", "VNO", "BXP", "SLG", "MAA",
 # Mid cap
 "UDR", "KIM", "REG", "WY", "WPC", "NNN", "ADC", "EPRT", "CUBE", "FCPT",
 "EXR", "STAG", "GLPI", "DOC", "PEAK", "VTR", "SBRA", "INCR", "CLDT", "CHPE",
 # More coverage
 "HST", "XHR", "DRH", "LHO", "PK", "AAL", "MGP", "IGR", "AIRC", "DEI",
 "CUZ", "ESRT", "HIW", "JBSS", "GDDYY", "LAND", "NTST", "RWD", "AANR", "ARR",
 "AGNC", "NLY", "TWO", "MTGE", "EFC", "PMTS", "PMT", "NYMT", "ORC", "DX",
 ],
 "Utilities": [
 # Large cap
 "NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "PCG", "PEG",
 "WEC", "ES", "ED", "DTE", "PPL", "FE", "AEE", "ETR", "CNP", "AWK",
 # Mid cap
 "ATO", "NI", "PNW", "EIX", "PNM", "LNT", "AGR", "CEG", "VST", "NRG",
 "WTRG", "SJI", "OGE", "AQN", "ENIA", "POR", "IDA", "BKH", "AVA", "NWE",
 # More coverage
 "AES", "CNP", "CPK", "HE", "OGE", "PAM", "SOR", "TAC", "WTRG", "YORW",
 "AWK", "WTRG", "SJW", "CTWS", "YORW", "AWR", "CWT", "ARTNA", "MSEX", "PNW",
 "BKH", "OGE", "UTL", "CWCO", "AWR", "NWE", "POR", "AQN", "TAC", "ORAN",
 ],
 "Communication Services": [
 # Large cap
 "GOOG", "DIS", "NFLX", "CMCSA", "T", "VZ", "TMUS", "EA", "TTWO", "WBD",
 "PARA", "OMC", "IPG", "LYV", "TKO", "MTCH", "BCE", "TU", "SNAP", "ROKU",
 # Mid/Small cap
 "CHTR", "TME", "IQ", "SPOT", "Z", "GRND", "ANGI", "WARA", "RDDT", "DUOL",
 "META", "PINX", "STRM", "SLVM", "CURI", "JCOM", "COMBR", "VOD", "NTES", "BIDU",
 # More coverage
 "FOX", "FOXA", "WBD", "LBRCE", "LBRCK", "LSXMA", "LSXMK", "BATRA", "BATRK",
 "SSP", "TSIA", "BCOW", "CCR", "BCEI", "NSIT", "NXST", "TV", "SSP", "TVTY",
 "SNY", "VKTX", "NVO", "PTC", "ILMN", "SWAV", "SNDL", "CRON", "CGC", "ACB",
 ],
}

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

HORIZON_DAYS = list(HORIZONS.values())
HORIZON_KEYS_LOCAL = list(HORIZONS.keys())


def get_label_for_return(ret, horizon_key):
    """Classify a return into BUY/HOLD/SELL using horizon-adaptive thresholds."""
    sell_thresh, buy_thresh = HORIZON_THRESHOLDS[horizon_key]
    if ret < -sell_thresh:
        return 0  # SELL
    elif ret > buy_thresh:
        return 2  # BUY
    else:
        return 1  # HOLD


def compute_multihorizon_labels(close_prices, date_idx):
    """
    Compute labels for all 6 horizons.
    Returns: labels, returns, valid (each list of 6 items)
    """
    labels = [1] * 6
    returns = [0.0] * 6
    valid = [False] * 6

    current_price = close_prices[date_idx]

    for h_idx, (h_key, h_days) in enumerate(zip(HORIZON_KEYS_LOCAL, HORIZON_DAYS)):
        future_idx = date_idx + h_days
        if future_idx < len(close_prices):
            future_price = close_prices[future_idx]
            ret = (future_price - current_price) / (current_price + 1e-10)
            labels[h_idx] = get_label_for_return(ret, h_key)
            returns[h_idx] = ret
            valid[h_idx] = True

    return labels, returns, valid


def collect_training_data(
    max_tickers=None,
    history_period="6y",
    min_samples_per_ticker=15,
    output_path="data_v6/training_data.pt",
    delay=0.3,
):
    """Collect and prepare multi-horizon training data for v6."""

    all_features = []
    all_horizon_labels = []
    all_horizon_returns = []
    all_horizon_indices = []
    all_sector_indices = []
    all_dates = []
    all_tickers = []
    all_valid = []

    # Flatten ticker list
    tickers_by_sector = {}
    all_ticker_list = []
    for sector, tickers in TICKER_UNIVERSE.items():
        sector_idx = SECTOR_MAP.get(sector, UNKNOWN_SECTOR_IDX)
        for t in tickers:
            if max_tickers and len(all_ticker_list) >= max_tickers:
                break
            tickers_by_sector[t] = sector_idx
            all_ticker_list.append(t)
        if max_tickers and len(all_ticker_list) >= max_tickers:
            break

    # Remove duplicates while preserving order
    seen = set()
    unique_tickers = []
    for t in all_ticker_list:
        if t not in seen:
            seen.add(t)
            unique_tickers.append(t)
    all_ticker_list = unique_tickers

    total = len(all_ticker_list)

    # Pre-fetch macro data (SPY, VIX, sector ETFs)
    print("Pre-fetching macro data (SPY, VIX, sector ETFs)...")
    macro_cache = {}
    try:
        spy = yf.Ticker("SPY")
        macro_cache['spy_history'] = safe_history(spy, period=history_period)
        print(f"  SPY: {len(macro_cache['spy_history'])} days" if macro_cache['spy_history'] is not None else "  SPY: FAILED")
    except Exception as e:
        print(f"  SPY: ERROR - {e}")

    try:
        vix = yf.Ticker("^VIX")
        macro_cache['vix_history'] = safe_history(vix, period=history_period)
        print(f"  VIX: {len(macro_cache['vix_history'])} days" if macro_cache['vix_history'] is not None else "  VIX: FAILED")
    except Exception as e:
        print(f"  VIX: ERROR - {e}")

    # Fetch sector ETFs
    for sector, etf_symbol in SECTOR_ETF_MAP.items():
        try:
            etf = yf.Ticker(etf_symbol)
            macro_cache[f'etf_{sector}'] = safe_history(etf, period=history_period)
            if macro_cache[f'etf_{sector}'] is not None:
                print(f"  {etf_symbol} ({sector}): {len(macro_cache[f'etf_{sector}'])} days")
        except Exception as e:
            print(f"  {etf_symbol}: ERROR - {e}")
        time.sleep(0.2)

    print(f"\nCollecting data for {total} tickers (period={history_period})...")
    success = 0
    fail = 0

    for i, ticker in enumerate(all_ticker_list):
        print(f" [{i+1}/{total}] {ticker}...", end="", flush=True)

        try:
            data = fetch_stock_data(ticker, period=history_period, spy_period=history_period)
            history = data.get("history")

            if history is None or len(history) < 90:
                print(" SKIP (too little data)")
                fail += 1
                time.sleep(delay)
                continue

            close = history['Close'].values
            dates = history.index
            sector_idx = tickers_by_sector.get(ticker, UNKNOWN_SECTOR_IDX)

            # Override sector from yfinance if available
            yf_sector = data.get("sector", "Unknown")
            if yf_sector in SECTOR_MAP:
                sector_idx = SECTOR_MAP[yf_sector]

            # Get sector ETF history for macro features
            sector_etf = macro_cache.get(f'etf_{yf_sector}') if yf_sector in SECTOR_ETF_MAP else None

            # Generate samples at each valid date
            # Need 60 past + 365 future for full horizon labels
            n_samples = 0
            for date_idx in range(60, len(close) - 365):  # need 60 past + 365 future
                # Compute features using data UP TO this date
                hist_slice = history.iloc[:date_idx + 1].copy()

                # Build macro data dict for this date
                spy_hist = macro_cache.get('spy_history')
                # Slice SPY to same date range
                if spy_hist is not None:
                    # Find SPY dates up to current date
                    spy_slice = spy_hist[spy_hist.index <= dates[date_idx]].copy()
                    if len(spy_slice) < 20:
                        continue
                else:
                    spy_slice = data.get("spy_history")

                # Slice sector ETF
                etf_slice = None
                if sector_etf is not None:
                    etf_slice = sector_etf[sector_etf.index <= dates[date_idx]].copy()
                    if len(etf_slice) < 20:
                        etf_slice = None

                # Slice VIX
                vix_slice = None
                vix_hist = macro_cache.get('vix_history')
                if vix_hist is not None:
                    vix_slice = vix_hist[vix_hist.index <= dates[date_idx]].copy()

                sample_data = {
                    "history": hist_slice,
                    "info": data.get("info", {}),
                    "spy_history": spy_slice,
                    "sector": yf_sector,
                }

                macro_data = {
                    "spy_history": spy_slice,
                    "sector_etf_history": etf_slice,
                    "vix_history": vix_slice,
                }

                features, feat_sector = compute_features(sample_data, macro_data=macro_data)
                if features is None:
                    continue

                # Compute multi-horizon labels
                labels, returns, valid = compute_multihorizon_labels(close, date_idx)

                # Only include if at least the 90d horizon is valid
                if not valid[3]:  # 90d index (was 2 in v5, now 3 with 6 horizons)
                    continue

                all_features.append(features)
                all_horizon_labels.append(labels)
                all_horizon_returns.append(returns)
                all_horizon_indices.append(list(range(6)))
                all_sector_indices.append(sector_idx)
                all_dates.append(str(dates[date_idx]))
                all_tickers.append(ticker)
                all_valid.append(valid)
                n_samples += 1

            if n_samples >= min_samples_per_ticker:
                success += 1
                print(f" OK ({n_samples} samples)")
            else:
                print(f" SKIP (only {n_samples} samples)")
                fail += 1

        except Exception as e:
            print(f" ERROR: {e}")
            fail += 1

        time.sleep(delay)

    print(f"\nCollection complete: {success} tickers OK, {fail} failed")
    print(f"Total samples: {len(all_features)}")

    if len(all_features) == 0:
        print("ERROR: No samples collected!")
        return None

    # Convert to arrays
    features_arr = np.array(all_features, dtype=np.float32)
    labels_arr = np.array(all_horizon_labels, dtype=np.int64)
    returns_arr = np.array(all_horizon_returns, dtype=np.float32)
    h_idx_arr = np.array(all_horizon_indices, dtype=np.int64)
    sector_arr = np.array(all_sector_indices, dtype=np.int64)

    # Z-score standardization using training portion (first 70% by date)
    n = len(features_arr)
    train_end = int(n * 0.70)
    feat_mean = features_arr[:train_end].mean(axis=0)
    feat_std = features_arr[:train_end].std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0

    features_norm = (features_arr - feat_mean) / feat_std
    features_norm = np.clip(features_norm, -5.0, 5.0)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save({
        "features": torch.tensor(features_norm, dtype=torch.float32),
        "horizon_labels": torch.tensor(labels_arr, dtype=torch.int64),
        "horizon_returns": torch.tensor(returns_arr, dtype=torch.float32),
        "horizon_indices": torch.tensor(h_idx_arr, dtype=torch.int64),
        "sector_indices": torch.tensor(sector_arr, dtype=torch.int64),
        "dates": all_dates,
        "tickers": all_tickers,
        "valid": all_valid,
        "feat_mean": torch.tensor(feat_mean, dtype=torch.float32),
        "feat_std": torch.tensor(feat_std, dtype=torch.float32),
    }, output_path)

    # Stats
    print(f"\nLabel distribution (30d horizon):")
    labels_30d = labels_arr[:, 2]
    for cls, name in enumerate(["SELL", "HOLD", "BUY"]):
        count = np.sum(labels_30d == cls)
        pct = count / len(labels_30d) * 100
        print(f" {name}: {count:,} ({pct:.1f}%)")

    print(f"\nLabel distribution (365d horizon):")
    labels_365d = labels_arr[:, 5]
    for cls, name in enumerate(["SELL", "HOLD", "BUY"]):
        count = np.sum(labels_365d == cls)
        pct = count / len(labels_365d) * 100
        print(f" {name}: {count:,} ({pct:.1f}%)")

    print(f"\nSector distribution:")
    unique, counts = np.unique(sector_arr, return_counts=True)
    sector_names = list(SECTOR_MAP.keys()) + ["Unknown"]
    for idx, count in zip(unique, counts):
        name = sector_names[idx] if idx < len(sector_names) else f"idx_{idx}"
        print(f" {name}: {count:,}")

    print(f"\nSaved to {output_path}")
    print(f"Feature shape: {features_norm.shape}")

    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tickers", type=int, default=None,
                        help="Limit number of tickers")
    parser.add_argument("--period", default="6y",
                        help="History period to fetch (default: 6y)")
    parser.add_argument("--output", default="data_v6/training_data.pt",
                        help="Output path")
    parser.add_argument("--delay", type=float, default=0.3,
                        help="Delay between ticker fetches")
    args = parser.parse_args()

    collect_training_data(
        max_tickers=args.max_tickers,
        history_period=args.period,
        output_path=args.output,
        delay=args.delay,
    )
