"""Original graph and three-head label functions, copied without importing old pipelines."""
import numpy as np
import pandas as pd
GRAPH_LOOKBACK=50
ALPHA_HORIZON=22
RISK_HORIZON=66
CORR_MIN=.6
NEIGHBORS=15

def past_only_graph(returns: np.ndarray, date_index: int, nodes: np.ndarray,
                    threshold: float = CORR_MIN, top_k: int = NEIGHBORS):
    """Return weighted top-k neighbor positions using only returns through date_index."""
    neighbor = np.zeros((len(nodes), top_k), np.int16)
    weight = np.zeros((len(nodes), top_k), np.float32)
    if date_index + 1 < GRAPH_LOOKBACK:
        return neighbor, weight, 0
    real = np.flatnonzero(nodes >= 0)
    x = returns[date_index - GRAPH_LOOKBACK + 1:date_index + 1, nodes[real]]
    complete = np.isfinite(x).all(axis=0)
    positions = real[complete]
    if len(positions) < 2:
        return neighbor, weight, 0
    z = x[:, complete].astype(np.float64)
    z -= z.mean(axis=0)
    scale = np.sqrt((z * z).sum(axis=0))
    good = scale > 1e-10
    positions = positions[good]
    if len(positions) < 2:
        return neighbor, weight, 0
    z = z[:, good] / scale[good]
    corr = np.clip(z.T @ z, -1, 1)
    np.fill_diagonal(corr, -np.inf)
    edges = 0
    for local, position in enumerate(positions):
        row = corr[local]
        possible = np.flatnonzero(row >= threshold)
        if len(possible) > top_k:
            possible = possible[np.argpartition(row[possible], -top_k)[-top_k:]]
        possible = possible[np.argsort(-row[possible], kind="stable")]
        n = len(possible)
        if n:
            neighbor[position, :n] = positions[possible]
            weight[position, :n] = (row[possible] / row[possible].sum()).astype(np.float32)
            edges += n
    return neighbor, weight, edges

def future_labels(price: np.ndarray, index_price: np.ndarray, date_index: int,
                  nodes: np.ndarray) -> np.ndarray:
    """Labels begin at next trading day's early VWAP, never at signal time."""
    out = np.full((len(nodes), 3), np.nan, np.float32)
    real = np.flatnonzero(nodes >= 0)
    ids = nodes[real]
    if date_index + ALPHA_HORIZON + 1 < len(price):
        p22 = price[date_index + 1:date_index + ALPHA_HORIZON + 2, ids]
        valid22 = np.isfinite(p22).all(axis=0) & (p22 > 0).all(axis=0)
        benchmark = index_price[date_index + ALPHA_HORIZON + 1] / index_price[date_index + 1] - 1
        if np.isfinite(benchmark):
            out[real[valid22], 0] = (p22[-1, valid22] / p22[0, valid22] - 1 - benchmark)
        if valid22.any():
            daily = np.diff(np.log(p22[:, valid22]), axis=0)
            volatility = daily.std(axis=0, ddof=1)
            sharpe = np.divide(daily.mean(axis=0) * np.sqrt(252), volatility,
                               out=np.full(len(volatility), np.nan), where=volatility > 1e-8)
            out[real[valid22], 1] = sharpe
    if date_index + RISK_HORIZON + 1 < len(price):
        p66 = price[date_index + 1:date_index + RISK_HORIZON + 2, ids]
        valid66 = np.isfinite(p66).all(axis=0) & (p66 > 0).all(axis=0)
        if valid66.any():
            relative = p66[:, valid66] / p66[0, valid66]
            drawdown = 1 - relative / np.maximum.accumulate(relative, axis=0)
            out[real[valid66], 2] = drawdown.max(axis=0)
    return out

def cross_sectional_ranks(raw: np.ndarray) -> np.ndarray:
    ranked = np.full_like(raw, np.nan)
    for task in range(raw.shape[1]):
        col = pd.Series(raw[:, task])
        if col.notna().sum() >= 20:
            ranked[:, task] = (2 * col.rank(pct=True, method="average") - 1).to_numpy(np.float32)
    return ranked
