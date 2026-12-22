"""Frozen experiment utilities. No graph data or graph code is used."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'ARROW_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[_key] = '1'

import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def load_config(run):
    config=json.loads((Path(run) / 'config.json').read_text())
    validate_2025_test(config['historical_test'])
    return config


def validate_2025_test(period):
    start,end=map(pd.Timestamp,period)
    if start>end or start.year!=2025 or end.year!=2025:
        raise ValueError('This delivery evaluates 2025 only; use a new run with a 2025 test configuration')


def verify_sources(run):
    cfg = load_config(run)
    for path, expected in cfg['protected_inputs'].items():
        if sha(path) != expected:
            raise ValueError(f'frozen input changed: {path}')
    for name, expected in cfg['source_sha256'].items():
        if sha(Path(run) / 'source' / name) != expected:
            raise ValueError(f'frozen implementation changed: {name}')


def weekly_indices(dates):
    dates = pd.DatetimeIndex(dates)
    idx = pd.Series(np.arange(len(dates)), index=dates).groupby(dates.to_period('W-SUN')).last().to_numpy()
    # A truncated final week is not a known week-end. Earlier complete weeks remain.
    if len(idx) and dates[idx[-1]].weekday() < 4:
        idx = idx[:-1]
    return idx[idx + 1 < len(dates)]


def preprocess(x, eligible, minimum=100):
    result = np.where(eligible[:, None] & np.isfinite(x), x, np.nan).astype(np.float64)
    for col in range(result.shape[1]):
        valid = np.isfinite(result[:, col])
        if valid.sum() < minimum:
            result[:, col] = np.nan
            continue
        low, high = np.quantile(result[valid, col], [.01, .99])
        values = np.clip(result[valid, col], low, high)
        sd = values.std()
        if sd < 1e-12:
            result[:, col] = np.nan
        else:
            result[valid, col] = (values - values.mean()) / sd
    return result.astype(np.float32)


def node_indices(feature, eligible, day, lookback=22, coverage=.8):
    if day < lookback - 1:
        return np.empty(0, np.int32)
    finite = np.isfinite(feature[day-lookback+1:day+1])
    good = eligible[day] & (finite[-1].mean(axis=1) >= coverage)
    good &= finite.mean(axis=(0, 2)) >= coverage
    return np.flatnonzero(good).astype(np.int32)


def sequence(feature, day, nodes, lookback=22):
    hist = np.array(feature[day-lookback+1:day+1, nodes], dtype=np.float32, copy=True).transpose(1, 0, 2)
    missing = ~np.isfinite(hist)
    hist[missing] = 0
    return np.concatenate([hist, missing.astype(np.float32)], axis=-1)


def rank_target(y):
    out = np.full(len(y), np.nan, np.float32)
    valid = np.isfinite(y)
    if valid.sum() >= 100 and np.ptp(y[valid]) > 1e-12:
        out[valid] = (rankdata(y[valid], method='average') - 1) / (valid.sum() - 1) * 2 - 1
    return out


def split_dates(dates, weekly, horizon=5, periods=None):
    dates = pd.DatetimeIndex(dates)
    periods = periods or {'train': ('2019-01-01','2023-12-31'),
                          'validation': ('2024-01-01','2024-12-31'),
                          'test': ('2025-01-01','2025-12-31')}
    if set(periods) != {'train','validation','test'}:
        raise ValueError('exactly train, validation and test periods are required')
    previous_end = None
    for name in ('train','validation','test'):
        start,end = map(pd.Timestamp,periods[name])
        if start > end or (previous_end is not None and start <= previous_end):
            raise ValueError('chronological periods must be ordered and nonoverlapping')
        previous_end = end
    masks = {}
    for name in ('train','validation','test'):
        start,end = map(pd.Timestamp,periods[name])
        selected = (dates[weekly] >= start) & (dates[weekly] <= end)
        if name != 'test':
            exits = weekly + horizon + 1
            selected &= (exits < len(dates)) & (dates[np.minimum(exits, len(dates)-1)] <= end)
        masks[name] = np.flatnonzero(selected)
    return masks


def evaluation_window(dates,period):
    """Bound every prediction label and portfolio mark to the configured test dates."""
    dates=pd.DatetimeIndex(dates)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError('invalid trading calendar')
    start,end=map(pd.Timestamp,period)
    if start>end:raise ValueError('invalid test period')
    positions=np.flatnonzero((dates>=start)&(dates<=end))
    if not len(positions):raise ValueError('no market dates inside test period')
    label=str(start.year) if start.year==end.year else f'{start.date()}_{end.date()}'
    return int(positions[0]),int(positions[-1]),label


def forward_returns(prices, horizon=5):
    result = np.full_like(prices, np.nan, dtype=np.float64)
    n = len(prices) - horizon - 1
    if n > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            result[:n] = prices[horizon+1:] / prices[1:-horizon] - 1
    return np.where(np.isfinite(result), result, np.nan)


def rankic(prediction, label, minimum=100):
    good = np.isfinite(prediction) & np.isfinite(label)
    if good.sum() < minimum or np.ptp(prediction[good]) <= 1e-10 or np.ptp(label[good]) <= 1e-10:
        return None
    return float(np.corrcoef(rankdata(prediction[good]), rankdata(label[good]))[0, 1])


def summary(frame):
    r = frame.ret.to_numpy(float)
    nav = np.cumprod(1 + r)
    annual = float(nav[-1] ** (252 / len(r)) - 1)
    sd = r.std(ddof=1) if len(r) > 1 else 0
    sharpe = float(r.mean() / sd * np.sqrt(252)) if sd > 0 else None
    turnover = float(frame.turnover.mean())
    return dict(days=len(r), annual_return=annual, sharpe=sharpe,
                max_drawdown=float((1-nav / np.maximum.accumulate(np.r_[1., nav])[1:]).max()),
                daily_two_way_turnover=turnover, annual_two_way_turnover=turnover*252,
                annual_half_turnover=turnover*126,
                fitness=sharpe*np.sqrt(abs(annual)/max(turnover,.125)) if sharpe is not None else None,
                minimum_cash=float(frame.cash.min()), max_gross=float(frame.gross.max()))
