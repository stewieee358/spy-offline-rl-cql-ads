"""Fetch a local research snapshot. Never overwrite an existing price file."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import yfinance as yf

folder = Path('data')
folder.mkdir(exist_ok=True)
path = folder / 'SPY.csv'
if path.exists():
    raise FileExistsError(path)
yf.set_tz_cache_location(str(folder / 'cache'))
settings = dict(start='2005-01-01', end='2026-01-01', interval='1d',
                auto_adjust=True, actions=True, repair=False)
prices = yf.Ticker('SPY').history(**settings, raise_errors=True)
if prices.empty:
    raise RuntimeError('Empty SPY data')
prices.index = prices.index.tz_localize(None)
prices.to_csv(path)
manifest = dict(source='Yahoo Finance', ticker='SPY', yfinance=yf.__version__,
                retrieved_utc=datetime.now(timezone.utc).isoformat(), settings=settings,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(prices))
(folder / 'snapshot.json').write_text(json.dumps(manifest, indent=2))
print(manifest)
