"""Строит фолды T=-1..-N суток и кладёт в work/."""
import os
import sys

import polars as pl

from pipe import US_D, fold_labels, fold_requests, load, log, make_fold

D, W = sys.argv[1], sys.argv[2]
days = [int(x) for x in sys.argv[3].split(",")]
os.makedirs(W, exist_ok=True)
cat, h = load(D)
for d in days:
    T = -d * US_D
    f, lab = make_fold(h, cat, T)
    f.write_parquet(f"{W}/fold_{d}.tmp")
    os.replace(f"{W}/fold_{d}.tmp", f"{W}/fold_{d}.parquet")
    lab.write_parquet(f"{W}/lab_{d}.tmp")
    os.replace(f"{W}/lab_{d}.tmp", f"{W}/lab_{d}.parquet")
    # полные метки (включая объявления, выложенные после T): так считает Stepik
    fold_labels(h, cat, fold_requests(h, cat, T), T).write_parquet(f"{W}/labfull_{d}.parquet")
    log(f"fold -{d}d: {f.height:,} rows, {f['request_id'].n_unique():,} requests, pos in cands {f['y'].sum():,} of {lab.height:,}")
