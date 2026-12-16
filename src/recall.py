"""Замер полноты кандидатов на фолде T=-24h (позитивы только среди объявлений, видимых до T)."""
import sys

import polars as pl

from pipe import US_D, build_candidates, fold_labels, fold_requests, load, log

D = sys.argv[1]
T = -US_D
cat, h = load(D)
r = fold_requests(h, cat, T)
hb = h.filter(pl.col("t") < T)
lab = fold_labels(h, cat, r, T).join(hb.select("item_id").unique(), on="item_id", how="semi")
rp = r.join(lab.select("request_id").unique(), on="request_id", how="semi")
log(f"requests with positives {rp.height:,}, positives {lab.height:,}")
CFG = {
    "v1": dict(),
    "v2": dict(cv_days=28, cv_k=15, n_src=40, n_cv=300, cv_topn=500),
}
ist = None
for name in sys.argv[2:]:
    cand, cv, ist = build_candidates(hb, cat, rp, T, ist=ist, **CFG[name])
    x = cand.join(lab.with_columns(pl.lit(1).alias("y")), on=["request_id", "item_id"], how="left") \
        .with_columns(pl.col("y").fill_null(0))
    n = lab.height
    print(f"== {name}: cands/request {cand.height / rp.height:.0f}, union recall {x['y'].sum() / n:.4f}")
    for s, col in [("hist", "ui_rank"), ("covis", "cv_rank"), ("pop", "pop_rank"), ("loc", "loc_rank")]:
        print(f"  {s:6s} {x.filter(pl.col(col).is_not_null())['y'].sum() / n:.4f}")
    for k in (100, 200, 300):
        print(f"  covis-only recall@{k}: {x.filter(pl.col('cv_rank') <= k)['y'].sum() / n:.4f}")
