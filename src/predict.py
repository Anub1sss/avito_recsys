"""Инференс на момент T=0 для requests / requests_extra частями. Пишет CSV request_id,item_ids."""
import json
import os
import sys
import time

import lightgbm as lgb
import polars as pl

from pipe import CFG, DROP, covis_stream, det_rank, item_stats, load, log, make_fold, test_requests, zblend

D, MODEL, NAME, OUTF = sys.argv[1:5]
CHUNK = int(sys.argv[5]) if len(sys.argv) > 5 else 70_000
T = 0

t0 = time.time()
if MODEL.endswith(".json"):
    ens = json.load(open(MODEL))
    models = [lgb.Booster(model_file=os.path.join(os.path.dirname(MODEL), x)) for x in ens["models"]]
else:
    models = [lgb.Booster(model_file=MODEL)]
feats = models[0].feature_name()
log(f"models: {len(models)}")
cat, h = load(D)
hb = h.filter(pl.col("t") < T)
r_all = test_requests(D, cat, NAME)
log(f"{NAME}: {r_all.height:,} requests")
t1 = time.time()
stream = covis_stream(hb, T, CFG["cv_days"])
ist = item_stats(hb, T)
t_shared = time.time() - t1
log(f"shared stream+item stats {t_shared:.0f}s")

users = r_all.select("user_id").unique().sort("user_id")
n_parts = max(1, (r_all.height + CHUNK - 1) // CHUNK)
users = users.with_columns((pl.int_range(pl.len()) % n_parts).alias("part"))
parts, t_cand, t_pred = [], 0.0, 0.0
for i in range(n_parts):
    r = r_all.join(users.filter(pl.col("part") == i), on="user_id", how="semi")
    a = time.time()
    f, _ = make_fold(h, cat, T, r=r, ist=ist, stream=stream)
    b = time.time()
    X = f.select(feats).cast(pl.Float32).to_numpy()
    sc = [mm.predict(X) for mm in models]
    del X
    f = f.with_columns(pl.Series("s", sc[0] if len(sc) == 1 else zblend(f.select("request_id"), sc)))
    top = (f.with_columns(det_rank(pl.col("s"), "request_id").alias("rank"))
           .filter(pl.col("rank") <= 10).select("request_id", "item_id", "rank"))
    c = time.time()
    t_cand += b - a
    t_pred += c - b
    parts.append(top)
    log(f"part {i + 1}/{n_parts}: {r.height:,} req, {f.height:,} cands, cand {b - a:.0f}s, rank {c - b:.0f}s")
    del f

top = pl.concat(parts)
# добивка до 10 популярным в паре (на случай маленьких пулов)
cnt = top.group_by("request_id").len()
short = r_all.join(cnt, on="request_id", how="left").filter(pl.col("len").fill_null(0) < 10)
if short.height:
    contacted = (hb.filter(pl.col("ev") == 2).join(short.select("user_id").unique(), on="user_id", how="semi")
                 .select("user_id", "item_id").unique())
    pop = (cat.join(short.select(pl.col("a_mc").alias("mc"), pl.col("a_reg").alias("reg")).unique(), on=["mc", "reg"], how="semi")
           .join(ist.select("item_id", "it_c3d", "it_v1d"), on="item_id", how="left")
           .with_columns(pl.col("it_c3d").fill_null(0), pl.col("it_v1d").fill_null(0))
           .sort(["it_c3d", "it_v1d", "item_id"], descending=[True, True, False])
           .group_by("mc", "reg", maintain_order=True).head(40))
    pad = (short.select("request_id", "user_id", "anchor_item_id", "a_mc", "a_reg", pl.col("len").fill_null(0).alias("have"))
           .join(pop, left_on=["a_mc", "a_reg"], right_on=["mc", "reg"])
           .filter(pl.col("item_id") != pl.col("anchor_item_id"))
           .join(contacted, on=["user_id", "item_id"], how="anti")
           .join(top.select("request_id", "item_id"), on=["request_id", "item_id"], how="anti")
           .sort(["request_id", "it_c3d", "it_v1d", "item_id"], descending=[False, True, True, False])
           .with_columns((pl.col("have") + pl.int_range(pl.len()).over("request_id") + 1).alias("rank"))
           .filter(pl.col("rank") <= 10).select("request_id", "item_id", pl.col("rank").cast(top["rank"].dtype)))
    top = pl.concat([top, pad])
    log(f"padded {short.height} short requests with {pad.height} items")

ans = (top.sort("request_id", "rank").group_by("request_id", maintain_order=True)
       .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids")))
raw = pl.read_parquet(f"{D}/{NAME}.parquet").select("request_id")
ans = raw.join(ans, on="request_id", how="left").with_columns(pl.col("item_ids").fill_null(""))
n_short = ans.filter(pl.col("item_ids").str.split(" ").list.len() < 10).height
ans.write_csv(OUTF)
tot = time.time() - t0
log(f"{OUTF}: {ans.height:,} rows, <10 items: {n_short}, {os.path.getsize(OUTF) / 1e6:.2f} MB")
log(f"time: total {tot:.0f}s, shared {t_shared:.0f}s, candidates+features {t_cand:.0f}s, ranking {t_pred:.0f}s; "
    f"{1000 * (t_cand + t_pred) / r_all.height:.2f} ms/request in batch")
