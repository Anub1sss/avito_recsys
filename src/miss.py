"""Почему позитивы не попали в кандидаты."""
import sys

import polars as pl

from pipe import US_D, US_H, build_candidates, fold_labels, fold_requests, load, log

D = sys.argv[1]
T = -US_D
cat, h = load(D)
r = fold_requests(h, cat, T)
lab = fold_labels(h, cat, r, T)
rp = r.join(lab.select("request_id").unique(), on="request_id", how="semi")
hb = h.filter(pl.col("t") < T)
cand, cv, ist = build_candidates(hb, cat, rp, T)
miss = lab.join(cand.select("request_id", "item_id"), on=["request_id", "item_id"], how="anti")
log(f"missed {miss.height} of {lab.height}")
first = hb.group_by("item_id").agg(((T - pl.col("t").min()) / US_H).alias("age_h"), pl.len().alias("n_ev"),
                                   ((pl.col("t") >= T - 6 * US_H) & (pl.col("ev") == 0)).sum().alias("v6h"))
for name, x in [("missed", miss), ("all pos", lab)]:
    y = x.join(first, on="item_id", how="left")
    print(f"\n{name}: no events before T: {y['age_h'].is_null().mean():.3f}")
    print(y.with_columns(pl.col("age_h").cut([6, 24, 72, 168, 400]).alias("age")).group_by("age").len().sort("age"))
# Позитивы без истории: когда появились (первое событие после T)
fut = h.filter(pl.col("t") >= T).group_by("item_id").agg(((pl.col("t").min() - T) / US_H).alias("first_after_h"))
y = miss.join(first, on="item_id", how="anti").join(fut, on="item_id", how="left")
print("\nnew items (first event after T), first_after_h:")
print(y["first_after_h"].describe(percentiles=[0.1, 0.25, 0.5, 0.75]))
# Связаны ли пропущенные через covis без обрезки
srcs_all = hb.join(rp.select("user_id"), on="user_id", how="semi").select("user_id", "item_id").unique()
m2 = miss.join(rp.select("request_id", "user_id", "anchor_item_id"), on="request_id")
print("\nmissed: dst present in pruned covis graph (any src):", m2.join(cv.select(pl.col("dst").alias("item_id")).unique(), on="item_id", how="semi").height / m2.height)
# Сколько позитивов в одной локации с якорем
la = lab.join(rp.select("request_id", "a_loc"), on="request_id").join(cat.select("item_id", "loc"), on="item_id")
print("positives same loc as anchor:", (la["loc"] == la["a_loc"]).mean())
ra = rp.join(cat.group_by("mc", "reg").len(), left_on=["a_mc", "a_reg"], right_on=["mc", "reg"])
print("pool size of positive requests:", ra["len"].describe(percentiles=[0.25, 0.5, 0.75]))
