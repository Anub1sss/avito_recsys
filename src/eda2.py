"""Как устроены запросы: правило выбора якоря и фильтр по позитивам."""
import sys

import polars as pl

D = sys.argv[1]
US_H = 3_600_000_000
cat = pl.read_parquet(f"{D}/catalog.parquet")
rex = pl.read_parquet(f"{D}/requests_extra.parquet")
req = pl.read_parquet(f"{D}/requests.parquet")
h = pl.read_parquet(f"{D}/history.parquet").with_columns(pl.col("event_type").cast(pl.Categorical))
views = h.filter(pl.col("event_type") == "view")

r = rex.join(cat.rename({"item_id": "anchor_item_id"}), on="anchor_item_id", how="left")
print("requests subset of extra:", req.join(rex, on="request_id", how="semi").height == req.height)
print("unique (user, mc, region) among extra:", r.select("user_id", "microcat_id", "region_id").unique().height, "of", r.height)
print("unique (user, anchor):", r.select("user_id", "anchor_item_id").unique().height)
print("unique (user, mc):", r.select("user_id", "microcat_id").unique().height)


def pairs_last6h(T):
    w = views.filter((pl.col("event_time_offset_us") < T) & (pl.col("event_time_offset_us") >= T - 6 * US_H))
    last = (w.sort("event_time_offset_us")
            .group_by("user_id", "microcat_id", "region_id")
            .agg(pl.col("item_id").last().alias("last_item"), pl.col("event_time_offset_us").last().alias("last_t"),
                 pl.col("item_id").n_unique().alias("n_items"), pl.len().alias("n_views")))
    return w, last


w, last = pairs_last6h(0)
print("\n== at T=0: views in last 6h", w.height, "users", w["user_id"].n_unique(), "user-pairs", last.height)
# Якорь = последний просмотр в паре за 6ч?
x = r.join(last, on=["user_id", "microcat_id", "region_id"], how="left")
print("request pair found among last6h pairs:", x["last_item"].is_not_null().mean())
print("anchor == last viewed item in pair:", (x["last_item"] == x["anchor_item_id"]).mean())
print("anchor time == last view time in pair:", (x["last_t"] == x["anchor_view_offset_us"]).mean())
# Какие пары попали в запросы
lp = last.join(r.select("user_id", "microcat_id", "region_id", pl.lit(1).alias("in_req")),
               on=["user_id", "microcat_id", "region_id"], how="left")
print("share of last6h pairs that became requests:", lp["in_req"].is_not_null().mean())
print("last item in catalog share:", lp.join(cat.select(pl.col("item_id").alias("last_item")), on="last_item", how="semi").height / lp.height)
lpc = lp.join(cat.select(pl.col("item_id").alias("last_item")), on="last_item", how="semi")
print("share among pairs with active last item:", lpc["in_req"].is_not_null().mean())
print("by n_views bucket:")
print(lpc.with_columns(pl.col("n_views").clip(1, 6).alias("nv")).group_by("nv")
      .agg(pl.col("in_req").is_not_null().mean().alias("share"), pl.len()).sort("nv"))
# Пулы: число активных объявлений в паре
pool = cat.group_by("microcat_id", "region_id").len().rename({"len": "pool"})
lpc = lpc.join(pool, on=["microcat_id", "region_id"], how="left")
print(lpc.with_columns(pl.col("pool").cut([10, 100, 1000, 10000, 100000]).alias("pb")).group_by("pb")
      .agg(pl.col("in_req").is_not_null().mean().alias("share"), pl.len()).sort("pb"))

# Тот же срез на T=-24h: доля пар с позитивом в следующие 24ч
T = -24 * US_H
w1, last1 = pairs_last6h(T)
contacts = h.filter(pl.col("event_type") == "first_text_message")
prev_c = contacts.filter(pl.col("event_time_offset_us") < T).select("user_id", "item_id").unique()
fut = contacts.filter((pl.col("event_time_offset_us") >= T)).select("user_id", "item_id", "microcat_id", "region_id").unique()
fut = fut.join(prev_c, on=["user_id", "item_id"], how="anti")
pos = last1.join(fut, on=["user_id", "microcat_id", "region_id"], how="inner").filter(pl.col("item_id") != pl.col("last_item"))
pos_pairs = pos.group_by("user_id", "microcat_id", "region_id").agg(pl.len().alias("n_pos"),
                                                                    pl.col("item_id").is_in(cat["item_id"].implode()).sum().alias("n_pos_active"))
print(f"\n== at T=-24h: user-pairs last6h {last1.height}, with >=1 positive {pos_pairs.height} ({pos_pairs.height/last1.height:.3f})")
print("with >=1 positive in catalog:", (pos_pairs["n_pos_active"] > 0).sum())
print(pos_pairs["n_pos"].describe())
# Позитивы среди просмотренного ранее
hist_items = h.filter(pl.col("event_time_offset_us") < T).select("user_id", "item_id").unique()
pp = pos.join(hist_items.with_columns(pl.lit(1).alias("seen")), on=["user_id", "item_id"], how="left")
print("positives seen before T:", pp["seen"].is_not_null().mean())
print("positives active (in catalog):", pos["item_id"].is_in(cat["item_id"].implode()).mean())
print("contacts in last day on non-catalog items:",
      1 - contacts.filter(pl.col("event_time_offset_us") >= T)["item_id"].is_in(cat["item_id"].implode()).mean())
