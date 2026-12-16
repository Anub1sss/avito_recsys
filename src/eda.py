"""Разведка данных: время, устройство запросов, пулы кандидатов."""
import sys
import time

import polars as pl

D = sys.argv[1]
US_H = 3_600_000_000
US_D = 24 * US_H
t0 = time.time()

cat = pl.read_parquet(f"{D}/catalog.parquet")
req = pl.read_parquet(f"{D}/requests.parquet")
rex = pl.read_parquet(f"{D}/requests_extra.parquet")
h = pl.read_parquet(f"{D}/history.parquet").with_columns(pl.col("event_type").cast(pl.Categorical))
print(f"loaded {time.time()-t0:.0f}s, history {h.shape}, est MB {h.estimated_size('mb'):.0f}")

print("\n== event types")
print(h.group_by("event_type").len().sort("len", descending=True))

tmin, tmax = h["event_time_offset_us"].min(), h["event_time_offset_us"].max()
print(f"\n== history time: min {tmin} max {tmax}, span {(tmax-tmin)/US_D:.2f} days")
print("max/US_D", tmax / US_D, "min/US_D", tmin / US_D)
print(
    h.with_columns(((pl.col("event_time_offset_us") - tmax) // US_D).alias("day"))
    .group_by("day", "event_type").len()
    .pivot(on="event_type", index="day", values="len").sort("day")
)

print("\n== uniques: users", h["user_id"].n_unique(), "items", h["item_id"].n_unique(),
      "catalog items", cat.height, "catalog unique", cat["item_id"].n_unique())
hi = h.select("item_id").unique()
print("history items in catalog:", hi.join(cat.select("item_id"), on="item_id", how="semi").height / hi.height)

print("\n== contacts dup per user-item")
c = h.filter(pl.col("event_type") == "first_text_message")
print("contacts", c.height, "unique user-item", c.select("user_id", "item_id").unique().height)

for name, r in [("requests", req), ("requests_extra", rex)]:
    print(f"\n===== {name}: {r.height} rows, users {r['user_id'].n_unique()}, anchors {r['anchor_item_id'].n_unique()}")
    print("request_id sample", r["request_id"].head(3).to_list())
    print("req per user:", r.group_by("user_id").len()["len"].describe())
    a = r["anchor_view_offset_us"]
    print(f"anchor time: min {(a.min()-tmax)/US_H:.2f}h max {(a.max()-tmax)/US_H:.2f}h rel to hist max")
    print(r.with_columns(((pl.col("anchor_view_offset_us") - tmax) // US_H).alias("h_before"))
          .group_by("h_before").len().sort("h_before").tail(30))
    print("anchor in catalog:", r.join(cat, left_on="anchor_item_id", right_on="item_id", how="semi").height / r.height)

r = req
# Есть ли просмотр якоря в истории ровно в это время
av = h.filter(pl.col("event_type") == "view").select("user_id", "item_id", "event_time_offset_us")
m = r.join(av, left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
           right_on=["user_id", "item_id", "event_time_offset_us"], how="semi")
print("\n== anchor view present in history (exact time):", m.height / r.height)
m2 = r.join(av.select("user_id", "item_id").unique(), left_on=["user_id", "anchor_item_id"],
            right_on=["user_id", "item_id"], how="semi")
print("anchor viewed by user at some time:", m2.height / r.height)

# Последнее событие пользователя относительно якоря
ru = h.join(r.select("user_id", "anchor_view_offset_us"), on="user_id", how="inner")
after = ru.filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))
print("events after anchor for request users:", after.height, "users with such:", after["user_id"].n_unique())
print(after.group_by("event_type").len())
last = h.join(r.select("user_id").unique(), on="user_id").group_by("user_id").agg(pl.col("event_time_offset_us").max().alias("last"))
x = r.join(last, on="user_id")
print("anchor == last event time of user:", (x["anchor_view_offset_us"] == x["last"]).mean())
print("hist len per request user:", ru.group_by("user_id").len()["len"].describe())

# Якорь: микрокатегория/регион и размер пула
ra = r.join(cat.rename({"item_id": "anchor_item_id"}), on="anchor_item_id", how="left")
pool = cat.group_by("microcat_id", "region_id").len().rename({"len": "pool"})
ra = ra.join(pool, on=["microcat_id", "region_id"], how="left")
print("\n== pool size (same microcat+region) per request:")
print(ra["pool"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]))
print("pool < 11:", (ra["pool"] < 11).mean())

# История пользователя в той же паре (без якоря)
hu = h.join(ra.select("request_id", "user_id", pl.col("microcat_id").alias("amc"), pl.col("region_id").alias("arg"), "anchor_item_id"), on="user_id")
same = hu.filter((pl.col("microcat_id") == pl.col("amc")) & (pl.col("region_id") == pl.col("arg")) & (pl.col("item_id") != pl.col("anchor_item_id")))
s = same.group_by("request_id").agg(pl.col("item_id").n_unique().alias("n_items"),
                                    (pl.col("event_type") == "first_text_message").sum().alias("n_contacts"))
print("\n== user history items in anchor pair (excl anchor):")
print("share requests with >=1:", s.height / r.height)
print(s["n_items"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]))
print("share with contacts in pair:", (s["n_contacts"] > 0).sum() / r.height)

# Совпадает ли категория в событии с каталогом
hc = h.select("item_id", "microcat_id", "region_id").unique().join(cat, on="item_id", how="inner", suffix="_cat")
print("\n== event attrs equal catalog: microcat", (hc["microcat_id"] == hc["microcat_id_cat"]).mean(),
      "region", (hc["region_id"] == hc["region_id_cat"]).mean())
print(f"\ndone {time.time()-t0:.0f}s")
