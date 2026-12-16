import sys

import numpy as np
import polars as pl

from pipe import US_D, US_H, load

cat, h = load(sys.argv[1])
ci = cat.select("item_id", pl.lit(1).alias("inc"))
last = h.group_by("item_id").agg(pl.col("t").max().alias("last_t"), pl.col("t").min().alias("first_t"))
x = last.join(ci, on="item_id", how="left").with_columns(pl.col("inc").is_not_null())
print("share of items NOT in catalog by hours since LAST event before T=0:")
b = x.with_columns(((-pl.col("last_t")) // US_H).clip(0, 200).alias("hb")).group_by("hb").agg(
    (1 - pl.col("inc").mean()).alias("not_in_cat"), pl.len()).sort("hb")
print(b.filter(pl.col("hb").is_in([0, 1, 2, 3, 5, 8, 12, 24, 36, 48, 72, 120, 168, 200])))
# id ↔ время появления
y = x.with_columns(((-pl.col("first_t")) // US_D).alias("d"))
print("\nitem_id by first-seen day (median, p10, p90, share negative):")
print(y.group_by("d").agg(pl.col("item_id").median().alias("med"), pl.col("item_id").quantile(0.1).alias("p10"),
                          pl.col("item_id").quantile(0.9).alias("p90"), (pl.col("item_id") < 0).mean().alias("neg"),
                          pl.len()).sort("d").filter(pl.col("d").is_in([0, 1, 2, 5, 10, 20, 27])))
s = y.sample(500000, seed=1)
print("spearman id vs first_t:", s.select(pl.corr("item_id", "first_t", method="spearman")).item())
print("catalog items never seen in history:", cat.join(last, on="item_id", how="anti").height)
