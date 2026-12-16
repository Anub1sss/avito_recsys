"""Проверка ответа: формат и допустимость каждой рекомендации."""
import sys

import polars as pl

from pipe import load, test_requests

D, NAME, F = sys.argv[1:4]
cat, h = load(D)
r = test_requests(D, cat, NAME)
a = pl.read_csv(F, schema_overrides={"item_ids": pl.String}).with_columns(pl.col("item_ids").fill_null(""))
raw = pl.read_parquet(f"{D}/{NAME}.parquet")
assert a.columns == ["request_id", "item_ids"], a.columns
assert a.height == raw.height and a["request_id"].n_unique() == a.height
assert a.join(raw, on="request_id", how="anti").height == 0
x = (a.with_columns(pl.col("item_ids").str.split(" ")).explode("item_ids").filter(pl.col("item_ids") != "")
     .with_columns(pl.col("item_ids").cast(pl.Int32).alias("item_id")).join(r, on="request_id"))
c = x.join(cat, on="item_id", how="left")
contacted = h.filter(pl.col("ev") == 2).select("user_id", "item_id").unique().with_columns(pl.lit(1).alias("cc"))
c = c.join(contacted, on=["user_id", "item_id"], how="left")
print("recs", c.height,
      "| not in catalog", c["mc"].is_null().sum(),
      "| wrong pair", ((c["mc"] != c["a_mc"]) | (c["reg"] != c["a_reg"])).sum(),
      "| anchor", (c["item_id"] == c["anchor_item_id"]).sum(),
      "| already contacted", c["cc"].is_not_null().sum(),
      "| dup in row", x.height - x.select("request_id", "item_id").unique().height)
