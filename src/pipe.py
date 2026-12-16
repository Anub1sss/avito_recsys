"""Общие функции: загрузка, фолды по времени, кандидаты, признаки, метрики."""
import time

import numpy as np
import polars as pl

US_H = 3_600_000_000
US_D = 24 * US_H
EV = {"view": 0, "favorite": 1, "first_text_message": 2}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def det_rank(v, over, tie="item_id", rnd=None):
    """Порядковый ранг по убыванию v с разрывом ничьих по tie.
    Не зависит от порядка строк, который в polars после join/group_by не фиксирован.
    rnd: округление float-ключа, чтобы шум порядка суммирования не менял ранги."""
    v = v.round(rnd) if rnd is not None else v
    d = v.rank("dense", descending=True).over(over).cast(pl.Int64)
    return (d * (1 << 33) + (pl.col(tie).cast(pl.Int64) + (1 << 31))).rank("ordinal").over(over)


def load(D):
    cat = pl.read_parquet(f"{D}/catalog.parquet").rename(
        {"microcat_id": "mc", "region_id": "reg", "location_id": "loc"})
    h = (pl.read_parquet(f"{D}/history.parquet")
         .with_columns(pl.col("event_type").replace_strict(EV, return_dtype=pl.Int8).alias("ev"))
         .drop("event_type")
         .rename({"event_time_offset_us": "t", "microcat_id": "mc", "region_id": "reg", "location_id": "loc"}))
    return cat, h


# ---------------------------------------------------------------- запросы и разметка

def attach_anchor(r, cat):
    a = cat.select(pl.col("item_id").alias("anchor_item_id"), pl.col("mc").alias("a_mc"),
                   pl.col("reg").alias("a_reg"), pl.col("loc").alias("a_loc"))
    r = r.join(a, on="anchor_item_id", how="inner")
    if "request_id" not in r.columns:
        r = r.with_columns(pl.format("r_{}_{}", "user_id", "anchor_item_id").alias("request_id"))
    return r.unique("request_id")


def fold_requests(h, cat, T):
    """Как у организаторов: пара пользователь × (мкат, регион) с просмотрами за 6ч до T, якорь = последний просмотр."""
    w = h.filter((pl.col("ev") == 0) & pl.col("t").is_between(T - 6 * US_H, T, closed="left"))
    last = (w.sort("t", "item_id").group_by("user_id", "mc", "reg")
            .agg(pl.col("item_id").last().alias("anchor_item_id"), pl.col("t").last().alias("anchor_t")))
    return attach_anchor(last.select("user_id", "anchor_item_id", "anchor_t"), cat)


def test_requests(D, cat, name="requests"):
    r = pl.read_parquet(f"{D}/{name}.parquet").rename({"anchor_view_offset_us": "anchor_t"})
    return attach_anchor(r, cat)


def fold_labels(h, cat, r, T):
    fut = (h.filter((pl.col("ev") == 2) & pl.col("t").is_between(T, T + US_D, closed="left"))
           .select("user_id", "item_id").unique())
    prev = h.filter((pl.col("ev") == 2) & (pl.col("t") < T)).select("user_id", "item_id").unique()
    fut = fut.join(prev, on=["user_id", "item_id"], how="anti").join(cat.select("item_id", "mc", "reg"), on="item_id")
    return (r.select("request_id", "user_id", "anchor_item_id", "a_mc", "a_reg")
            .join(fut, left_on=["user_id", "a_mc", "a_reg"], right_on=["user_id", "mc", "reg"])
            .filter(pl.col("item_id") != pl.col("anchor_item_id"))
            .select("request_id", "item_id"))


# ---------------------------------------------------------------- covisitation

def covis_stream(hb, T, days):
    """Поток событий пользователя внутри пары (мкат, регион), подряд идущие повторы схлопнуты."""
    ev = (hb.filter(pl.col("t") >= T - days * US_D)
          .select("user_id", "mc", "reg", "item_id", "t", "ev")
          .sort("user_id", "mc", "reg", "t", "item_id", "ev"))
    newg = ((pl.col("user_id") != pl.col("user_id").shift(1)) | (pl.col("mc") != pl.col("mc").shift(1))
            | (pl.col("reg") != pl.col("reg").shift(1))).fill_null(True)
    ev = ev.with_columns(newg.alias("ng"))
    ev = ev.with_columns(pl.col("ng").cum_sum().alias("gid"),
                         (pl.col("ng") | (pl.col("item_id") != pl.col("item_id").shift(1)).fill_null(True))
                         .cum_sum().alias("run"))
    # схлопываем подряд идущие события по одному объявлению (просмотр+контакт → ev=max)
    ev = (ev.group_by("run", maintain_order=True)
          .agg(pl.col("gid").first(), pl.col("item_id").first(), pl.col("t").first(), pl.col("ev").max())
          .drop("run"))
    log(f"covis: stream {ev.height:,} runs")
    return ev


def covis(hb, src_items, cat_items, T, days=14, K=10, max_dt=3 * US_H, topn=300, stream=None,
          tau=3 * US_D, v2c_lags=30, v2c_dt=48 * US_H):
    """Совместные взаимодействия в потоке пользователя внутри пары (мкат, регион).
    src_items: какие источники нужны; cat_items: допустимые цели (активные)."""
    ev = covis_stream(hb, T, days) if stream is None else stream
    srcs = src_items.select(pl.col("item_id").alias("src"))
    dsts = cat_items.select(pl.col("item_id").alias("dst"))
    acc = None
    for k in range(1, K + 1):
        p = ev.select(
            pl.col("item_id").shift(k).alias("a"), pl.col("item_id").alias("b"),
            pl.col("ev").shift(k).alias("a_ev"), pl.col("ev").alias("b_ev"),
            (-(T - pl.col("t")) / tau).exp().alias("dec"),
            ((pl.col("gid") == pl.col("gid").shift(k)) & ((pl.col("t") - pl.col("t").shift(k)) <= max_dt)).alias("ok"),
        ).filter(pl.col("ok") & (pl.col("a") != pl.col("b")))
        wk = 1.0 / k
        fw = p.select(pl.col("a").alias("src"), pl.col("b").alias("dst"), (pl.col("b_ev") == 2).alias("c"), "dec")
        bw = p.select(pl.col("b").alias("src"), pl.col("a").alias("dst"), (pl.col("a_ev") == 2).alias("c"), "dec")
        q = (pl.concat([fw, bw])
             .join(srcs, on="src", how="semi").join(dsts, on="dst", how="semi")
             .group_by("src", "dst")
             .agg((pl.len() * wk).cast(pl.Float64).alias("w"), (pl.col("c").sum() * wk).cast(pl.Float64).alias("wc"),
                  pl.len().cast(pl.Int32).alias("n"), (pl.col("dec").cast(pl.Float64).sum() * wk).alias("wr")))
        acc = q if acc is None else pl.concat([acc, q]).group_by("src", "dst").agg(
            pl.col("w").sum(), pl.col("wc").sum(), pl.col("n").sum(), pl.col("wr").sum())
    # «посмотрел A → написал по X» в пределах v2c_dt, до v2c_lags шагов назад; один раз на поток пользователя
    item = ev["item_id"].to_numpy(); gid = ev["gid"].to_numpy(); tt = ev["t"].to_numpy()
    ci = np.flatnonzero(ev["ev"].to_numpy() == 2)
    A, B, G = [], [], []
    for k in range(1, v2c_lags + 1):
        j = ci - k
        ok = j >= 0
        i2, j2 = ci[ok], j[ok]
        ok2 = (gid[j2] == gid[i2]) & (tt[i2] - tt[j2] <= v2c_dt) & (item[j2] != item[i2])
        A.append(item[j2[ok2]]); B.append(item[i2[ok2]]); G.append(gid[i2[ok2]])
    v2c = (pl.DataFrame({"src": np.concatenate(A), "dst": np.concatenate(B), "g": np.concatenate(G)})
           .unique().join(srcs, on="src", how="semi").join(dsts, on="dst", how="semi")
           .group_by("src", "dst").agg(pl.len().cast(pl.Float64).alias("v2c")))
    acc = acc.join(v2c, on=["src", "dst"], how="full", coalesce=True).with_columns(
        pl.col("w", "wc", "wr", "v2c").fill_null(0.0), pl.col("n").fill_null(0))
    freq = ev.group_by("item_id").agg(pl.len().cast(pl.Float64).alias("f"))
    acc = (acc.join(freq.rename({"item_id": "src", "f": "fs"}), on="src", how="left")
           .join(freq.rename({"item_id": "dst", "f": "fd"}), on="dst", how="left")
           .with_columns((pl.col("w") / (pl.col("fs").fill_null(1) * pl.col("fd").fill_null(1)).sqrt())
                         .alias("cos")).drop("fs", "fd"))
    acc = acc.filter(det_rank(pl.col("w") + 3 * pl.col("wc") + 5 * pl.col("v2c"), "src", tie="dst", rnd=9) <= topn)
    log(f"covis: {acc.height:,} pairs, {acc['src'].n_unique():,} src")
    return acc


# ---------------------------------------------------------------- статистика объявлений

def item_stats(hb, T, items=None):
    x = hb.filter(pl.col("t") >= T - 7 * US_D)
    if items is not None:
        x = x.join(items, on="item_id", how="semi")

    def cnt(e, hours):
        return ((pl.col("ev") == e) & (pl.col("t") >= T - hours * US_H)).sum().cast(pl.Int32)

    st = x.group_by("item_id").agg(
        cnt(0, 1).alias("it_v1h"), cnt(0, 6).alias("it_v6h"), cnt(0, 24).alias("it_v1d"), cnt(0, 72).alias("it_v3d"),
        cnt(0, 168).alias("it_v7d"),
        cnt(1, 24).alias("it_f1d"), cnt(1, 168).alias("it_f7d"),
        cnt(2, 6).alias("it_c6h"), cnt(2, 24).alias("it_c1d"), cnt(2, 72).alias("it_c3d"), cnt(2, 168).alias("it_c7d"),
        pl.col("user_id").n_unique().cast(pl.Int32).alias("it_u7d"),
        ((T - pl.col("t").min()) / US_H).cast(pl.Float32).alias("it_age7d_h"),
        ((T - pl.col("t").max()) / US_H).cast(pl.Float32).alias("it_last_h"),
    )
    first = (hb.join(st.select("item_id"), on="item_id", how="semi").group_by("item_id")
             .agg(((T - pl.col("t").min()) / US_H).cast(pl.Float32).alias("it_age_h")))
    return st.join(first, on="item_id", how="left").with_columns(
        (pl.col("it_c7d") / (pl.col("it_v7d") + 5)).cast(pl.Float32).alias("it_cr7d"),
        (pl.col("it_c3d") / (pl.col("it_v3d") + 5)).cast(pl.Float32).alias("it_cr3d"),
    )


# ---------------------------------------------------------------- метрики

def ndcg_recall(pred, labels, k=10):
    """pred: request_id, item_id, rank (1..); labels: request_id, item_id. Только запросы с позитивами."""
    nl = labels.group_by("request_id").len().rename({"len": "n_rel"})
    p = pred.filter(pl.col("rank") <= k).join(labels.with_columns(pl.lit(1).alias("rel")),
                                              on=["request_id", "item_id"], how="left")
    dcg = p.group_by("request_id").agg(
        (pl.col("rel").fill_null(0) / (pl.col("rank") + 1).log(2)).sum().alias("dcg"),
        pl.col("rel").fill_null(0).sum().alias("hits"))
    disc = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
    m = nl.join(dcg, on="request_id", how="left").with_columns(
        pl.col("dcg").fill_null(0), pl.col("hits").fill_null(0),
        pl.col("n_rel").clip(1, k).map_elements(lambda n: float(disc[n - 1]), return_dtype=pl.Float64).alias("idcg"))
    return (m["dcg"] / m["idcg"]).mean(), (m["hits"] / m["n_rel"]).mean()


# ---------------------------------------------------------------- кандидаты

def build_candidates(hb, cat, r, T, n_src=20, n_hist=100, n_cv=200, n_pop=50, n_hot=30, n_loc=30,
                     cv_days=14, cv_k=10, cv_topn=300, cv=None, ist=None, stream=None,
                     n_hop=15, cv2_topn=80, n_cv2=120):
    rq = r.select("request_id", "user_id", "anchor_item_id", "anchor_t", "a_mc", "a_reg", "a_loc")
    uh = hb.join(rq.select("user_id").unique(), on="user_id", how="semi")
    contacted = uh.filter(pl.col("ev") == 2).select("user_id", "item_id").unique()

    ui = uh.group_by("user_id", "item_id").agg(
        pl.col("mc").sort_by("t", "ev").last(), pl.col("reg").sort_by("t", "ev").last(), pl.col("loc").sort_by("t", "ev").last(),
        (pl.col("ev") == 0).sum().cast(pl.Int32).alias("ui_views"),
        (pl.col("ev") == 1).sum().cast(pl.Int32).alias("ui_favs"),
        ((pl.col("ev") == 0) & (pl.col("t") >= T - 6 * US_H)).sum().cast(pl.Int32).alias("ui_v6h"),
        pl.col("t").max().alias("ui_last_t"), pl.col("t").min().alias("ui_first_t"))
    # всё, что пользователь трогал в паре якоря (и неактивное тоже: годится как источник covis)
    rh = (rq.join(ui, left_on=["user_id", "a_mc", "a_reg"], right_on=["user_id", "mc", "reg"])
          .with_columns(det_rank(pl.col("ui_last_t"), "request_id").alias("ui_rank")))
    n_pair = rh.group_by("request_id").agg(pl.len().cast(pl.Int32).alias("rq_n_items"),
                                           pl.col("ui_views").sum().cast(pl.Int32).alias("rq_n_views"),
                                           (pl.col("ui_last_t") >= T - 6 * US_H).sum().cast(pl.Int32).alias("rq_n6h"))
    uloc = rh.group_by("request_id", "loc").agg(pl.len().cast(pl.Int32).alias("ul_n"),
                                                pl.col("ui_views").sum().cast(pl.Int32).alias("ul_views"))

    # источники covis: якорь + последние n_src объектов пары
    srcs = pl.concat([
        rq.select("request_id", pl.col("anchor_item_id").alias("src"), pl.lit(1.0, pl.Float32).alias("sw"),
                  pl.lit(True).alias("is_anchor")),
        rh.filter((pl.col("ui_rank") <= n_src) & (pl.col("item_id") != pl.col("anchor_item_id")))
        .select("request_id", pl.col("item_id").alias("src"),
                (0.8 ** pl.col("ui_rank").cast(pl.Float32)).cast(pl.Float32).alias("sw"), pl.lit(False).alias("is_anchor")),
    ])
    pairs = rq.select(pl.col("a_mc").alias("mc"), pl.col("a_reg").alias("reg")).unique()
    cat_p = cat.join(pairs, on=["mc", "reg"], how="semi")
    if cv is None:
        cv = covis(hb, srcs.select(pl.col("src").alias("item_id")).unique(), cat_p.select("item_id"), T,
                   days=cv_days, K=cv_k, topn=cv_topn, stream=stream)
    c_cv = (srcs.join(cv, on="src")
            .group_by("request_id", "dst").agg(
                (pl.col("sw") * pl.col("w")).sum().alias("cv_w"),
                (pl.col("sw") * pl.col("wc")).sum().alias("cv_wc"),
                pl.col("n").sum().cast(pl.Int32).alias("cv_n"),
                pl.col("w").max().alias("cv_wmax"),
                pl.col("w").filter(pl.col("is_anchor")).sum().alias("cv_aw"),
                pl.col("wc").filter(pl.col("is_anchor")).sum().alias("cv_awc"),
                (pl.col("sw") * pl.col("wr")).sum().alias("cv_wr"),
                (pl.col("sw") * pl.col("v2c")).sum().alias("cv_v2c"),
                pl.col("v2c").filter(pl.col("is_anchor")).sum().alias("cv_av2c"),
                (pl.col("sw") * pl.col("cos")).sum().alias("cv_cos"),
                pl.col("cos").filter(pl.col("is_anchor")).sum().alias("cv_acos"),
                pl.col("wr").filter(pl.col("is_anchor")).sum().alias("cv_awr"),
                pl.len().cast(pl.Int32).alias("cv_nsrc"))
            .rename({"dst": "item_id"}))
    c_cv = (c_cv.with_columns((pl.col("cv_w") + 3 * pl.col("cv_wc") + 5 * pl.col("cv_v2c")).alias("cv_score"))
            .with_columns(det_rank(pl.col("cv_score"), "request_id", rnd=9).alias("cv_rank"))
            .filter(pl.col("cv_rank") <= n_cv))

    # второй шаг по графу: соседи лучших кандидатов первого шага
    top1 = (c_cv.filter(pl.col("cv_rank") <= n_hop)
            .select("request_id", pl.col("item_id").alias("src"),
                    (pl.col("cv_score") / pl.col("cv_score").max().over("request_id")).cast(pl.Float32).alias("sw2")))
    cv2 = covis(hb, top1.select(pl.col("src").alias("item_id")).unique(), cat_p.select("item_id"), T,
                days=cv_days, K=cv_k, topn=cv2_topn, stream=stream)
    c2 = (top1.join(cv2, on="src")
          .group_by("request_id", "dst").agg(
              (pl.col("sw2") * pl.col("w")).sum().alias("cv2_w"),
              (pl.col("sw2") * pl.col("v2c")).sum().alias("cv2_v2c"),
              (pl.col("sw2") * pl.col("cos")).sum().alias("cv2_cos"),
              pl.len().cast(pl.Int32).alias("cv2_n"))
          .rename({"dst": "item_id"})
          .with_columns((pl.col("cv2_w") + 5 * pl.col("cv2_v2c")).alias("cv2_score"))
          .with_columns(det_rank(pl.col("cv2_score"), "request_id", rnd=9).alias("cv2_rank"))
          .filter(pl.col("cv2_rank") <= 400))
    del cv2

    # популярность в паре и в локации
    if ist is None:
        ist = item_stats(hb, T, cat_p.select("item_id"))
    ip = cat_p.join(ist, on="item_id", how="inner")
    pop = (ip.with_columns(det_rank(pl.col("it_c3d"), ["mc", "reg"]).alias("pop_rank"),
                           det_rank(pl.col("it_v6h"), ["mc", "reg"]).alias("hot_rank"))
           .filter((pl.col("pop_rank") <= n_pop) | (pl.col("hot_rank") <= n_hot))
           .select("item_id", "mc", "reg", "pop_rank", "hot_rank"))
    loc = (ip.with_columns(det_rank(pl.col("it_c3d"), ["mc", "reg", "loc"]).alias("loc_rank"),
                           det_rank(pl.col("it_v1d"), ["mc", "reg", "loc"]).alias("lhot_rank"))
           .filter((pl.col("loc_rank") <= n_loc) | (pl.col("lhot_rank") <= 20))
           .select("item_id", "mc", "reg", "loc", "loc_rank", "lhot_rank"))
    c_pop = rq.select("request_id", "a_mc", "a_reg").join(pop, left_on=["a_mc", "a_reg"], right_on=["mc", "reg"]) \
        .select("request_id", "item_id", "pop_rank", "hot_rank")
    c_loc = rq.select("request_id", "a_mc", "a_reg", "a_loc").join(
        loc, left_on=["a_mc", "a_reg", "a_loc"], right_on=["mc", "reg", "loc"]).select("request_id", "item_id", "loc_rank", "lhot_rank")
    c_hist = rh.select("request_id", "item_id", "ui_rank").filter(pl.col("ui_rank") <= n_hist + 1)

    cand = pl.concat([c.select("request_id", "item_id") for c in
                      (c_hist, c_cv, c_pop, c_loc, c2.filter(pl.col("cv2_rank") <= n_cv2))]).unique()
    # допустимость: активно, та же пара, не якорь, ещё не писал
    cand = (cand.join(rq, on="request_id")
            .join(cat.select("item_id", "mc", "reg", "loc"), on="item_id")
            .filter((pl.col("mc") == pl.col("a_mc")) & (pl.col("reg") == pl.col("a_reg"))
                    & (pl.col("item_id") != pl.col("anchor_item_id")))
            .join(contacted, on=["user_id", "item_id"], how="anti"))
    cand = (cand.join(rh.select("request_id", "item_id", "ui_views", "ui_favs", "ui_v6h", "ui_last_t", "ui_first_t", "ui_rank"),
                      on=["request_id", "item_id"], how="left")
            .join(c_cv, on=["request_id", "item_id"], how="left")
            .join(c2, on=["request_id", "item_id"], how="left")
            .join(c_pop, on=["request_id", "item_id"], how="left")
            .join(c_loc, on=["request_id", "item_id"], how="left")
            .join(n_pair, on="request_id", how="left")
            .join(uloc, on=["request_id", "loc"], how="left")
            .join(ist, on="item_id", how="left"))
    return cand, cv, ist


# ---------------------------------------------------------------- признаки

CFG = dict(cv_days=28, cv_k=15, n_src=40, n_cv=300, cv_topn=500)
DROP = ["request_id", "user_id", "item_id", "anchor_item_id", "anchor_t", "a_mc", "a_reg", "a_loc", "mc", "reg", "loc",
        "ui_last_t", "ui_first_t", "y"]


def user_stats(hb, users, T):
    x = hb.join(users, on="user_id", how="semi")
    return x.group_by("user_id").agg(
        pl.len().cast(pl.Int32).alias("u_ev"),
        (pl.col("ev") == 2).sum().cast(pl.Int32).alias("u_c"),
        ((pl.col("ev") == 2) & (pl.col("t") >= T - 7 * US_D)).sum().cast(pl.Int32).alias("u_c7d"),
        ((pl.col("ev") == 0) & (pl.col("t") >= T - US_D)).sum().cast(pl.Int32).alias("u_v1d"),
        (pl.col("ev") == 1).sum().cast(pl.Int32).alias("u_f"),
        pl.struct("mc", "reg").n_unique().cast(pl.Int32).alias("u_pairs"),
        ((T - pl.col("t").min()) / US_H).cast(pl.Float32).alias("u_age_h"))


def add_features(cand, hb, cat, T, ist):
    ust = user_stats(hb, cand.select("user_id").unique(), T)
    # контакты пользователя в паре якоря до T
    upc = (hb.filter(pl.col("ev") == 2).join(cand.select("user_id").unique(), on="user_id", how="semi")
           .group_by("user_id", "mc", "reg").agg(pl.len().cast(pl.Int32).alias("u_pair_c"))
           .rename({"mc": "a_mc", "reg": "a_reg"}))
    pool = cat.group_by("mc", "reg").agg(pl.len().cast(pl.Int32).alias("pool"))
    lpool = cat.group_by("mc", "reg", "loc").agg(pl.len().cast(pl.Int32).alias("lpool"))
    ast = ist.select(pl.col("item_id").alias("anchor_item_id"), pl.col("it_v1d").alias("a_v1d"),
                     pl.col("it_c3d").alias("a_c3d"), pl.col("it_cr7d").alias("a_cr7d"), pl.col("it_age_h").alias("a_age_h"))
    f = (cand.join(ust, on="user_id", how="left")
         .join(upc, on=["user_id", "a_mc", "a_reg"], how="left")
         .join(pool, left_on=["a_mc", "a_reg"], right_on=["mc", "reg"], how="left")
         .join(lpool, on=["mc", "reg", "loc"], how="left")
         .join(ast, on="anchor_item_id", how="left"))
    n = pl.len().over("request_id")
    f = f.with_columns(
        ((T - pl.col("ui_last_t")) / US_H).cast(pl.Float32).alias("ui_last_h"),
        ((T - pl.col("ui_first_t")) / US_H).cast(pl.Float32).alias("ui_first_h"),
        ((T - pl.col("anchor_t")) / US_H).cast(pl.Float32).alias("anchor_h"),
        (pl.col("loc") == pl.col("a_loc")).cast(pl.Int8).alias("same_loc"),
        n.cast(pl.Int32).alias("n_cand"),
        (pl.col("cv_score") / pl.col("cv_score").max().over("request_id")).cast(pl.Float32).alias("cv_rel"),
        (pl.col("cv_aw") / pl.col("cv_aw").max().over("request_id")).cast(pl.Float32).alias("cv_arel"),
        (pl.col("cv_w") / (pl.col("it_v7d") + 10).sqrt()).cast(pl.Float32).alias("cv_norm"),
        (pl.col("it_v1d").rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_v1d"),
        (pl.col("it_c3d").rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_c3d"),
        (pl.col("it_cr7d").rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_cr7d"),
        (pl.col("it_v6h") / (pl.col("it_v1d") + 1)).cast(pl.Float32).alias("it_trend"),
        ((pl.col("ui_last_t") - pl.col("anchor_t")) / US_H).cast(pl.Float32).alias("ui_after_anchor_h"),
        (pl.col("ul_n").fill_null(0) / pl.col("rq_n_items")).cast(pl.Float32).alias("ul_share"),
        (pl.col("ul_views").fill_null(0) / pl.col("rq_n_views")).cast(pl.Float32).alias("ul_vshare"),
        (pl.col("cv_v2c") / pl.col("cv_v2c").max().over("request_id")).cast(pl.Float32).alias("cv_v2c_rel"),
        (pl.col("cv_wr") / pl.col("cv_wr").max().over("request_id")).cast(pl.Float32).alias("cv_wr_rel"),
        (pl.col("cv_cos").round(9).rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_cos"),
        (pl.col("cv2_score") / pl.col("cv2_score").max().over("request_id")).cast(pl.Float32).alias("cv2_rel"),
        (pl.col("cv2_score").round(9).rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_cv2"),
        (pl.col("cv2_cos").round(9).rank("average", descending=True).over("request_id") / n).cast(pl.Float32).alias("r_cos2"),
    )
    return f


def make_fold(h, cat, T, r=None, cv=None, ist=None, **cfg):
    """Кандидаты+признаки+метки для фолда T. r=None: запросы восстанавливаются и берутся только с позитивами."""
    hb = h.filter(pl.col("t") < T)
    lab = None
    if r is None:
        r = fold_requests(h, cat, T)
        lab = fold_labels(h, cat, r, T).join(hb.select("item_id").unique(), on="item_id", how="semi")
        r = r.join(lab.select("request_id").unique(), on="request_id", how="semi")
    c = {**CFG, **cfg}
    cand, cv, ist = build_candidates(hb, cat, r, T, cv=cv, ist=ist, **c)
    f = add_features(cand, hb, cat, T, ist)
    if lab is not None:
        f = f.join(lab.with_columns(pl.lit(1, pl.Int8).alias("y")), on=["request_id", "item_id"], how="left") \
            .with_columns(pl.col("y").fill_null(0))
    return f.sort("request_id"), lab


def zblend(meta, scores, weights=None):
    """Среднее стандартизованных внутри запроса скоров нескольких моделей."""
    weights = weights or [1.0] * len(scores)
    df = meta.select("request_id").with_columns([pl.Series(f"s{i}", s) for i, s in enumerate(scores)])
    z = [((pl.col(f"s{i}") - pl.col(f"s{i}").mean().over("request_id"))
          / (pl.col(f"s{i}").std().over("request_id").fill_null(1.0) + 1e-6)) * w
         for i, w in enumerate(weights)]
    return df.select(pl.sum_horizontal(z).alias("z"))["z"].to_numpy()
