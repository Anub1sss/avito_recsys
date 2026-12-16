"""Ансамбль ранжировщиков: валидация на T=-1d, выбор смеси, финальное обучение на всех фолдах."""
import itertools
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

from pipe import DROP, log, ndcg_recall, zblend

D, W, OUT = sys.argv[1:4]
TRAIN_DAYS = [int(x) for x in os.environ.get("TRAIN_DAYS", "2,3,4,5,6,7,8").split(",")]
VAL_DAY = 1
# deterministic + фиксированные потоки: повторный запуск даёт те же модели
BASE = dict(metric="ndcg", eval_at=[10], num_threads=12, verbose=-1, bagging_freq=1,
            deterministic=True, force_row_wise=True)
ALL_MODELS = {
    "lr127": dict(objective="lambdarank", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, lambda_l2=10, lambdarank_truncation_level=30, seed=42),
    "lr255": dict(objective="lambdarank", learning_rate=0.05, num_leaves=255, min_data_in_leaf=100,
                  feature_fraction=0.5, bagging_fraction=0.7, lambda_l2=20, lambdarank_truncation_level=50, seed=7),
    "bin127": dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                   feature_fraction=0.7, bagging_fraction=0.8, lambda_l2=10, seed=3),
}
# по умолчанию только финальная модель; MODELS=lr127,lr255,bin127 повторяет сравнение смесей
MODELS = {k: ALL_MODELS[k] for k in os.environ.get("MODELS", "lr127").split(",")}


def load_fold(d, feats=None, only_pos=True):
    # порядок строк после join/group_by в polars не фиксирован, сортируем для воспроизводимости
    f = pl.read_parquet(f"{W}/fold_{d}.parquet").sort("request_id", "item_id")
    if only_pos:
        f = f.filter(pl.col("y").max().over("request_id") > 0)
    if feats is None:
        feats = [c for c in f.columns if c not in DROP]
    X = f.select(feats).cast(pl.Float32).to_numpy()
    y = f["y"].to_numpy()
    g = f.group_by("request_id", maintain_order=True).len()["len"].to_numpy()
    return X, y, g, f.select("request_id", "item_id"), feats


def rank_pred(meta, score, k=100):
    return (meta.with_columns(pl.Series("s", score))
            .with_columns(pl.col("s").rank("ordinal", descending=True).over("request_id").alias("rank"))
            .filter(pl.col("rank") <= k))


feats = None
Xs, ys, gs = [], [], []
for d in TRAIN_DAYS:
    X, y, g, _, feats = load_fold(d, feats)
    Xs.append(X); ys.append(y); gs.append(g)
    log(f"fold {d}: {X.shape}")
Xtr, ytr, gtr = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
del Xs
Xvp, yvp, gvp, _, _ = load_fold(VAL_DAY, feats)
Xva, _, _, meta_va, _ = load_fold(VAL_DAY, feats, only_pos=False)
lab = pl.read_parquet(f"{W}/lab_{VAL_DAY}.parquet")
labf = pl.read_parquet(f"{W}/labfull_{VAL_DAY}.parquet")
log(f"features {len(feats)}; train {Xtr.shape}, groups {len(gtr)}; val {Xva.shape}")

# feature_pre_filter=False: один датасет на модели с разным min_data_in_leaf
dtr = lgb.Dataset(Xtr, ytr, group=gtr, feature_name=feats, free_raw_data=False,
                  params={"feature_pre_filter": False})
dvp = lgb.Dataset(Xvp, yvp, group=gvp, reference=dtr)
best, vs = {}, {}
for name, p in MODELS.items():
    m = lgb.train({**BASE, **p}, dtr, 3000, valid_sets=[dvp],
                  callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)])
    best[name] = m.best_iteration
    vs[name] = m.predict(Xva, num_iteration=m.best_iteration)
    pv = rank_pred(meta_va, vs[name])
    log(f"{name}: iters {best[name]}, VAL seen {ndcg_recall(pv, lab)[0]:.4f}, stepik-like {ndcg_recall(pv, labf)[0]:.4f}, "
        f"Recall@100 {ndcg_recall(pv, lab, 100)[1]:.4f}")
    if name == "lr127":
        imp = sorted(zip(feats, m.feature_importance("gain")), key=lambda x: -x[1])
        tot = sum(v for _, v in imp)
        print("top features:", ", ".join(f"{n}:{v / tot:.3f}" for n, v in imp[:20]), flush=True)

# выбор смеси по шкале Stepik
res = []
names = list(MODELS)
for r in range(1, len(names) + 1):
    for combo in itertools.combinations(names, r):
        s = zblend(meta_va, [vs[n] for n in combo])
        pv = rank_pred(meta_va, s)
        res.append((ndcg_recall(pv, labf)[0], ndcg_recall(pv, lab)[0], combo))
res.sort(reverse=True)
for full, seen, combo in res:
    log(f"blend {'+'.join(combo)}: stepik-like {full:.4f}, seen {seen:.4f}")
chosen = list(res[0][2])
pv = rank_pred(meta_va, zblend(meta_va, [vs[n] for n in chosen]))
pv.write_parquet(f"{W}/val_pred.parquet")
log(f"CHOSEN {chosen}: Recall@100 {ndcg_recall(pv, lab, 100)[1]:.4f}, Recall@10 {ndcg_recall(pv, lab, 10)[1]:.4f}")
if os.environ.get("VAL_ONLY"):
    sys.exit()

# финал на всех фолдах
del dtr, dvp
Xa, ya, ga = np.vstack([Xtr, Xvp]), np.concatenate([ytr, yvp]), np.concatenate([gtr, gvp])
del Xtr, Xva
os.makedirs(OUT, exist_ok=True)
da = lgb.Dataset(Xa, ya, group=ga, feature_name=feats, params={"feature_pre_filter": False})
files = []
for name in chosen:
    n_it = int(best[name] * 1.1)
    m = lgb.train({**BASE, **MODELS[name]}, da, n_it)
    m.save_model(f"{OUT}/model_{name}.txt")
    files.append(f"model_{name}.txt")
    log(f"final {name}: {n_it} iters")
json.dump({"models": files, "best": best}, open(f"{OUT}/ens.json", "w"), indent=1)
log("saved ensemble")
