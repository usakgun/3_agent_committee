"""Classic fraud / default models as REFERENCE rows. NO API calls, no cost.

Four standard tabular classifiers are trained on exactly the same training split the agents use as `df_ref`
(the same data_prep code, the same 70/30 split), and evaluated on:
  [hard]    the 300-row hard evaluation set used in runs_v4 (Random Forest uncertainty selection)
  [random]  the fixed RANDOM evaluation set, balanced, drawn from the same test part with a fixed seed.
            Version 2 (default, 24 Nov 2026): 500 rows (250 / 250) in <BASE_DIR>/cached_splits_random_v2/. It KEEPS
            the 300 rows of version 1 (cached_splits_random_v1/, untouched) and adds 100 positive + 100 negative
            new rows, so results on the old 300 stay comparable. The ids are saved once and re-used on every
            later run, so the LLM systems are evaluated on exactly the same rows.
  [full]    the whole test part at its natural class ratio (how the models would do in practice)

Models: Random Forest (same settings as the one that selected the hard set), XGBoost, LightGBM, Logistic
Regression. XGBoost and LightGBM are pre-installed in Colab; if one is missing it is skipped with a message.

Safety
  - Reads the data CSVs and cached_splits_v2; never writes to runs_v4/ or cached_splits_v2/.
  - Writes only <BASE_DIR>/classic_baselines_v2/classic_results.csv and the new random-set id files
    (version 1 files are only read).
  - Does not modify any existing .py file (exp1-exp3 code_version unchanged).

Colab (from the code2 folder):
  !python classic_baselines.py --uci ../data/UCI_Credit_Card.csv --paysim ../data/paysim.csv --ieee ../data/train_transaction.csv
  (PaySim is the slow one: 1.75 million training rows; expect several minutes.)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_prep as dp
import prompts

RANDOM_SEED = 42
_captured = {}


def _capture(df_train, df_pool, target_col, n_pos=150, n_neg=150):
    """Wraps data_prep.select_hard_instances: keeps the labelled train / test parts and still returns the
    hard set produced by the original, unchanged function."""
    _captured["train"], _captured["pool"] = df_train, df_pool
    return _ORIGINAL_SELECT(df_train, df_pool, target_col, n_pos, n_neg)


_ORIGINAL_SELECT = dp.select_hard_instances


def load_split(ds, path):
    builders = {"uci": dp.prepare_cc_default, "paysim": dp.prepare_paysim, "ieee": dp.prepare_ieee_cis}
    _captured.clear()
    dp.select_hard_instances = _capture
    try:
        df_ref, df_hard, target_col, _, _ = builders[ds](path)
    finally:
        dp.select_hard_instances = _ORIGINAL_SELECT
    train, pool = _captured["train"], _captured["pool"]
    assert train.index.equals(df_ref.index), "training rows differ from the agents' df_ref"
    ids_file = os.path.join(dp.CACHE_DIR, f"{ds}_eval_ids.npy")
    if os.path.exists(ids_file):
        same = set(np.load(ids_file, allow_pickle=True).tolist()) == set(df_hard.index.tolist())
        print(f"  {ds}: hard set identical to the cached one used in runs_v4: {same}")
    return train, pool, df_hard, target_col


def random_eval_ids(ds, pool, target_col, folder, n_per_class, extend_from=None):
    """The canonical random evaluation set: created once with a fixed seed, then always re-loaded.
    With extend_from, the smaller saved set there is kept as it is (same rows, same order, first) and only the
    missing positives / negatives are drawn from the rest of the test part."""
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(folder, f"{ds}_random_eval_ids.npy")
    if os.path.exists(f):
        ids = np.load(f, allow_pickle=True)
        print(f"  {ds}: random set loaded from {f}")
    else:
        old_f = os.path.join(extend_from, f"{ds}_random_eval_ids.npy") if extend_from else None
        keep = np.load(old_f, allow_pickle=True) if old_f and os.path.exists(old_f) else np.array([], dtype=int)
        kept = pool.loc[keep]
        rest = pool.drop(index=keep)
        need_pos = n_per_class - int(kept[target_col].sum())
        need_neg = n_per_class - int((kept[target_col] == 0).sum())
        assert need_pos >= 0 and need_neg >= 0, "the set to extend is larger than the requested size"
        have_pos, have_neg = int((rest[target_col] == 1).sum()), int((rest[target_col] == 0).sum())
        if have_pos < need_pos or have_neg < need_neg:
            raise SystemExit(f"{ds}: the test part has only {have_pos} more positives / {have_neg} more negatives, "
                             f"{need_pos} / {need_neg} needed; use a smaller --n-per-class")
        pos = rest[rest[target_col] == 1].sample(need_pos, random_state=RANDOM_SEED)
        neg = rest[rest[target_col] == 0].sample(need_neg, random_state=RANDOM_SEED)
        new = pd.concat([pos, neg]).sample(frac=1.0, random_state=RANDOM_SEED).index.to_numpy()
        ids = np.concatenate([keep, new])
        np.save(f, ids)
        print(f"  {ds}: random set created (seed {RANDOM_SEED}): kept {len(keep)} rows from {old_f}, "
              f"added {need_pos} positive + {need_neg} negative; saved to {f}")
    sel = pool.loc[ids]
    assert sel.index.is_unique and len(sel) == 2 * n_per_class and int(sel[target_col].sum()) == n_per_class
    return sel


def make_models():
    models = {
        # identical to data_prep.select_hard_instances, so its hard-set score reproduces the diagnostic
        "RandomForest": dp.RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                                          eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        print("  xgboost is not installed: XGBoost skipped")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                            random_state=42, n_jobs=-1, verbose=-1)
    except ImportError:
        print("  lightgbm is not installed: LightGBM skipped")
    return models


def metrics(y, p):
    y = np.asarray(y).astype(int)
    pred = (p >= 0.5).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1@0.5": f1_score(y, pred, zero_division=0), "precision@0.5": precision_score(y, pred, zero_division=0),
            "recall@0.5": recall_score(y, pred, zero_division=0)}


def run(ds, path, a):
    print(f"\n=== {ds} ===")
    train, pool, hard, target_col = load_split(ds, path)
    rand = random_eval_ids(ds, pool, target_col, a.random_ids, a.n_per_class, a.extend_from)
    # same feature handling as data_prep's Random Forest: numeric / bool columns, missing values -> 0
    feats = train.drop(columns=[target_col]).select_dtypes(include=[np.number, "bool"]).columns.tolist()
    X_tr, y_tr = train[feats].fillna(0).to_numpy(dtype=float), train[target_col].astype(int).to_numpy()
    sets = {"hard": hard, "random": rand, "full": pool}
    print(f"  training rows {len(X_tr):,} (positive rate {y_tr.mean():.4f}), features {len(feats)} | "
          f"test part {len(pool):,} rows (positive rate {pool[target_col].mean():.4f})")

    rows = []
    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        for set_name, df in sets.items():
            p = model.predict_proba(df[feats].fillna(0).to_numpy(dtype=float))[:, 1]
            m = metrics(df[target_col], p)
            rows.append({"dataset": ds, "model": name, "eval_set": set_name, "n_rows": len(df),
                         "positive_rate": float(df[target_col].mean()), **m})
        r = {s: next(x for x in rows if x["model"] == name and x["eval_set"] == s) for s in sets}
        print(f"  {name:18s} PR-AUC  hard {r['hard']['pr_auc']:.3f} | random {r['random']['pr_auc']:.3f} | "
              f"full {r['full']['pr_auc']:.3f} (chance {r['full']['positive_rate']:.4f})   "
              f"ROC-AUC random {r['random']['roc_auc']:.3f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci")
    ap.add_argument("--paysim")
    ap.add_argument("--ieee")
    ap.add_argument("--out", default=f"{prompts.BASE_DIR}/classic_baselines_v2")
    ap.add_argument("--random-ids", default=f"{prompts.BASE_DIR}/cached_splits_random_v2")
    ap.add_argument("--n-per-class", type=int, default=250)
    ap.add_argument("--extend-from", default=f"{prompts.BASE_DIR}/cached_splits_random_v1",
                    help="keep the (smaller) random set saved here and add rows to it")
    ap.add_argument("--cache", default=None, help="override data_prep.CACHE_DIR (testing only)")
    a = ap.parse_args()
    if a.cache:
        dp.CACHE_DIR = a.cache
    for d in (a.out, a.random_ids):
        if os.path.abspath(d) in {os.path.abspath(prompts.OUT_DIR), os.path.abspath(dp.CACHE_DIR),
                                  os.path.abspath(a.extend_from or "/nonexistent"),
                                  os.path.abspath(f"{prompts.BASE_DIR}/classic_baselines_v1")}:
            raise SystemExit(f"Refusing to write into {d}")
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for ds, path in (("uci", a.uci), ("paysim", a.paysim), ("ieee", a.ieee)):
        if path:
            rows += run(ds, path, a)
    if rows:
        out = os.path.join(a.out, "classic_results.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nSaved: {out}")
        print(f"Reading: 'hard' (150/150) and 'random' ({a.n_per_class}/{a.n_per_class}) are balanced, so 0.50 is chance there. 'full' keeps the "
              "real class ratio, so chance equals the positive rate printed next to it.")
        print("Check: RandomForest on 'hard' should reproduce the earlier diagnostic (UCI 0.56, IEEE-CIS 0.64, "
              "PaySim 0.998).")


if __name__ == "__main__":
    main()
